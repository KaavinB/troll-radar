"""Score each new-user edit from the live stream with the same feature code as training.

Memory is read before the edit is added to it, and an earlier edit counts as undone only once
its undone event arrives, so a score never uses anything from its own future. The prediction is
written to PostgreSQL before memory changes in Redis: after a crash between the two, the edit is
scored again from the same memory, the first prediction is kept and memory counts the edit once.
"""

import argparse
import logging
import signal
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace

import httpx
import xgboost as xgb
from confluent_kafka import Consumer, KafkaError, KafkaException, Message
from confluent_kafka.admin import AdminClient, NewTopic

from trollradar.features import EDIT_FEATURES, TAG_FEATURES, edit_features, tag_features
from trollradar.http import client
from trollradar.live.config import LiveConfig
from trollradar.live.explain import score_and_explain
from trollradar.live.pageviews import PageviewsClient
from trollradar.live.records import PredictionRecord
from trollradar.live.schema import EditEvent, UndoneEvent
from trollradar.live.store import PostgresStore, PredictionStore, RedisStateStore, StateStore
from trollradar.live.telemetry import (
    EDIT_TO_SCORE_LAG,
    EDITS_SEEN,
    LAST_PREDICTION_TIMESTAMP,
    PREDICTED_RISK,
    PREDICTIONS_FLAGGED,
    PREDICTIONS_WRITTEN,
    SCORING_DURATION,
    UNDOS_APPLIED,
    start_metrics_server,
)
from trollradar.memory import PAGE_FEATURES, USER_FEATURES

API = "https://en.wikipedia.org/w/api.php"
MODEL_VERSION = "m1-xgb-d8"
METRICS_PORT = 9102

log = logging.getLogger(__name__)


class ParentSizeFetcher:
    """The size of an earlier revision, for edits that arrive without their size change.

    A failed lookup returns None, so it never stops the scorer.
    """

    def __init__(self, http_client: httpx.Client | None = None):
        self._owns_http = http_client is None
        self._http = client(timeout=5.0) if http_client is None else http_client

    def __call__(self, rev_id: int) -> int | None:
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "maxlag": "5",
            "prop": "revisions",
            "revids": rev_id,
            "rvprop": "size",
        }
        try:
            reply = self._http.get(API, params=params)
            if reply.status_code != 200:
                return None
            size = reply.json()["query"]["pages"][0]["revisions"][0]["size"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return None
        return size if type(size) is int else None

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "ParentSizeFetcher":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def remember_revision(
    event: EditEvent, state_store: StateStore, prediction_store: PredictionStore
) -> None:
    """Keep what is needed later to find who undid this revision."""
    is_new = event.is_new_user()
    state_store.record_page_revision(
        event.page_id,
        {
            "rev_id": event.rev_id,
            "user_key": event.user_key,
            "edit_at": event.at,
            "rev_sha1": event.rev_sha1,
            "is_new": is_new,
            "is_bot": event.is_bot,
            "is_cluebot": event.is_cluebot,
            "is_restore": event.is_restore,
        },
    )
    prediction_store.record_seen_revision(
        event.rev_id,
        event.page_id,
        event.user_key,
        event.at,
        event.rev_sha1,
        is_new,
        event.is_bot,
        event.is_cluebot,
        event.is_restore,
    )


class EditScorer:
    def __init__(
        self,
        model: xgb.Booster,
        state_store: StateStore,
        prediction_store: PredictionStore,
        *,
        flag_cutoff: float = 0.381,
        model_version: str = MODEL_VERSION,
        pageviews: PageviewsClient | None = None,
        parent_size_fetcher: Callable[[int], int | None] | None = None,
    ):
        self._model = model
        self._state = state_store
        self._predictions = prediction_store
        self._flag_cutoff = flag_cutoff
        self._model_version = model_version
        self._pageviews = pageviews
        self._parent_size = parent_size_fetcher

    def handle_edit(self, event: EditEvent, now: float | None = None) -> PredictionRecord | None:
        """The prediction newly stored for this edit, or None if it is not scored or an earlier
        delivery of the same edit already stored one."""
        if event.size is not None:
            self._state.cache_rev_size(event.rev_id, event.size)
        remember_revision(event, self._state, self._predictions)
        if self._state.is_edit_applied(event.rev_id):
            return None

        event = self._with_diff(event)
        record = None
        if event.is_scored():
            record = self._predict(event, now)
            if self._predictions.insert_prediction(record):
                _observe(record)
            else:
                record = None
        self._state.record_edit_memory(
            event.rev_id, event.page_id, event.user_key, event.at, event.is_new_user()
        )
        return record

    def handle_undone(self, event: UndoneEvent) -> bool:
        """Apply an undo to memory once. False if it was already applied.

        A live undo can arrive after later edits were applied. Fading counts never move back in
        time, so it is counted at the latest moment memory has seen. In a replay in time order
        that moment is the undo's own.
        """
        page = self._state.get_page_memory(event.page_id)
        user = self._state.get_user_memory(event.user_key)
        at = max(float(event.at), page.counts.at, user.counts.at)
        applied = self._state.record_undone_memory(
            event.rev_id, event.page_id, event.user_key, at, event.seconds_up
        )
        if applied:
            UNDOS_APPLIED.inc()
        return applied

    def _with_diff(self, event: EditEvent) -> EditEvent:
        if event.diff is not None or event.parent_rev_id is None or event.size is None:
            return event
        parent_size = self._state.get_rev_size(event.parent_rev_id)
        if parent_size is None and self._parent_size is not None:
            parent_size = self._parent_size(event.parent_rev_id)
            if parent_size is not None:
                self._state.cache_rev_size(event.parent_rev_id, parent_size)
        if parent_size is None:
            return event
        return event.with_enrichment(diff=event.size - parent_size)

    def _predict(self, event: EditEvent, now: float | None) -> PredictionRecord:
        page = self._state.get_page_memory(event.page_id)
        user = self._state.get_user_memory(event.user_key)
        started = time.perf_counter()
        row = event.to_feature_dict()
        values = dict(zip(EDIT_FEATURES, edit_features(row), strict=True))
        values |= dict(zip(TAG_FEATURES, tag_features(row), strict=True))
        values |= dict(zip(PAGE_FEATURES, page.features(event.at, event.user_key), strict=True))
        values |= dict(zip(USER_FEATURES, user.features(event.at), strict=True))
        model_features = {name: float(values[name]) for name in self._model.feature_names}

        risk, reason, top_factors = score_and_explain(
            self._model, model_features, flag_cutoff=self._flag_cutoff
        )
        SCORING_DURATION.observe(time.perf_counter() - started)
        daily_views = self._daily_views(event.page_title)
        predicted_at = time.time() if now is None else float(now)
        return PredictionRecord(
            rev_id=event.rev_id,
            page_id=event.page_id,
            page_title=event.page_title,
            user_key=event.user_key,
            edit_at=event.at,
            predicted_at=predicted_at,
            latency_ms=max(0, int((predicted_at - event.at) * 1000)),
            risk=risk,
            flagged=risk >= self._flag_cutoff,
            reason=reason,
            top_factors=top_factors,
            daily_views=daily_views,
            expected_views_at_risk=None if daily_views is None else risk * daily_views,
            model_version=self._model_version,
            features=model_features,
        )

    def _daily_views(self, page_title: str) -> float | None:
        hit, daily_views = self._state.get_pageviews(page_title)
        if hit or self._pageviews is None or not page_title:
            return daily_views
        daily_views = self._pageviews.daily_average(page_title)
        self._state.cache_pageviews(page_title, daily_views)
        return daily_views


def _observe(record: PredictionRecord) -> None:
    PREDICTIONS_WRITTEN.inc()
    if record.flagged:
        PREDICTIONS_FLAGGED.inc()
    PREDICTED_RISK.observe(record.risk)
    EDIT_TO_SCORE_LAG.observe(record.latency_ms / 1000.0)
    LAST_PREDICTION_TIMESTAMP.set(record.predicted_at)


def _ensure_topics(brokers: str, topics: tuple[str, ...]) -> None:
    admin = AdminClient({"bootstrap.servers": brokers})
    new = [
        NewTopic(topic, num_partitions=1, config={"retention.ms": str(24 * 3600 * 1000)})
        for topic in topics
    ]
    for future in admin.create_topics(new, operation_timeout=30).values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def consume(
    config: LiveConfig,
    group_id: str,
    parsers: dict[str, Callable[[bytes], object]],
    handle: Callable[[object], None],
    *,
    max_seconds: float | None = None,
    max_messages: int | None = None,
    tick: Callable[[], None] | None = None,
    tick_seconds: float = 60.0,
) -> float:
    """Read the topics in `parsers` and hand each parsed event to `handle`. Returns seconds run.

    An offset is committed only after `handle` returns, so a crash replays the event instead of
    losing it; `handle` must therefore be safe to run twice. Messages that do not parse are
    logged and skipped. Stops on SIGINT or SIGTERM.
    """
    _ensure_topics(config.kafka_brokers, tuple(parsers))
    consumer = Consumer(
        {
            "bootstrap.servers": config.kafka_brokers,
            "group.id": group_id,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "session.timeout.ms": 10000,
            "heartbeat.interval.ms": 3000,
        }
    )
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    previous: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = last_tick = time.monotonic()
    handled = 0
    try:
        consumer.subscribe(list(parsers))
        while not stopping:
            now = time.monotonic()
            if max_seconds is not None and now - started >= max_seconds:
                break
            if max_messages is not None and handled >= max_messages:
                break
            if tick is not None and now - last_tick >= tick_seconds:
                tick()
                last_tick = now
            message: Message | None = consumer.poll(1.0)
            if message is None:
                continue
            if (error := message.error()) is not None:
                if error.fatal():
                    raise KafkaException(error)
                log.warning("Kafka: %s", error)
                continue
            try:
                event = parsers[message.topic()](message.value())
            except (ValueError, TypeError) as problem:
                log.warning("skipping a malformed message on %s: %s", message.topic(), problem)
            else:
                handle(event)
            consumer.commit(message=message, asynchronous=False)
            handled += 1
    finally:
        consumer.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return time.monotonic() - started


def run_scorer(
    config: LiveConfig,
    *,
    group_id: str = "trollradar-scorer",
    max_seconds: float | None = None,
    max_messages: int | None = None,
    use_pageviews: bool | None = None,
    use_parent_sizes: bool = True,
) -> dict:
    use_pageviews = config.enable_pageviews if use_pageviews is None else use_pageviews
    model = xgb.Booster(model_file=str(config.model_path))
    start_metrics_server(config.metrics_port)
    stats = {"edits_seen": 0, "predictions_written": 0, "undos_applied": 0}
    with ExitStack() as stack:
        state = stack.enter_context(RedisStateStore(config.redis_url))
        predictions = stack.enter_context(PostgresStore(config.postgres_dsn))
        predictions.ensure_schema()
        scorer = EditScorer(
            model,
            state,
            predictions,
            flag_cutoff=config.flag_cutoff,
            pageviews=stack.enter_context(PageviewsClient()) if use_pageviews else None,
            parent_size_fetcher=(
                stack.enter_context(ParentSizeFetcher()) if use_parent_sizes else None
            ),
        )

        def handle(event: object) -> None:
            if isinstance(event, EditEvent):
                stats["edits_seen"] += 1
                EDITS_SEEN.inc()
                stats["predictions_written"] += scorer.handle_edit(event) is not None
            elif isinstance(event, UndoneEvent):
                stats["undos_applied"] += scorer.handle_undone(event)

        elapsed = consume(
            config,
            group_id,
            {config.edits_topic: EditEvent.from_json, config.undone_topic: UndoneEvent.from_json},
            handle,
            max_seconds=max_seconds,
            max_messages=max_messages,
        )
    return stats | {"elapsed_seconds": round(elapsed, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-id", default="trollradar-scorer")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-messages", type=int)
    parser.add_argument("--no-pageviews", action="store_true")
    parser.add_argument("--no-parent-sizes", action="store_true")
    config = LiveConfig.from_env()
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=METRICS_PORT if config.metrics_port is None else config.metrics_port,
        help="serve Prometheus metrics here; 0 turns them off",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    stats = run_scorer(
        replace(config, metrics_port=args.metrics_port),
        group_id=args.group_id,
        max_seconds=args.max_seconds,
        max_messages=args.max_messages,
        use_pageviews=False if args.no_pageviews else None,
        use_parent_sizes=not args.no_parent_sizes,
    )
    print(stats)


if __name__ == "__main__":
    main()
