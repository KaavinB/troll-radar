"""Find out which edits were junk, and tell the scorer when one was undone.

Live, Wikipedia adds the `mw-reverted` tag when an edit is undone. The tag also covers people
undoing their own edits and undos after 48 hours, so the checker finds who undid the edit and
when, the way the history does: the first later version identical to one from before the edit.
It looks in its own record of recent edits first and asks Wikipedia only when that is not
enough. Only an undo by someone else within 48 hours counts as junk (docs/definitions.md).
"""

import argparse
import logging
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace

import httpx
from confluent_kafka import KafkaError, KafkaException, Message, Producer

from trollradar.features import is_new_user
from trollradar.http import client
from trollradar.live.config import LiveConfig
from trollradar.live.records import OutcomeRecord, RivalRecord
from trollradar.live.schema import EditEvent, RevertEvent, UndoneEvent, parse_iso_epoch
from trollradar.live.scorer import _ensure_topics, consume, remember_revision
from trollradar.live.store import (
    SETTLE_HORIZON,
    PostgresStore,
    PredictionStore,
    RedisStateStore,
    StateStore,
)
from trollradar.live.telemetry import (
    CLUEBOT_JUNK_RECORDED,
    EXPIRED_SETTLED,
    JUNK_RECORDED,
    REVERTS_SEEN,
    RIVAL_ERRORS,
    RIVAL_SCORED,
    start_metrics_server,
    update_rolling_metrics,
)
from trollradar.training.download import user_key
from trollradar.training.rival import MODEL, URL, Pace

API = "https://en.wikipedia.org/w/api.php"
CLUEBOT = "ClueBot NG"
EARLIER_VERSIONS = 20
LATER_VERSIONS = 50
CACHED_VERSIONS = 50
# A restore-tagged edit this long after the tag was seen can still be the undo.
RESTORE_SLACK = 120
SEEN_KEPT = 72 * 3600
# Settling waits this long behind the newest event, so a late revert is not settled as not junk.
SETTLE_GRACE = 600
FLUSH_SECONDS = 30.0
GONE = 422
TOO_MANY = 429
METRICS_PORT = 9103

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedUndo:
    undo_rev_id: int | None
    undone_by_user_key: int | None
    undone_by_cluebot: bool
    reverted_at: int
    undoer_is_experienced: bool
    label_source: str


def _experienced(revision: dict) -> bool:
    return revision["user_key"] is not None and (revision["is_bot"] or not revision["is_new"])


class MediaWikiUndoResolver:
    """Asks Wikipedia who undid an edit. Any failure returns None instead of raising."""

    def __init__(self, http_client: httpx.Client | None = None, calls_per_second: float = 5.0):
        self._owns_http = http_client is None
        self._http = client(timeout=15.0) if http_client is None else http_client
        self._pace = Pace(calls_per_second)

    def resolve(self, page_id: int, rev_id: int) -> ResolvedUndo | None:
        older = self._versions(page_id, rev_id, "older", EARLIER_VERSIONS)
        newer = self._versions(page_id, rev_id, "newer", LATER_VERSIONS)
        if not older or not newer or older[0].get("revid") != rev_id or "sha1" not in older[0]:
            return None
        edit = older[0]
        before = {version["sha1"] for version in older[1:] if "sha1" in version} - {edit["sha1"]}
        undo = next((version for version in newer[1:] if version.get("sha1") in before), None)
        reverted_at = None if undo is None else parse_iso_epoch(undo.get("timestamp"))
        if reverted_at is None:
            return None
        return ResolvedUndo(
            undo_rev_id=undo.get("revid"),
            undone_by_user_key=self._user_key(undo),
            undone_by_cluebot=undo.get("user") == CLUEBOT,
            reverted_at=reverted_at,
            undoer_is_experienced=self._is_experienced(undo),
            label_source="mediawiki_api",
        )

    def _ask(self, params: dict) -> dict | None:
        params = params | {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5"}
        self._pace.wait()
        try:
            reply = self._http.get(API, params=params)
            body = reply.json() if reply.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        return body if isinstance(body, dict) and "error" not in body else None

    def _versions(self, page_id: int, rev_id: int, direction: str, limit: int) -> list[dict]:
        body = self._ask(
            {
                "prop": "revisions",
                "pageids": page_id,
                "rvstartid": rev_id,
                "rvdir": direction,
                "rvlimit": limit,
                "rvprop": "ids|timestamp|user|userid|sha1|tags",
            }
        )
        pages = (body or {}).get("query", {}).get("pages") or [{}]
        return pages[0].get("revisions") or []

    @staticmethod
    def _user_key(revision: dict) -> int | None:
        if revision.get("userhidden"):
            return None
        user_id = revision.get("userid")
        return user_key(str(user_id) if user_id else "", revision.get("user", ""))

    def _is_experienced(self, revision: dict) -> bool:
        """Not a new user today. Unknown, logged-out and temporary accounts count as new."""
        user_id = revision.get("userid")
        if revision.get("userhidden") or revision.get("temp") or not user_id:
            return False
        body = self._ask({"list": "users", "ususerids": user_id, "usprop": "editcount|groups"})
        users = (body or {}).get("query", {}).get("users") or [{}]
        groups, edit_count = users[0].get("groups") or (), users[0].get("editcount")
        if "missing" in users[0] or "temp" in groups:
            return False
        if "bot" in groups:
            return True
        return type(edit_count) is int and not is_new_user(False, False, edit_count)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "MediaWikiUndoResolver":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _retry_after(headers: httpx.Headers, default: float = 2.0, longest: float = 10.0) -> float:
    try:
        return min(float(headers.get("retry-after", default)), longest)
    except ValueError:
        return default


class LiveRivalScorer:
    """Wikipedia's own revert-risk model on one edit. A missing risk means it gave no answer."""

    def __init__(
        self, http_client: httpx.Client | None = None, calls_per_second: float = 2.0, tries: int = 3
    ):
        self._owns_http = http_client is None
        self._http = client(timeout=15.0) if http_client is None else http_client
        self._pace = Pace(calls_per_second)
        self._tries = tries

    def score(self, rev_id: int) -> RivalRecord:
        status, risk = 0, None
        for _ in range(self._tries):
            self._pace.wait()
            try:
                reply = self._http.post(URL, json={"rev_id": rev_id, "lang": "en"})
            except httpx.TransportError:
                continue
            status = reply.status_code
            if status == TOO_MANY:
                self._pace.pause(_retry_after(reply.headers))
                continue
            if status == 200:
                try:
                    risk = float(reply.json()["output"]["probabilities"]["true"])
                except (ValueError, KeyError, TypeError):
                    risk = None
            break
        return RivalRecord(rev_id, time.time(), MODEL, risk, status)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "LiveRivalScorer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AnswerChecker:
    def __init__(
        self,
        prediction_store: PredictionStore,
        state_store: StateStore,
        *,
        undo_resolver: Callable[[int, int], ResolvedUndo | None] | None = None,
        on_undone: Callable[[UndoneEvent], None] | None = None,
        rival_scorer: Callable[[int], RivalRecord] | None = None,
    ):
        self._predictions = prediction_store
        self._state = state_store
        self._resolver = undo_resolver
        self._on_undone = on_undone
        self._rival = rival_scorer
        self.junk_recorded = 0

    def handle_edit(self, event: EditEvent) -> RivalRecord | None:
        """Remember the revision, retry any revert that arrived early, and ask the rival model."""
        remember_revision(event, self._state, self._predictions)
        if raw_pending := self._state.get_pending_revert(event.rev_id):
            self.handle_revert(RevertEvent.from_json(raw_pending))
            self._state.delete_pending_revert(event.rev_id)
        if self._rival is None or not event.is_scored():
            return None
        try:
            rival = self._rival(event.rev_id)
        except Exception:
            log.exception("rival model failed on revision %s; carrying on without it", event.rev_id)
            RIVAL_ERRORS.inc()
            return None
        (RIVAL_ERRORS if rival.risk is None else RIVAL_SCORED).inc()
        self._predictions.insert_rival_prediction(rival)
        return rival

    def handle_revert(self, event: RevertEvent, now: float | None = None) -> OutcomeRecord | None:
        """The junk outcome newly stored for this edit, or None.

        A repeated delivery stores nothing new but sends the undone event again; the scorer
        applies each undo once, so a crash before the first send loses nothing.
        """
        original = self._predictions.get_prediction(event.rev_id)
        if original is None:
            seen = self._predictions.get_seen_revision(event.rev_id)
            original = seen if seen is not None and seen["is_new"] else None
        is_tracked_undo = self._predictions.has_outcome_for_undo(event.rev_id)
        if original is None and not is_tracked_undo:
            # Cross-topic ordering (live fast reverts or buffered replay) can deliver a revert
            # before its edit arrives on wiki.edits. Persist it in StateStore (Redis) so a
            # SIGKILL of the checker cannot lose a revert whose Kafka offset was committed.
            self._state.save_pending_revert(event.rev_id, event.to_json())
            return None

        resolved = self._resolve(event)
        if resolved is not None and resolved.undoer_is_experienced and is_tracked_undo:
            self._predictions.mark_undo_reversed(event.rev_id, resolved.reverted_at)
        if original is None or resolved is None:
            return None
        author = original["user_key"]
        seconds_up = resolved.reverted_at - original["edit_at"]
        by_someone_else = author is not None and resolved.undone_by_user_key not in (None, author)
        if not (by_someone_else and 0 <= seconds_up <= SETTLE_HORIZON):
            return None

        outcome = OutcomeRecord(
            rev_id=event.rev_id,
            settled_at=time.time() if now is None else float(now),
            junk=True,
            reverted_at=resolved.reverted_at,
            seconds_up=seconds_up,
            undone_by_user_key=resolved.undone_by_user_key,
            undone_by_cluebot=resolved.undone_by_cluebot,
            undo_rev_id=resolved.undo_rev_id,
            undo_stood=True,
            label_source=resolved.label_source,
        )
        inserted = self._predictions.insert_outcome(outcome)
        if inserted:
            self.junk_recorded += 1
            JUNK_RECORDED.inc()
            if outcome.undone_by_cluebot:
                CLUEBOT_JUNK_RECORDED.inc()
        if not inserted and not (self._predictions.get_outcome(event.rev_id) or {}).get("junk"):
            return None
        if self._on_undone is not None:
            self._on_undone(
                UndoneEvent(
                    rev_id=event.rev_id,
                    page_id=event.page_id,
                    user_key=author,
                    at=event.detected_at,
                    seconds_up=seconds_up,
                )
            )
        return outcome if inserted else None

    def settle_expired(self, now: float | None = None) -> dict:
        """Label predictions that stood for 48 hours as not junk, and forget old revisions."""
        now = time.time() if now is None else float(now)
        settled = self._predictions.settle_expired_predictions(now)
        EXPIRED_SETTLED.inc(settled)
        return {
            "settled": settled,
            "pruned": self._predictions.prune_seen_revisions(int(now) - SEEN_KEPT),
        }

    def _resolve(self, event: RevertEvent) -> ResolvedUndo | None:
        if event.undone_by_user_key is not None and event.reverted_after is not None:
            return self._resolve_from_replay(event)
        resolved = self._resolve_from_cache(event)
        if resolved is None and self._resolver is not None:
            resolved = self._resolver(event.page_id, event.rev_id)
        return resolved

    def _resolve_from_replay(self, event: RevertEvent) -> ResolvedUndo:
        """A replayed revert carries the history's own answer."""
        undoer = None
        if event.undone_by_rev_id is not None:
            undoer = self._predictions.get_seen_revision(event.undone_by_rev_id)
        return ResolvedUndo(
            undo_rev_id=event.undone_by_rev_id,
            undone_by_user_key=event.undone_by_user_key,
            undone_by_cluebot=bool(event.undone_by_cluebot),
            reverted_at=event.rev_at + event.reverted_after,
            undoer_is_experienced=True if undoer is None else _experienced(undoer),
            label_source="replay",
        )

    def _resolve_from_cache(self, event: RevertEvent) -> ResolvedUndo | None:
        revisions = {
            rev["rev_id"]: rev for rev in self._state.get_recent_page_revisions(event.page_id)
        }
        for rev in self._predictions.get_page_revisions(event.page_id, limit=CACHED_VERSIONS):
            revisions[rev["rev_id"]] = rev
        ordered = sorted(revisions.values(), key=lambda rev: (rev["edit_at"], rev["rev_id"]))
        index = next((i for i, rev in enumerate(ordered) if rev["rev_id"] == event.rev_id), None)
        if index is None:
            return None
        target, later = ordered[index], ordered[index + 1 :]

        undo = None
        if target["rev_sha1"]:
            before = {rev["rev_sha1"] for rev in ordered[:index] if rev["rev_sha1"]}
            before.discard(target["rev_sha1"])
            undo = next((rev for rev in later if rev["rev_sha1"] in before), None)
        if undo is None:
            latest = event.detected_at + RESTORE_SLACK
            undo = next(
                (
                    rev
                    for rev in later
                    if rev["is_restore"] and event.rev_at <= rev["edit_at"] <= latest
                ),
                None,
            )
        if undo is None:
            return None
        return ResolvedUndo(
            undo_rev_id=undo["rev_id"],
            undone_by_user_key=undo["user_key"],
            undone_by_cluebot=bool(undo["is_cluebot"]),
            reverted_at=int(undo["edit_at"]),
            undoer_is_experienced=_experienced(undo),
            label_source="live_stream",
        )


def run_checker(
    config: LiveConfig,
    *,
    group_id: str = "trollradar-checker",
    max_seconds: float | None = None,
    max_messages: int | None = None,
    use_rival: bool | None = None,
    use_api_fallback: bool = True,
) -> dict:
    use_rival = config.enable_rival if use_rival is None else use_rival
    start_metrics_server(config.metrics_port)
    names = ("edits_indexed", "reverts_seen", "junk_recorded", "undone_emitted", "rival_scored")
    stats = dict.fromkeys((*names, "expired_settled"), 0)
    # Settling follows the newest event time rather than the wall clock, so a replay works too.
    clock = 0
    with ExitStack() as stack:
        predictions = stack.enter_context(PostgresStore(config.postgres_dsn))
        predictions.ensure_schema()
        state = stack.enter_context(RedisStateStore(config.redis_url))
        resolver = stack.enter_context(MediaWikiUndoResolver()) if use_api_fallback else None
        rival = (
            stack.enter_context(LiveRivalScorer(calls_per_second=config.rival_rate_per_sec))
            if use_rival
            else None
        )
        _ensure_topics(
            config.kafka_brokers, (config.edits_topic, config.reverts_topic, config.undone_topic)
        )
        producer = Producer({"bootstrap.servers": config.kafka_brokers, "enable.idempotence": True})
        failures: list[KafkaError] = []

        def delivered(error: KafkaError | None, message: Message) -> None:
            if error is not None:
                failures.append(error)

        def flush_undone() -> None:
            if not len(producer):
                return
            remaining = producer.flush(FLUSH_SECONDS)
            if failures:
                error = failures.pop(0)
                failures.clear()
                raise KafkaException(error)
            if remaining:
                raise RuntimeError(f"{remaining} undone events were not delivered in time")

        def emit(undone: UndoneEvent) -> None:
            producer.produce(
                config.undone_topic,
                key=str(undone.page_id),
                value=undone.to_json(),
                on_delivery=delivered,
            )
            flush_undone()
            stats["undone_emitted"] += 1

        checker = AnswerChecker(
            predictions,
            state,
            undo_resolver=None if resolver is None else resolver.resolve,
            on_undone=emit,
            rival_scorer=None if rival is None else rival.score,
        )

        def handle(event: object) -> None:
            nonlocal clock
            if isinstance(event, EditEvent):
                clock = max(clock, event.at)
                stats["edits_indexed"] += 1
                rival_record = checker.handle_edit(event)
                stats["rival_scored"] += rival_record is not None and rival_record.risk is not None
                return
            if not isinstance(event, RevertEvent):
                return
            clock = max(clock, event.detected_at)
            stats["reverts_seen"] += 1
            REVERTS_SEEN.inc()
            checker.handle_revert(event)

        def settle() -> None:
            if clock:
                settled_at = clock - SETTLE_GRACE
                stats["expired_settled"] += checker.settle_expired(settled_at)["settled"]
                update_rolling_metrics(predictions, edited_before=settled_at - SETTLE_HORIZON)

        elapsed = consume(
            config,
            group_id,
            {config.edits_topic: EditEvent.from_json, config.reverts_topic: RevertEvent.from_json},
            handle,
            max_seconds=max_seconds,
            max_messages=max_messages,
            tick=settle,
        )
        producer.flush(FLUSH_SECONDS)
        stats["junk_recorded"] = checker.junk_recorded
    return stats | {"elapsed_seconds": round(elapsed, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-id", default="trollradar-checker")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-messages", type=int)
    parser.add_argument("--no-rival", action="store_true")
    parser.add_argument("--no-api-fallback", action="store_true")
    config = LiveConfig.from_env()
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=METRICS_PORT if config.metrics_port is None else config.metrics_port,
        help="serve Prometheus metrics here; 0 turns them off",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    stats = run_checker(
        replace(config, metrics_port=args.metrics_port),
        group_id=args.group_id,
        max_seconds=args.max_seconds,
        max_messages=args.max_messages,
        use_rival=False if args.no_rival else None,
        use_api_fallback=not args.no_api_fallback,
    )
    print(stats)


if __name__ == "__main__":
    main()
