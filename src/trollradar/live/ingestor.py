"""Read Wikipedia's live edit streams and publish whole edits and reverts to Kafka.

An edit is described by three streams that arrive in any order: `revision-create` (the edit),
`recentchange` (its size change) and `revision-tags-change` (its tags, and later the tag that
says it was reverted). Edits wait a moment so the other two can catch up, then go out in time
order.
"""

import argparse
import json
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TextIO

import httpx
from confluent_kafka import KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from trollradar.http import client
from trollradar.live.config import LiveConfig
from trollradar.live.schema import (
    EditEvent,
    RevertEvent,
    parse_recentchange_diff,
    parse_revision_create,
    parse_tags_change,
)
from trollradar.live.telemetry import (
    EDITS_PUBLISHED,
    LAST_EDIT_TIMESTAMP,
    MERGER_PENDING,
    REVERTS_PUBLISHED,
    SSE_RECONNECTS,
    start_metrics_server,
)

REVISION_CREATE = "mediawiki.revision-create"
RECENTCHANGE = "mediawiki.recentchange"
TAGS_CHANGE = "mediawiki.revision-tags-change"
STREAM_URL = (
    f"https://stream.wikimedia.org/v2/stream/{REVISION_CREATE},{RECENTCHANGE},{TAGS_CHANGE}"
)
EARLY_ARRIVAL_SECONDS = 60.0
MIN_BACKOFF, MAX_BACKOFF = 1.0, 30.0
READ_TIMEOUT = 15.0
FLUSH_EVERY = 0.5
RETENTION_MS = 24 * 3600 * 1000
HOUR = 3600
TAPE_NAME = "%Y-%m-%dT%H"
METRICS_PORT = 9101


class Sink(Protocol):
    def publish_edit(self, event: EditEvent) -> None: ...

    def publish_revert(self, event: RevertEvent) -> None: ...

    def flush(self, timeout: float = 10.0) -> None: ...


class _BoundedSet:
    """Remembers the most recent `size` keys."""

    def __init__(self, size: int):
        self._size = size
        self._keys: OrderedDict[int, None] = OrderedDict()

    def __contains__(self, key: int) -> bool:
        return key in self._keys

    def add(self, key: int) -> None:
        self._keys[key] = None
        if len(self._keys) > self._size:
            self._keys.popitem(last=False)


def _evict_older(cache: OrderedDict, cutoff: float) -> None:
    """Entries are kept in arrival order, with their arrival time last."""
    while cache and next(iter(cache.values()))[-1] < cutoff:
        cache.popitem(last=False)


class EventMerger:
    """Joins the three streams into one `EditEvent` per edit, without any I/O."""

    def __init__(self, merge_window_seconds: float = 2.5, max_seen_ids: int = 50_000):
        self.merge_window_seconds = merge_window_seconds
        self._seen_edits = _BoundedSet(max_seen_ids)
        self._seen_reverts = _BoundedSet(max_seen_ids)
        self._pending: dict[int, tuple[EditEvent, float]] = {}
        self._deferred_reverts: dict[int, RevertEvent] = {}
        self._early_diffs: OrderedDict[int, tuple[int, float]] = OrderedDict()
        self._early_tags: OrderedDict[int, tuple[frozenset[str], float]] = OrderedDict()

    @property
    def pending_edits(self) -> int:
        return len(self._pending)

    def on_revision_create(self, payload: dict, now: float) -> None:
        event = parse_revision_create(payload, ingested_at=now)
        if event is None or event.rev_id in self._seen_edits:
            return
        self._seen_edits.add(event.rev_id)
        if early := self._early_diffs.pop(event.rev_id, None):
            event = event.with_enrichment(diff=early[0])
        if early := self._early_tags.pop(event.rev_id, None):
            event = event.with_enrichment(tags=early[0])
        self._pending[event.rev_id] = (event, now)

    def on_recentchange(self, payload: dict, now: float) -> None:
        parsed = parse_recentchange_diff(payload)
        if parsed is None:
            return
        rev_id, diff = parsed
        if rev_id in self._pending:
            event, queued_at = self._pending[rev_id]
            self._pending[rev_id] = (event.with_enrichment(diff=diff), queued_at)
        elif rev_id not in self._seen_edits:
            self._early_diffs.pop(rev_id, None)
            self._early_diffs[rev_id] = (diff, now)

    def on_tags_change(self, payload: dict, now: float) -> RevertEvent | None:
        parsed = parse_tags_change(payload)
        if parsed is None:
            return None
        rev_id, tags, revert = parsed
        if rev_id in self._pending:
            event, queued_at = self._pending[rev_id]
            self._pending[rev_id] = (event.with_enrichment(tags=tags), queued_at)
        elif rev_id not in self._seen_edits:
            earlier = self._early_tags.pop(rev_id, (frozenset(), now))[0]
            self._early_tags[rev_id] = (earlier | frozenset(tags), now)
        if revert is None or revert.rev_id in self._seen_reverts:
            return None
        self._seen_reverts.add(revert.rev_id)
        if revert.rev_id in self._pending:
            self._deferred_reverts[revert.rev_id] = revert
            return None
        return revert

    def flush_ready(self, now: float, force: bool = False) -> list[EditEvent]:
        """Edits that have waited out the merge window (or all of them), oldest first."""
        ready = [
            rev_id
            for rev_id, (_, queued_at) in self._pending.items()
            if force or now - queued_at >= self.merge_window_seconds
        ]
        events = [self._pending.pop(rev_id)[0] for rev_id in ready]
        cutoff = now - EARLY_ARRIVAL_SECONDS
        _evict_older(self._early_diffs, cutoff)
        _evict_older(self._early_tags, cutoff)
        return sorted(events, key=lambda event: (event.at, event.rev_id))

    def drain_deferred_reverts(self) -> list[RevertEvent]:
        """Reverts that arrived while their edit was still in the merge window, now released."""
        ready = [rev_id for rev_id in self._deferred_reverts if rev_id not in self._pending]
        reverts = [self._deferred_reverts.pop(rev_id) for rev_id in ready]
        return sorted(reverts, key=lambda revert: (revert.detected_at, revert.rev_id))


class TapeWriter:
    """Hourly JSONL files of published events, for replay. Events hold no names or summaries."""

    def __init__(self, tape_dir: Path, retention_hours: int = 24):
        self.tape_dir = Path(tape_dir)
        self.retention_hours = retention_hours
        self.tape_dir.mkdir(parents=True, exist_ok=True)
        self._hour: str | None = None
        self._file: TextIO | None = None

    def write_edit(self, event: EditEvent, now: float | None = None) -> None:
        self._write("edit", asdict(event), now)

    def write_revert(self, event: RevertEvent, now: float | None = None) -> None:
        self._write("revert", asdict(event), now)

    def _write(self, kind: str, payload: dict, now: float | None) -> None:
        now = time.time() if now is None else now
        hour = datetime.fromtimestamp(now, UTC).strftime(TAPE_NAME)
        if hour != self._hour or self._file is None:
            self.close()
            self._file = (self.tape_dir / f"{hour}.jsonl").open("a", encoding="utf-8")
            self._hour = hour
            self.prune(now)
        line = json.dumps({"kind": kind, "payload": payload}, separators=(",", ":"))
        self._file.write(line + "\n")
        self._file.flush()

    def prune(self, now: float | None = None) -> int:
        """Delete hour files that began more than `retention_hours` ago. Returns how many."""
        cutoff = (time.time() if now is None else now) - self.retention_hours * HOUR
        removed = 0
        for path in self.tape_dir.glob("*.jsonl"):
            try:
                began = datetime.strptime(path.stem, TAPE_NAME).replace(tzinfo=UTC)
            except ValueError:
                continue
            if began.timestamp() < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        return removed

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._hour = None

    def __enter__(self) -> "TapeWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def ensure_topics(brokers: str, topics: Iterable[str], num_partitions: int = 1) -> None:
    """Create missing topics. One partition keeps every event in order; data expires after 24h."""
    admin = AdminClient({"bootstrap.servers": brokers})
    new = [
        NewTopic(topic, num_partitions=num_partitions, config={"retention.ms": str(RETENTION_MS)})
        for topic in topics
    ]
    for future in admin.create_topics(new, operation_timeout=30).values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


class KafkaPublisher:
    """Publishes events keyed by page, and copies them to a tape when given a folder."""

    def __init__(self, config: LiveConfig, tape_dir: Path | None = None):
        self.config = config
        ensure_topics(
            config.kafka_brokers,
            (config.edits_topic, config.reverts_topic, config.undone_topic),
        )
        self._producer = Producer(
            {"bootstrap.servers": config.kafka_brokers, "enable.idempotence": True, "acks": "all"}
        )
        self._tape = (
            TapeWriter(tape_dir, config.tape_retention_hours) if tape_dir is not None else None
        )
        self._failures: list[str] = []

    def publish_edit(self, event: EditEvent) -> None:
        self._produce(self.config.edits_topic, event.page_id, event.to_json())
        if self._tape is not None:
            self._tape.write_edit(event)

    def publish_revert(self, event: RevertEvent) -> None:
        self._produce(self.config.reverts_topic, event.page_id, event.to_json())
        if self._tape is not None:
            self._tape.write_revert(event)

    def _produce(self, topic: str, page_id: int, value: str) -> None:
        while True:
            try:
                self._producer.produce(
                    topic, value=value.encode(), key=str(page_id).encode(), on_delivery=self._done
                )
                break
            except BufferError:
                self._producer.poll(1.0)
        self._producer.poll(0)

    def _done(self, error: KafkaError | None, _message: object) -> None:
        if error is not None:
            self._failures.append(str(error))

    def flush(self, timeout: float = 10.0) -> None:
        """Wait for delivery. Raises if anything is still queued or was refused."""
        remaining = self._producer.flush(timeout)
        if remaining:
            raise RuntimeError(f"{remaining} messages were not delivered within {timeout}s")
        if self._failures:
            failures, self._failures = self._failures, []
            raise RuntimeError(f"{len(failures)} messages failed, first: {failures[0]}")

    def close(self) -> None:
        try:
            self.flush(30.0)
        finally:
            if self._tape is not None:
                self._tape.close()

    def __enter__(self) -> "KafkaPublisher":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def parse_sse_events(lines: Iterable[str]) -> Iterator[tuple[str | None, dict]]:
    """(last event id, JSON object) per server-sent event. Frames that are not JSON are skipped.

    A frame cut off by the end of the input is dropped, as the SSE standard says.
    """
    event_id: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                try:
                    payload = json.loads("\n".join(data))
                except ValueError:
                    payload = None
                if isinstance(payload, dict):
                    yield event_id, payload
            data = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "data":
            data.append(value)
        elif field == "id" and "\0" not in value:
            event_id = value or None


class SseStream:
    """Server-sent events that reconnect after a drop, resuming from the last event seen."""

    def __init__(
        self,
        http: httpx.Client,
        url: str = STREAM_URL,
        stop: threading.Event | None = None,
        min_backoff: float = MIN_BACKOFF,
        max_backoff: float = MAX_BACKOFF,
    ):
        self.http = http
        self.url = url
        self.stop = stop or threading.Event()
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self.last_event_id: str | None = None
        self.reconnects = 0
        self.last_error: str | None = None

    def __iter__(self) -> Iterator[tuple[str | None, dict]]:
        delay = self.min_backoff
        while not self.stop.is_set():
            headers = {"Accept": "text/event-stream"}
            if self.last_event_id:
                headers["Last-Event-ID"] = self.last_event_id
            try:
                with self.http.stream("GET", self.url, headers=headers) as reply:
                    reply.raise_for_status()
                    for event_id, payload in parse_sse_events(reply.iter_lines()):
                        delay = self.min_backoff
                        if event_id:
                            self.last_event_id = event_id
                        yield event_id, payload
                        if self.stop.is_set():
                            return
                self.last_error = "stream ended"
            except httpx.HTTPError as error:
                self.last_error = f"{type(error).__name__}: {error}"
            if self.stop.is_set():
                return
            print(f"reconnecting in {delay:g}s after {self.last_error}", file=sys.stderr)
            self.reconnects += 1
            SSE_RECONNECTS.inc()
            self.stop.wait(delay)
            delay = min(delay * 2, self.max_backoff)


def pump(
    frames: Iterable[tuple[str | None, dict]],
    merger: EventMerger,
    sink: Sink,
    *,
    max_seconds: float | None = None,
    max_edits: int | None = None,
    stop: threading.Event | None = None,
    clock: Callable[[], float] = time.time,
) -> dict:
    """Route events to the merger and publish what it hands back, until a limit or `stop`.

    Pending edits are always published before returning, so the edit limit can be passed.
    """
    started = time.monotonic()
    stats = {"edits_published": 0, "reverts_published": 0}

    def publish_revert(revert: RevertEvent) -> None:
        sink.publish_revert(revert)
        stats["reverts_published"] += 1
        REVERTS_PUBLISHED.inc()

    def publish_edits(events: list[EditEvent]) -> None:
        for event in events:
            sink.publish_edit(event)
        stats["edits_published"] += len(events)
        if events:
            EDITS_PUBLISHED.inc(len(events))
            LAST_EDIT_TIMESTAMP.set(events[-1].at)
        MERGER_PENDING.set(merger.pending_edits)
        for revert in merger.drain_deferred_reverts():
            publish_revert(revert)

    last_flush = clock()
    events = iter(frames)
    try:
        for _event_id, payload in events:
            now = clock()
            stream = (payload.get("meta") or {}).get("stream")
            if stream == REVISION_CREATE:
                merger.on_revision_create(payload, now)
            elif stream == RECENTCHANGE:
                merger.on_recentchange(payload, now)
            elif stream == TAGS_CHANGE and (revert := merger.on_tags_change(payload, now)):
                publish_revert(revert)
            if now - last_flush >= FLUSH_EVERY:
                publish_edits(merger.flush_ready(now))
                last_flush = now
            if (
                (stop is not None and stop.is_set())
                or (max_seconds is not None and time.monotonic() - started >= max_seconds)
                or (max_edits is not None and stats["edits_published"] >= max_edits)
            ):
                break
    finally:
        if close := getattr(events, "close", None):
            close()
    publish_edits(merger.flush_ready(clock(), force=True))
    sink.flush()
    return stats


def run_ingestor(
    config: LiveConfig, *, max_seconds: float | None = None, max_edits: int | None = None
) -> dict:
    """Publish the live streams until a limit, SIGINT or SIGTERM. A second signal exits at once."""
    start_metrics_server(config.metrics_port)
    started = time.monotonic()
    stop = threading.Event()
    previous: dict[int, object] = {}

    def on_signal(signum: int, _frame: object) -> None:
        stop.set()
        signal.signal(signum, previous[signum] or signal.SIG_DFL)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, on_signal)
    try:
        merger = EventMerger(merge_window_seconds=config.merge_window_seconds)
        with client(timeout=READ_TIMEOUT) as http, KafkaPublisher(config, config.tape_dir) as sink:
            stream = SseStream(http, stop=stop)
            stats = pump(
                stream, merger, sink, max_seconds=max_seconds, max_edits=max_edits, stop=stop
            )
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return stats | {
        "reconnects": stream.reconnects,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-edits", type=int)
    parser.add_argument("--tape-dir", type=Path, help="also save published events here")
    config = LiveConfig.from_env()
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=METRICS_PORT if config.metrics_port is None else config.metrics_port,
        help="serve Prometheus metrics here; 0 turns them off",
    )
    args = parser.parse_args()
    config = replace(config, metrics_port=args.metrics_port)
    if args.tape_dir is not None:
        config = replace(config, tape_dir=args.tape_dir)
    stats = run_ingestor(config, max_seconds=args.max_seconds, max_edits=args.max_edits)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
