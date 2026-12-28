import itertools
import json
import os
import threading
import uuid
from datetime import UTC, datetime

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from confluent_kafka import Consumer
from confluent_kafka.admin import AdminClient, ConfigResource, ResourceType
from conftest import HOUR, START

from trollradar.live.config import LiveConfig
from trollradar.live.ingestor import (
    EventMerger,
    KafkaPublisher,
    SseStream,
    TapeWriter,
    ensure_topics,
    parse_sse_events,
    pump,
)
from trollradar.live.replay import iter_parquet_events, iter_tape_events, replay_events
from trollradar.live.schema import EditEvent, RevertEvent
from trollradar.training.download import SCHEMA

NOW = 1_798_482_225.0  # 2026-12-28T18:23:45Z
BROKERS = os.environ.get("TROLLRADAR_KAFKA_BROKERS", "localhost:19092")
integration = pytest.mark.skipif(
    os.environ.get("TROLLRADAR_INTEGRATION") != "1",
    reason="needs TROLLRADAR_INTEGRATION=1 and `docker compose up redpanda`",
)


def revision_create(rev_id=1000, at="2026-12-28T18:23:45Z", **changes):
    payload = {
        "meta": {"stream": "mediawiki.revision-create"},
        "database": "enwiki",
        "page_namespace": 0,
        "page_id": 7,
        "page_title": "Example article",
        "rev_id": rev_id,
        "rev_parent_id": rev_id - 1,
        "rev_timestamp": at,
        "rev_len": 5000,
        "comment": "/* History */ Secret summary words",
        "performer": {
            "user_id": 42,
            "user_text": "Private Person",
            "user_groups": ["*", "user"],
            "user_edit_count": 5,
            "user_registration_dt": "2026-12-25T18:23:45Z",
        },
    }
    return payload | changes


def recent_change(rev_id=1000):
    return {
        "meta": {"stream": "mediawiki.recentchange"},
        "wiki": "enwiki",
        "namespace": 0,
        "type": "edit",
        "revision": {"old": rev_id - 1, "new": rev_id},
        "length": {"old": 5300, "new": 5000},
    }


def tags_change(tags, prior=(), rev_id=1000):
    return {
        "meta": {"stream": "mediawiki.revision-tags-change", "dt": "2026-12-28T18:30:45Z"},
        "database": "enwiki",
        "page_namespace": 0,
        "page_id": 7,
        "page_title": "Example article",
        "rev_id": rev_id,
        "rev_timestamp": "2026-12-28T18:23:45Z",
        "tags": list(tags),
        "prior_state": {"tags": list(prior)},
    }


class FakeSink:
    def __init__(self):
        self.published = []
        self.flushes = 0

    def publish_edit(self, event):
        self.published.append(("edit", event))

    def publish_revert(self, event):
        self.published.append(("revert", event))

    def flush(self, timeout=10.0):
        self.flushes += 1


def test_sse_frames_join_data_lines_and_keep_the_last_id():
    lines = [
        ": a comment from the server",
        "event: message",
        'id: [{"offset":1}]',
        'data: {"a":',
        "data: 1}",
        "",
        "data: not json",
        "",
        "data: [1, 2]",
        "",
        'data:{"b":2}',
        "",
        'data: {"cut": "off"}',
    ]

    frames = list(parse_sse_events(lines))

    assert frames == [('[{"offset":1}]', {"a": 1}), ('[{"offset":1}]', {"b": 2})]


def sse_body(event_id, payload):
    return f"id: {event_id}\ndata: {json.dumps(payload)}\n\n".encode()


def test_stream_resumes_from_the_last_event_after_errors_and_drops():
    seen_ids = []
    replies = iter(
        [
            httpx.Response(503),
            httpx.Response(200, content=sse_body("first", {"n": 1})),
            httpx.Response(200, content=sse_body("second", {"n": 2})),
        ]
    )

    def handler(request):
        seen_ids.append(request.headers.get("Last-Event-ID"))
        return next(replies)

    stream = SseStream(httpx.Client(transport=httpx.MockTransport(handler)), min_backoff=0)

    frames = list(itertools.islice(stream, 2))

    assert frames == [("first", {"n": 1}), ("second", {"n": 2})]
    assert seen_ids == [None, None, "first"]
    assert stream.reconnects == 2


@pytest.mark.parametrize("order", list(itertools.permutations(["create", "size", "tags"])))
def test_merger_joins_the_three_streams_in_any_arrival_order(order):
    merger = EventMerger()
    arrivals = {
        "create": lambda now: merger.on_revision_create(revision_create(), now),
        "size": lambda now: merger.on_recentchange(recent_change(), now),
        "tags": lambda now: merger.on_tags_change(tags_change(["mobile edit", "mw-undo"]), now),
    }
    for offset, name in enumerate(order):
        arrivals[name](NOW + offset * 0.1)

    [event] = merger.flush_ready(NOW + 10)

    assert (event.rev_id, event.diff, event.mobile, event.is_restore) == (1000, -300, True, True)


def test_merger_holds_a_fast_revert_until_its_edit_flushes():
    merger = EventMerger(merge_window_seconds=2.5)
    merger.on_revision_create(revision_create(1000), NOW)

    immediate = merger.on_tags_change(tags_change(["mw-reverted"], rev_id=1000), NOW + 1.0)

    assert immediate is None
    assert merger.drain_deferred_reverts() == []
    assert [event.rev_id for event in merger.flush_ready(NOW + 2.5)] == [1000]
    assert [revert.rev_id for revert in merger.drain_deferred_reverts()] == [1000]


def test_merger_publishes_a_repeated_edit_and_revert_once():
    merger = EventMerger()
    reverted = tags_change(["mw-reverted"], rev_id=999)

    merger.on_revision_create(revision_create(), NOW)
    merger.on_revision_create(revision_create(), NOW + 1)
    first = merger.on_tags_change(reverted, NOW + 2)
    second = merger.on_tags_change(reverted, NOW + 3)

    assert [event.rev_id for event in merger.flush_ready(NOW, force=True)] == [1000]
    assert merger.flush_ready(NOW + 100) == []
    assert first.rev_id == 999
    assert second is None


def test_merger_holds_edits_for_the_window_then_releases_them_oldest_first():
    merger = EventMerger(merge_window_seconds=2.5)
    merger.on_revision_create(revision_create(1002, at="2026-12-28T18:23:50Z"), NOW)
    merger.on_revision_create(revision_create(1001, at="2026-12-28T18:23:40Z"), NOW + 1)

    assert merger.flush_ready(NOW + 2.4) == []
    assert [event.rev_id for event in merger.flush_ready(NOW + 2.5)] == [1002]
    assert [event.rev_id for event in merger.flush_ready(NOW + 3.5)] == [1001]


def test_forced_flush_releases_every_pending_edit_in_time_order():
    merger = EventMerger()
    merger.on_revision_create(revision_create(1003, at="2026-12-28T18:23:45Z"), NOW)
    merger.on_revision_create(revision_create(1001, at="2026-12-28T18:23:45Z"), NOW)
    merger.on_revision_create(revision_create(1002, at="2026-12-28T18:23:44Z"), NOW)

    released = merger.flush_ready(NOW, force=True)

    assert [event.rev_id for event in released] == [1002, 1001, 1003]


def test_merger_forgets_a_size_change_whose_edit_never_came_within_a_minute():
    merger = EventMerger()
    merger.on_recentchange(recent_change(), NOW)
    merger.flush_ready(NOW + 61)

    merger.on_revision_create(revision_create(), NOW + 62)

    assert merger.flush_ready(NOW, force=True)[0].diff is None


def test_pump_routes_each_stream_and_publishes_everything_before_returning():
    frames = [
        (None, revision_create(1001)),
        (None, recent_change(1001)),
        (None, tags_change(["mw-reverted"], rev_id=900)),
        (None, {"meta": {"stream": "mediawiki.page-delete"}}),
        (None, revision_create(1002)),
    ]
    sink = FakeSink()

    stats = pump(frames, EventMerger(), sink, clock=lambda: NOW)

    assert [(kind, event.rev_id) for kind, event in sink.published] == [
        ("revert", 900),
        ("edit", 1001),
        ("edit", 1002),
    ]
    assert sink.published[1][1].diff == -300
    assert stats == {"edits_published": 2, "reverts_published": 1}
    assert sink.flushes == 1


def test_pump_stops_when_asked():
    stop = threading.Event()
    stop.set()
    frames = ((None, revision_create(rev_id)) for rev_id in itertools.count(1000))
    sink = FakeSink()

    stats = pump(frames, EventMerger(), sink, stop=stop, clock=lambda: NOW)

    assert stats["edits_published"] == 1


def edit_event(rev_id, at=int(NOW)):
    return EditEvent(
        **dict.fromkeys(EditEvent.__dataclass_fields__, False)
        | {
            "rev_id": rev_id,
            "page_id": 7,
            "page_title": "Example article",
            "user_key": 1,
            "at": at,
            "edit_count": 3,
            "registered_at": None,
            "parent_rev_id": None,
            "rev_sha1": None,
            "size": 100,
            "diff": 5,
            "summary_length": 0,
            "ingested_at": NOW,
        }
    )


def revert_event(rev_id, detected_at=int(NOW)):
    return RevertEvent(
        rev_id=rev_id,
        page_id=7,
        page_title="Example article",
        rev_at=detected_at - 30,
        detected_at=detected_at,
        tags=("mw-reverted",),
    )


def test_tape_holds_no_username_or_summary(tmp_path):
    merger = EventMerger()
    merger.on_revision_create(revision_create(), NOW)
    [edit] = merger.flush_ready(NOW, force=True)

    with TapeWriter(tmp_path) as tape:
        tape.write_edit(edit, now=NOW)

    [path] = tmp_path.iterdir()
    text = path.read_text()
    assert path.name == "2026-12-28T18.jsonl"
    assert "Private Person" not in text
    assert "Secret" not in text
    assert json.loads(text)["payload"]["rev_id"] == 1000


def test_prune_deletes_only_tape_hours_past_retention(tmp_path):
    def hour_file(hours_ago):
        moment = datetime.fromtimestamp(NOW - hours_ago * HOUR, UTC)
        return tmp_path / f"{moment:%Y-%m-%dT%H}.jsonl"

    old, older, recent = hour_file(25), hour_file(30), hour_file(1)
    unrelated = tmp_path / "notes.jsonl"
    for path in (old, older, recent, unrelated):
        path.write_text("")

    removed = TapeWriter(tmp_path, retention_hours=24).prune(NOW)

    assert removed == 2
    assert sorted(tmp_path.iterdir()) == sorted([recent, unrelated])


def test_tape_replays_the_exact_sequence_written(tmp_path):
    written = [
        (int(NOW), "edit", edit_event(1)),
        (int(NOW) + 5, "revert", revert_event(1, int(NOW) + 5)),
        (int(NOW) + 1, "edit", edit_event(2, int(NOW) + 1)),
    ]
    with TapeWriter(tmp_path) as tape:
        tape.write_edit(written[0][2], now=NOW)
        tape.write_revert(written[1][2], now=NOW + 10)
        tape.write_edit(written[2][2], now=NOW + HOUR)

    assert len(list(tmp_path.iterdir())) == 2
    assert list(iter_tape_events(tmp_path)) == written


@pytest.fixture
def history(tmp_path, edit):
    rows = [
        edit(1, 0, page=1, user=100, undone_by=3, undone_after=2),
        edit(2, 1, page=2, user=200, page_edits=1),
        edit(3, 2, page=1, user=300, is_restore=True, is_cluebot=True),
        edit(4, 3, page=3, user=400, undone_by=5, undone_after=1),
        edit(5, 4, page=3, user=400, is_restore=True),
        edit(6, 0, page=4, user=600, at=START + 2 * HOUR + 60),
    ]
    path = tmp_path / "2026-09.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
    return path


def test_history_replay_orders_edits_and_reverts_by_when_they_became_known(history):
    events = list(iter_parquet_events(history))

    assert [(at - START, kind, event.rev_id) for at, kind, event in events] == [
        (0, "edit", 1),
        (HOUR, "edit", 2),
        (2 * HOUR, "edit", 3),
        (2 * HOUR + 60, "edit", 6),
        (2 * HOUR + 60, "revert", 1),
        (3 * HOUR, "edit", 4),
        (4 * HOUR, "edit", 5),
        (4 * HOUR + 60, "revert", 4),
    ]


def test_history_replay_names_who_undid_each_edit_including_self_reverts(history):
    reverts = {
        event.rev_id: event for _, kind, event in iter_parquet_events(history) if kind == "revert"
    }

    assert reverts[1] == RevertEvent(
        rev_id=1,
        page_id=1,
        page_title="page:1",
        rev_at=START,
        detected_at=START + 2 * HOUR + 60,
        tags=("mw-reverted",),
        undone_by_rev_id=3,
        undone_by_user_key=300,
        undone_by_cluebot=True,
        reverted_after=2 * HOUR,
    )
    assert (reverts[4].undone_by_user_key, reverts[4].undone_by_cluebot) == (400, False)


def test_history_replay_builds_edits_like_the_live_parser(history):
    edits = {
        event.rev_id: event for _, kind, event in iter_parquet_events(history) if kind == "edit"
    }

    assert edits[1].has_parent is True
    assert edits[2].has_parent is False
    assert (edits[1].page_title, edits[1].user_key, edits[1].diff) == ("page:1", 100, 20)
    assert edits[1].ingested_at == START


def test_history_replay_is_deterministic(history):
    assert list(iter_parquet_events(history)) == list(iter_parquet_events(history))


def test_history_replay_window_keeps_reverts_of_chosen_edits(history):
    events = iter_parquet_events(history.parent, start="2026-09-21", limit=2)

    assert [(kind, event.rev_id) for _, kind, event in events] == [
        ("edit", 1),
        ("edit", 2),
        ("revert", 1),
    ]


def test_history_replay_window_drops_edits_outside_it(history):
    start = datetime.fromtimestamp(START + HOUR, UTC).isoformat()
    end = datetime.fromtimestamp(START + 3 * HOUR, UTC).isoformat()

    events = iter_parquet_events(history, start=start, end=end)

    assert [(kind, event.rev_id) for _, kind, event in events] == [
        ("edit", 2),
        ("edit", 3),
        ("edit", 6),
    ]


def test_replay_publishes_in_order_at_full_speed():
    events = [
        (10, "edit", edit_event(1)),
        (10, "revert", revert_event(9)),
        (20, "edit", edit_event(2)),
    ]
    sink, pauses = FakeSink(), []

    stats = replay_events(events, sink, sleep=pauses.append)

    assert [event.rev_id for _, event in sink.published] == [1, 9, 2]
    assert (stats["edits"], stats["reverts"], sink.flushes) == (2, 1, 1)
    assert pauses == []


def test_replay_keeps_event_spacing_scaled_by_speed_with_a_cap():
    events = [
        (100, "edit", edit_event(1)),
        (100, "edit", edit_event(2)),
        (110, "edit", edit_event(3)),
        (105, "revert", revert_event(1)),
        (1_000, "edit", edit_event(4)),
    ]
    pauses = []

    replay_events(events, FakeSink(), speed=2.0, sleep=pauses.append)

    assert pauses == [5.0, 10.0]


@integration
def test_publisher_round_trips_events_through_kafka(tmp_path):
    suffix = uuid.uuid4().hex[:12]
    config = LiveConfig(
        kafka_brokers=BROKERS,
        edits_topic=f"test.edits.{suffix}",
        reverts_topic=f"test.reverts.{suffix}",
    )
    edit, revert = edit_event(1), revert_event(1)
    admin = AdminClient({"bootstrap.servers": BROKERS})
    consumer = Consumer(
        {"bootstrap.servers": BROKERS, "group.id": suffix, "auto.offset.reset": "earliest"}
    )
    try:
        with KafkaPublisher(config, tape_dir=tmp_path) as publisher:
            publisher.publish_edit(edit)
            publisher.publish_revert(revert)
        ensure_topics(BROKERS, [config.edits_topic])

        consumer.subscribe([config.edits_topic, config.reverts_topic])
        received = {}
        for _ in range(60):
            if len(received) == 2:
                break
            if (message := consumer.poll(1.0)) is not None and message.error() is None:
                received[message.topic()] = (message.key(), message.value())
        resource = ConfigResource(ResourceType.TOPIC, config.edits_topic)
        settings = admin.describe_configs([resource])[resource].result()
    finally:
        consumer.close()
        for future in admin.delete_topics([config.edits_topic, config.reverts_topic]).values():
            future.result()

    assert received == {
        config.edits_topic: (b"7", edit.to_json().encode()),
        config.reverts_topic: (b"7", revert.to_json().encode()),
    }
    assert settings["retention.ms"].value == "86400000"
    assert [kind for _, kind, _ in iter_tape_events(tmp_path)] == ["edit", "revert"]
