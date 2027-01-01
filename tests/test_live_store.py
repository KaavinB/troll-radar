import json
import math
import os
import uuid

import psycopg
import pytest
import redis
from psycopg import sql
from psycopg.conninfo import make_conninfo

from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.live.store import (
    InMemoryPredictionStore,
    InMemoryStateStore,
    PostgresStore,
    RedisStateStore,
)
from trollradar.memory import DAY, HOUR, FadingCounts, PageMemory, UserMemory

START = 1_790_000_000
REDIS_URL = os.environ.get("TROLLRADAR_REDIS_URL", "redis://localhost:6379/0")
POSTGRES_DSN = os.environ.get(
    "TROLLRADAR_POSTGRES_DSN", "postgresql://trollradar:trollradar@localhost:5432/trollradar"
)
integration = pytest.mark.skipif(
    os.environ.get("TROLLRADAR_INTEGRATION") != "1",
    reason="needs TROLLRADAR_INTEGRATION=1 and `docker compose up redis postgres`",
)


@pytest.fixture(params=["memory", pytest.param("redis", marks=integration)])
def state_store(request):
    if request.param == "memory":
        yield InMemoryStateStore()
        return
    prefix = f"test-{uuid.uuid4().hex}"
    with RedisStateStore(REDIS_URL, key_prefix=prefix) as store:
        yield store
    with redis.Redis.from_url(REDIS_URL) as client:
        for key in client.scan_iter(f"{prefix}:*"):
            client.delete(key)


@pytest.fixture
def postgres_conninfo():
    """A throwaway schema, since rows in the predictions table can never be deleted."""
    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES_DSN, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            yield make_conninfo(POSTGRES_DSN, options=f"-c search_path={schema}")
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture(params=["memory", pytest.param("postgres", marks=integration)])
def prediction_store(request):
    if request.param == "memory":
        yield InMemoryPredictionStore()
        return
    conninfo = request.getfixturevalue("postgres_conninfo")
    with PostgresStore(conninfo) as store:
        store.ensure_schema()
        yield store


def busy_page():
    page = PageMemory()
    page.saw_edit(START, user=7, is_new=True)
    page.saw_edit(START + HOUR, user=8, is_new=False)
    page.saw_undone(START + 2 * HOUR, seconds_up=3 * HOUR)
    return page


def busy_user():
    user = UserMemory()
    user.saw_edit(START)
    user.saw_undone(START + HOUR)
    return user


def prediction(rev_id, edit_at=START, flagged=False, risk=0.2, latency_ms=40, **changes):
    fields = {
        "rev_id": rev_id,
        "page_id": 1,
        "page_title": "Example",
        "user_key": 100,
        "edit_at": edit_at,
        "predicted_at": edit_at + 1.5,
        "latency_ms": latency_ms,
        "risk": risk,
        "flagged": flagged,
        "reason": "new user, large removal",
        "top_factors": (("diff", 0.31), ("logged_out", 0.12)),
        "daily_views": 1200.0,
        "expected_views_at_risk": 25.5,
        "model_version": "m1",
        "features": {"diff": -500.0, "logged_out": 1.0},
    }
    return PredictionRecord(**(fields | changes))


def seen(store, rev_id, edit_at, page_id=1):
    store.record_seen_revision(
        rev_id,
        page_id,
        user_key=100,
        edit_at=edit_at,
        rev_sha1=f"sha{rev_id}",
        is_new=True,
        is_bot=False,
        is_cluebot=False,
        is_restore=False,
    )


def test_fading_counts_round_trip_keeps_values_and_time():
    counts = FadingCounts((DAY, 7 * DAY))
    counts.add(START, (1.0, 2.5))

    restored = FadingCounts.from_dict(json.loads(json.dumps(counts.to_dict())))

    assert (restored.half_lives, restored.values, restored.at) == (
        counts.half_lives,
        counts.values,
        counts.at,
    )


@pytest.mark.parametrize(
    "page",
    [PageMemory(), busy_page()],
    ids=["empty", "busy"],
)
def test_page_memory_round_trip_is_exact(page):
    restored = PageMemory.from_dict(json.loads(json.dumps(page.to_dict())))

    assert restored.to_dict() == page.to_dict()
    assert restored.features(START + DAY, 7) == page.features(START + DAY, 7)


@pytest.mark.parametrize(
    ("user", "is_new"),
    [(None, False), (5, True), (5, False)],
)
def test_page_memory_round_trip_keeps_last_editor(user, is_new):
    page = PageMemory()
    page.saw_edit(START, user, is_new)

    restored = PageMemory.from_dict(json.loads(json.dumps(page.to_dict())))

    assert (restored.last_user, restored.last_was_new) == (user, is_new)


@pytest.mark.parametrize("user", [UserMemory(), busy_user()], ids=["empty", "busy"])
def test_user_memory_round_trip_is_exact(user):
    restored = UserMemory.from_dict(json.loads(json.dumps(user.to_dict())))

    assert restored.to_dict() == user.to_dict()
    assert restored.features(START + DAY) == user.features(START + DAY)


def test_restoring_counts_with_other_half_lives_fails():
    saved = UserMemory().to_dict()
    saved["counts"]["half_lives"] = [HOUR, HOUR, HOUR, HOUR]

    with pytest.raises(ValueError, match="half-lives"):
        UserMemory.from_dict(saved)


def test_state_store_memory_matches_direct_memory(state_store):
    page, user = PageMemory(), UserMemory()
    state_store.record_edit_memory(1, 1, 7, START, is_new=True)
    page.saw_edit(START, 7, True)
    user.saw_edit(START)
    state_store.record_edit_memory(2, 1, 8, START + 0.5 * HOUR, is_new=False)
    page.saw_edit(START + 0.5 * HOUR, 8, False)
    state_store.record_undone_memory(1, 1, 7, START + 2 * HOUR, seconds_up=2 * HOUR)
    page.saw_undone(START + 2 * HOUR, 2 * HOUR)
    user.saw_undone(START + 2 * HOUR)
    state_store.record_edit_memory(3, 1, 7, START + 3.25 * DAY, is_new=True)
    page.saw_edit(START + 3.25 * DAY, 7, True)
    user.saw_edit(START + 3.25 * DAY)
    state_store.record_undone_memory(3, 1, 7, START + 3.5 * DAY, seconds_up=0.25 * DAY)
    page.saw_undone(START + 3.5 * DAY, 0.25 * DAY)
    user.saw_undone(START + 3.5 * DAY)

    stored_page, stored_user = state_store.get_page_memory(1), state_store.get_user_memory(7)

    later, close = START + 40 * DAY, {"rel": 1e-12, "abs": 1e-12}
    assert stored_page.counts.values == pytest.approx(page.counts.values, **close)
    assert stored_user.counts.values == pytest.approx(user.counts.values, **close)
    assert stored_page.features(later, 7) == pytest.approx(page.features(later, 7), **close)
    assert stored_user.features(later) == pytest.approx(user.features(later), **close)


def test_duplicate_edit_is_counted_once(state_store):
    first = state_store.record_edit_memory(1, 1, 7, START, is_new=True)

    again = state_store.record_edit_memory(1, 1, 7, START + HOUR, is_new=True)

    assert (first, again) == (True, False)
    assert state_store.is_edit_applied(1)
    assert state_store.get_page_memory(1).counts.values[0] == 1.0
    assert state_store.get_page_memory(1).last_edit == START
    assert state_store.get_user_memory(7).counts.values[0] == 1.0


def test_out_of_order_ancient_edit_never_overflows_fading_counts(state_store):
    """Undeleted historical Wikipedia revisions can arrive years behind the page's latest edit."""
    ancient = START - 20 * 365 * DAY
    state_store.record_edit_memory(1, 1, 7, START, is_new=True)
    state_store.record_edit_memory(2, 1, 7, ancient, is_new=True)

    page = state_store.get_page_memory(1)
    user = state_store.get_user_memory(7)

    assert page.counts.at == START
    assert user.counts.at == START
    assert all(math.isfinite(v) and v <= 10.0 for v in page.counts.values)
    assert all(math.isfinite(v) and v <= 10.0 for v in user.counts.values)
    assert all(math.isfinite(v) for v in page.features(ancient, 7))
    assert all(math.isfinite(v) for v in user.features(ancient))
    assert page.features(ancient, 7)[11] >= 0.0  # page_hours_since_edit


def test_fading_counts_self_heals_corrupted_inf_and_huge_values():
    page = PageMemory()
    page.counts.at = START
    page.counts.values[0] = float("inf")
    page.counts.values[1] = float("nan")
    page.counts.values[2] = 1e99

    features = page.features(START + HOUR, 7)

    assert all(math.isfinite(v) and abs(v) <= 1e30 for v in features)
    assert page.counts.read(START + HOUR)[:3] == [0.0, 0.0, 0.0]


def test_duplicate_undone_is_counted_once(state_store):
    first = state_store.record_undone_memory(1, 1, 7, START, seconds_up=HOUR)

    again = state_store.record_undone_memory(1, 1, 7, START, seconds_up=HOUR)

    assert (first, again) == (True, False)
    assert state_store.is_undo_applied(1)
    assert not state_store.is_edit_applied(1)
    assert state_store.get_page_memory(1).counts.values[5] == 1.0
    assert state_store.get_user_memory(7).counts.values[2] == 1.0


def test_edit_without_user_updates_page_only(state_store):
    state_store.record_edit_memory(1, 1, 7, START, is_new=True)

    state_store.record_edit_memory(2, 1, None, START, is_new=True)

    page = state_store.get_page_memory(1)
    assert page.last_user is None
    assert page.counts.values[0] == 2.0
    assert state_store.get_user_memory(7).counts.values[0] == 1.0


def test_experienced_edit_leaves_user_memory_alone(state_store):
    state_store.record_edit_memory(1, 1, 7, START, is_new=False)

    user = state_store.get_user_memory(7)

    assert user.to_dict() == UserMemory().to_dict()
    assert state_store.get_page_memory(1).last_was_new is False


def test_changing_returned_memory_does_not_change_the_store(state_store):
    state_store.record_edit_memory(1, 1, 7, START, is_new=True)

    state_store.get_page_memory(1).saw_edit(START + HOUR, 8, False)

    assert state_store.get_page_memory(1).last_user == 7


def test_pageviews_cache_tells_a_miss_from_a_cached_none(state_store):
    state_store.cache_pageviews("Quiet page", None)
    state_store.cache_pageviews("Busy page", 1234.5)

    assert state_store.get_pageviews("Never asked") == (False, None)
    assert state_store.get_pageviews("Quiet page") == (True, None)
    assert state_store.get_pageviews("Busy page") == (True, 1234.5)


def test_pending_revert_stays_until_explicitly_deleted(state_store):
    state_store.save_pending_revert(42, '{"rev_id":42}')

    assert state_store.get_pending_revert(42) == '{"rev_id":42}'
    assert state_store.get_pending_revert(42) == '{"rev_id":42}'

    state_store.delete_pending_revert(42)

    assert state_store.get_pending_revert(42) is None


def test_rev_size_cache(state_store):
    state_store.cache_rev_size(1, 5120)

    assert state_store.get_rev_size(1) == 5120
    assert state_store.get_rev_size(2) is None


def test_recent_page_revisions_keep_the_newest_thirty(state_store):
    for rev_id in range(1, 36):
        state_store.record_page_revision(1, {"rev_id": rev_id, "user_key": rev_id * 10})

    recent = state_store.get_recent_page_revisions(1)

    assert [rev["rev_id"] for rev in recent] == list(range(35, 5, -1))
    assert recent[0] == {"rev_id": 35, "user_key": 350}
    assert [rev["rev_id"] for rev in state_store.get_recent_page_revisions(1, limit=3)] == [
        35,
        34,
        33,
    ]
    assert state_store.get_recent_page_revisions(2) == []


def test_recording_a_page_revision_twice_keeps_one_copy(state_store):
    state_store.record_page_revision(1, {"rev_id": 5, "user_key": 1})

    state_store.record_page_revision(1, {"rev_id": 5, "user_key": 2})

    assert state_store.get_recent_page_revisions(1) == [{"rev_id": 5, "user_key": 2}]


def test_prediction_is_never_overwritten(prediction_store):
    original = prediction(1, risk=0.9, flagged=True)

    first = prediction_store.insert_prediction(original)
    again = prediction_store.insert_prediction(prediction(1, risk=0.1))

    stored = prediction_store.get_prediction(1)
    assert (first, again) == (True, False)
    assert (stored["risk"], stored["flagged"]) == (0.9, True)
    assert stored["top_factors"] == [["diff", 0.31], ["logged_out", 0.12]]
    assert stored["features"] == {"diff": -500.0, "logged_out": 1.0}
    assert prediction_store.get_prediction(2) is None


def test_recent_predictions_are_newest_first_and_can_be_only_flagged(prediction_store):
    prediction_store.insert_prediction(prediction(1, edit_at=START, flagged=True))
    prediction_store.insert_prediction(prediction(2, edit_at=START + 10))
    prediction_store.insert_prediction(prediction(3, edit_at=START + 20, flagged=True))

    everything = prediction_store.recent_predictions()
    flagged = prediction_store.recent_predictions(flagged_only=True)

    assert [row["rev_id"] for row in everything] == [3, 2, 1]
    assert [row["rev_id"] for row in flagged] == [3, 1]
    assert [row["rev_id"] for row in prediction_store.recent_predictions(limit=1)] == [3]


def test_outcome_and_rival_score_are_stored_once(prediction_store):
    junk = OutcomeRecord(1, START + 100.0, junk=True, reverted_at=START + 60, seconds_up=60)
    rival = RivalRecord(1, START + 2.0, "revertrisk", 0.7, 200)

    assert prediction_store.insert_outcome(junk)
    assert not prediction_store.insert_outcome(OutcomeRecord(1, START + 200.0, junk=False))
    assert prediction_store.insert_rival_prediction(rival)
    assert not prediction_store.insert_rival_prediction(rival)
    assert prediction_store.get_outcome(1)["junk"] is True
    assert prediction_store.get_outcome(1)["label_source"] == "live_stream"


def test_settling_labels_only_predictions_past_the_horizon(prediction_store):
    prediction_store.insert_prediction(prediction(1, edit_at=START))
    prediction_store.insert_prediction(prediction(2, edit_at=START + 10))
    prediction_store.insert_prediction(prediction(3, edit_at=START - DAY))
    prediction_store.insert_outcome(OutcomeRecord(3, START + 5.0, junk=True))
    now = START + 48 * HOUR

    settled = prediction_store.settle_expired_predictions(now)

    assert settled == 1
    assert prediction_store.get_outcome(1)["junk"] is False
    assert prediction_store.get_outcome(1)["label_source"] == "settled_48h"
    assert prediction_store.get_outcome(1)["settled_at"] == now
    assert prediction_store.get_outcome(2) is None
    assert prediction_store.get_outcome(3)["junk"] is True
    assert prediction_store.settle_expired_predictions(now) == 0


def test_undo_reversed_within_the_horizon_marks_the_undo_as_not_stood(prediction_store):
    reverted_at = START + 60
    for rev_id, undo_rev_id in [(1, 101), (2, 102)]:
        prediction_store.insert_outcome(
            OutcomeRecord(
                rev_id,
                reverted_at + 1.0,
                junk=True,
                reverted_at=reverted_at,
                undo_rev_id=undo_rev_id,
            )
        )

    inside = prediction_store.mark_undo_reversed(101, reverted_at + 48 * 3600)
    outside = prediction_store.mark_undo_reversed(102, reverted_at + 48 * 3600 + 1)

    assert (inside, outside) == (1, 0)
    assert prediction_store.get_outcome(1)["undo_stood"] is False
    assert prediction_store.get_outcome(2)["undo_stood"] is None
    assert prediction_store.mark_undo_reversed(101, reverted_at + 120) == 0


def test_live_summary_counts_what_was_stored(prediction_store):
    for rev_id, flagged, latency_ms in [
        (1, True, 30),
        (2, False, 50),
        (3, True, 90),
        (4, False, 10),
    ]:
        prediction_store.insert_prediction(
            prediction(rev_id, flagged=flagged, latency_ms=latency_ms)
        )
    prediction_store.insert_outcome(
        OutcomeRecord(1, START + 1.0, junk=True, undone_by_cluebot=True)
    )
    prediction_store.insert_outcome(OutcomeRecord(2, START + 1.0, junk=True))
    prediction_store.insert_outcome(OutcomeRecord(3, START + 1.0, junk=False))
    prediction_store.insert_rival_prediction(RivalRecord(1, START + 1.0, "revertrisk", 0.4, 200))
    prediction_store.insert_rival_prediction(RivalRecord(2, START + 1.0, "revertrisk", None, 503))

    summary = prediction_store.live_summary()

    assert summary == {
        "predictions": 4,
        "flagged": 2,
        "outcomes": 3,
        "junk": 2,
        "cluebot_junk": 1,
        "rival_scored": 1,
        "median_latency_ms": 40.0,
    }


def test_live_summary_of_an_empty_store(prediction_store):
    summary = prediction_store.live_summary()

    assert summary["predictions"] == 0
    assert summary["median_latency_ms"] is None


def test_seen_revisions_are_listed_newest_first_and_pruned_by_age(prediction_store):
    seen(prediction_store, 1, START)
    seen(prediction_store, 2, START + 10)
    seen(prediction_store, 3, START + 10)
    seen(prediction_store, 4, START + 5, page_id=2)

    newest = prediction_store.get_page_revisions(1)
    pruned = prediction_store.prune_seen_revisions(START + 10)

    assert [row["rev_id"] for row in newest] == [3, 2, 1]
    assert prediction_store.get_seen_revision(2)["rev_sha1"] == "sha2"
    assert pruned == 2
    assert prediction_store.get_seen_revision(1) is None
    assert [row["rev_id"] for row in prediction_store.get_page_revisions(1)] == [3, 2]


@integration
@pytest.mark.parametrize(
    "statement",
    ["UPDATE predictions SET risk = 0.0", "DELETE FROM predictions", "TRUNCATE predictions"],
)
def test_postgres_refuses_to_change_predictions(postgres_conninfo, statement):
    with PostgresStore(postgres_conninfo) as store:
        store.ensure_schema()
        store.ensure_schema()
        store.insert_prediction(prediction(1, risk=0.9))

    with (
        psycopg.connect(postgres_conninfo, autocommit=True) as conn,
        pytest.raises(psycopg.errors.RaiseException, match="append-only"),
    ):
        conn.execute(statement)
