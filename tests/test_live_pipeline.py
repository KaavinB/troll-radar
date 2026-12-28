import httpx
import numpy as np
import pyarrow as pa
import pytest
import xgboost as xgb
from conftest import HOUR, START

from trollradar.live.checker import (
    AnswerChecker,
    LiveRivalScorer,
    MediaWikiUndoResolver,
    ResolvedUndo,
)
from trollradar.live.schema import EditEvent, RevertEvent, UndoneEvent
from trollradar.live.scorer import EditScorer, ParentSizeFetcher
from trollradar.live.store import InMemoryPredictionStore, InMemoryStateStore
from trollradar.training import build
from trollradar.training.download import SCHEMA, user_key
from trollradar.training.model import CHOSEN

REVIEWER = 900
EXPERIENCED = {"logged_out": False, "edit_count": 5000}
HISTORY_FIELDS = (
    *("logged_out", "edit_count", "registered_at", "is_bot", "is_cluebot", "size", "diff"),
    *("minor", "hidden", "summary_length", "in_section", "is_restore", "mobile"),
    *("visual_editor", "filter_tag"),
)


@pytest.fixture(scope="module")
def model():
    names = list(CHOSEN.features)
    rng = np.random.default_rng(0)
    x = rng.random((500, len(names)))
    y = x[:, names.index("page_undone_1d")] + x[:, names.index("user_undone_1d")] > 1
    data = xgb.DMatrix(x, label=y.astype(int), feature_names=names)
    params = {"objective": "binary:logistic", "max_depth": 3, "nthread": 1, "seed": 0}
    return xgb.train(params, data, num_boost_round=10)


def edit_event(rev_id, hours=0, page=1, user=100, **changes):
    """A logged-out user's plain edit to an old page, like the `edit` fixture."""
    fields = {
        "rev_id": rev_id,
        "page_id": page,
        "page_title": f"Page {page}",
        "user_key": user,
        "at": START + int(hours * HOUR),
        "logged_out": True,
        "edit_count": None,
        "registered_at": None,
        "is_bot": False,
        "is_cluebot": False,
        "has_parent": True,
        "parent_rev_id": None,
        "rev_sha1": None,
        "size": 1000,
        "diff": 20,
        "minor": False,
        "hidden": False,
        "summary_length": 0,
        "in_section": False,
        "is_restore": False,
        "mobile": False,
        "visual_editor": False,
        "filter_tag": False,
        "ingested_at": 0.0,
    }
    return EditEvent(**(fields | changes))


def revert_of(rev_id, hours, detected_hours, page=1, **replayed):
    return RevertEvent(
        rev_id=rev_id,
        page_id=page,
        page_title=f"Page {page}",
        rev_at=START + int(hours * HOUR),
        detected_at=START + int(detected_hours * HOUR),
        tags=("mw-reverted",),
        **replayed,
    )


class Pipeline:
    """The scorer and checker wired together as the Kafka topics would wire them."""

    def __init__(self, model, undo_resolver=None, state=None):
        self.state = InMemoryStateStore() if state is None else state
        self.predictions = InMemoryPredictionStore()
        self.scorer = EditScorer(model, self.state, self.predictions)
        self.checker = AnswerChecker(
            self.predictions, self.state, undo_resolver=undo_resolver, on_undone=self._undone
        )
        self.undone = []

    def _undone(self, event):
        self.undone.append(event)
        self.scorer.handle_undone(event)

    def edit(self, event):
        self.checker.handle_edit(event)
        return self.scorer.handle_edit(event, now=event.at + 0.25)

    def revert(self, event):
        return self.checker.handle_revert(event, now=event.detected_at)

    def replay(self, edits, reverts):
        """Edits come before undos at the same second, as in the Spark build."""
        timeline = [(e.at, build.EDIT, e.rev_id, e) for e in edits]
        timeline += [(r.detected_at, build.UNDONE, r.rev_id, r) for r in reverts]
        for *_, event in sorted(timeline, key=lambda item: item[:3]):
            if isinstance(event, EditEvent):
                self.edit(event)
            else:
                self.revert(event)


@pytest.fixture
def history(edit):
    """The history from test_build.py. Edit 10 is junk; 30 was self-reverted; 32 too late."""
    fix = {"user": REVIEWER, "logged_out": False, "edit_count": 5000}
    return [
        edit(10, 0, user=1, undone_by=20, undone_after=2),
        edit(11, 1, user=2),
        edit(20, 2, is_restore=True, **fix),
        edit(12, 3, user=1),
        edit(30, 0.5, page=2, user=1, undone_by=31, undone_after=0.5),
        edit(31, 1, page=2, user=1, is_restore=True),
        edit(32, 4, page=2, user=3, undone_by=33, undone_after=60),
        edit(33, 64, page=2, is_restore=True, **fix),
        edit(34, 65, page=2, user=4, page_edits=1),
        edit(35, 66, page=2, user=5, is_bot=True),
        edit(36, 67, page=2, user=6, hidden=True),
        edit(37, 68, page=2, user=None, hidden=True),
    ]


def live_edits(history):
    return [
        edit_event(
            e["rev_id"],
            page=e["page_id"],
            user=e["user_key"],
            at=e["at"],
            has_parent=e["page_edits"] > 1,
            **{name: e[name] for name in HISTORY_FIELDS},
        )
        for e in history
    ]


def live_reverts(history):
    """Reverts as a replay sends them, seen when the undone tag appears."""
    by_rev = {e["rev_id"]: e for e in history}
    return [
        RevertEvent(
            rev_id=e["rev_id"],
            page_id=e["page_id"],
            page_title=f"Page {e['page_id']}",
            rev_at=e["at"],
            detected_at=e["at"] + e["reverted_after"] + build.KNOWN_AFTER,
            tags=("mw-reverted",),
            undone_by_rev_id=e["reverted_by"],
            undone_by_user_key=by_rev[e["reverted_by"]]["user_key"],
            undone_by_cluebot=by_rev[e["reverted_by"]]["is_cluebot"],
            reverted_after=e["reverted_after"],
        )
        for e in history
        if e["reverted_by"] is not None
    ]


def test_live_scorer_matches_spark_build_features(spark, model, history):
    table = pa.Table.from_pylist(history, schema=SCHEMA)
    spark_rows = {
        row["rev_id"]: row.asDict() for row in build.build(spark.createDataFrame(table)).collect()
    }
    pipeline = Pipeline(model)

    pipeline.replay(live_edits(history), live_reverts(history))

    live = {row["rev_id"]: row["features"] for row in pipeline.predictions.recent_predictions(100)}
    expected = {
        rev_id: pytest.approx({name: row[name] for name in CHOSEN.features}, rel=1e-6)
        for rev_id, row in spark_rows.items()
    }
    assert len(CHOSEN.features) == 36
    assert live == expected
    live_junk = {rev_id for rev_id in live if pipeline.predictions.get_outcome(rev_id)}
    assert live_junk == {rev_id for rev_id, row in spark_rows.items() if row["junk"]}


def test_live_scorer_has_no_look_ahead(model):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(10, 0, user=1))
    pipeline.edit(edit_event(11, 1, user=2))
    before_the_undo = pipeline.predictions.get_prediction(11)

    pipeline.edit(edit_event(20, 2, user=REVIEWER, is_restore=True, **EXPERIENCED))
    pipeline.revert(
        revert_of(
            10,
            0,
            2 + 1 / 60,
            undone_by_rev_id=20,
            undone_by_user_key=REVIEWER,
            undone_by_cluebot=False,
            reverted_after=2 * HOUR,
        )
    )
    after_the_undo = pipeline.edit(edit_event(12, 3, user=1))

    assert before_the_undo["features"]["page_undone_1d"] == 0
    assert pipeline.predictions.get_prediction(11) == before_the_undo
    assert after_the_undo.features["page_undone_1d"] > 0.9
    assert after_the_undo.features["user_undone_1d"] > 0.9


def test_answer_checker_labels_undo_by_someone_else_within_48h_as_junk(model):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))
    pipeline.edit(edit_event(3, 2, user=REVIEWER, rev_sha1="base", is_restore=True, **EXPERIENCED))

    outcome = pipeline.revert(revert_of(2, 0, 2))

    assert (outcome.junk, outcome.seconds_up, outcome.undone_by_user_key) == (
        True,
        2 * HOUR,
        REVIEWER,
    )
    assert (outcome.undo_rev_id, outcome.undo_stood) == (3, True)
    assert pipeline.undone == [
        UndoneEvent(rev_id=2, page_id=1, user_key=1, at=START + 2 * HOUR, seconds_up=2 * HOUR)
    ]


@pytest.mark.parametrize(
    ("undoer", "undone_after"),
    [(1, 2 * HOUR), (REVIEWER, 48 * HOUR + 1)],
    ids=["self_revert", "after_48h"],
)
def test_answer_checker_ignores_self_reverts_and_late_undos(model, undoer, undone_after):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))
    undo_at = START + undone_after
    pipeline.edit(edit_event(3, user=undoer, at=undo_at, rev_sha1="base", is_restore=True))

    outcome = pipeline.revert(revert_of(2, 0, undone_after / HOUR))

    assert outcome is None
    assert pipeline.predictions.get_outcome(2) is None
    assert pipeline.undone == []


def test_answer_checker_marks_cluebot_undos(model):
    pipeline = Pipeline(model)
    cluebot = {"user": 777, "is_bot": True, "is_cluebot": True, **EXPERIENCED}
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))
    pipeline.edit(edit_event(3, 0.01, rev_sha1="base", is_restore=True, **cluebot))

    outcome = pipeline.revert(revert_of(2, 0, 0.01))

    assert outcome.junk and outcome.undone_by_cluebot


@pytest.mark.parametrize(
    ("reverser", "undo_stood"),
    [({"user": 901, **EXPERIENCED}, False), ({"user": 5}, True)],
    ids=["experienced_editor", "new_user"],
)
def test_answer_checker_undo_stands_unless_an_experienced_editor_reverses_it(
    model, reverser, undo_stood
):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))
    pipeline.edit(edit_event(3, 1, user=REVIEWER, rev_sha1="base", is_restore=True, **EXPERIENCED))
    pipeline.revert(revert_of(2, 0, 1))

    pipeline.edit(edit_event(4, 5, rev_sha1="new", is_restore=True, **reverser))
    pipeline.revert(revert_of(3, 1, 5))

    assert pipeline.predictions.get_outcome(2)["undo_stood"] is undo_stood


def test_answer_checker_settles_unreverted_predictions_as_not_junk_after_48h(model):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(2, 0, user=1))

    settled = pipeline.checker.settle_expired(now=START + 48 * HOUR)

    outcome = pipeline.predictions.get_outcome(2)
    assert settled["settled"] == 1
    assert (outcome["junk"], outcome["label_source"]) == (False, "settled_48h")


def test_answer_checker_finds_the_undoer_in_its_own_record_without_asking_wikipedia(model):
    asked = []
    pipeline = Pipeline(model, undo_resolver=lambda *args: asked.append(args))
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))
    pipeline.edit(edit_event(3, 1, user=REVIEWER, rev_sha1="base", **EXPERIENCED))

    outcome = pipeline.revert(revert_of(2, 0, 1))

    assert (outcome.undo_rev_id, outcome.label_source) == (3, "live_stream")
    assert asked == []


def test_answer_checker_completes_a_fast_revert_that_arrived_before_its_edit(model):
    pipeline = Pipeline(model)
    pipeline.edit(edit_event(1, -5, user=REVIEWER, rev_sha1="base", **EXPERIENCED))
    pipeline.edit(
        edit_event(3, 0.005, user=REVIEWER, rev_sha1="base", is_restore=True, **EXPERIENCED)
    )

    early = pipeline.revert(revert_of(2, 0, 0.005))
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))

    assert early is None
    assert pipeline.predictions.get_outcome(2)["junk"] is True
    assert [u.rev_id for u in pipeline.undone] == [2]


def test_answer_checker_completes_a_revert_that_arrived_before_its_edit_even_hours_later(model):
    pipeline = Pipeline(model)
    early = pipeline.revert(
        revert_of(
            2,
            0,
            5,
            undone_by_rev_id=3,
            undone_by_user_key=REVIEWER,
            undone_by_cluebot=False,
            reverted_after=5 * HOUR,
        )
    )
    pipeline.edit(edit_event(2, 0, user=1, rev_sha1="new"))

    assert early is None
    assert pipeline.predictions.get_outcome(2)["junk"] is True
    assert pipeline.checker.junk_recorded == 1
    assert [u.rev_id for u in pipeline.undone] == [2]


def test_answer_checker_pending_revert_survives_process_restart(model):
    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    first_checker = AnswerChecker(predictions, state)
    first_checker.handle_revert(
        revert_of(
            2,
            0,
            2,
            undone_by_rev_id=3,
            undone_by_user_key=REVIEWER,
            undone_by_cluebot=False,
            reverted_after=2 * HOUR,
        )
    )
    undone = []
    restarted_checker = AnswerChecker(predictions, state, on_undone=undone.append)

    restarted_checker.handle_edit(edit_event(2, 0, user=1, rev_sha1="new"))

    assert predictions.get_outcome(2)["junk"] is True
    assert restarted_checker.junk_recorded == 1
    assert [u.rev_id for u in undone] == [2]
    assert state.get_pending_revert(2) is None


class CrashingOutcomeStore(InMemoryPredictionStore):
    """Fails on the first outcome insert, simulating a crash before PostgreSQL commits."""

    def __init__(self):
        super().__init__()
        self.crashed = False

    def insert_outcome(self, outcome):
        if not self.crashed:
            self.crashed = True
            raise ConnectionError("Postgres went away")
        return super().insert_outcome(outcome)


def test_answer_checker_pending_revert_survives_crash_before_outcome_write(model):
    state, predictions = InMemoryStateStore(), CrashingOutcomeStore()
    undone = []
    checker = AnswerChecker(predictions, state, on_undone=undone.append)
    checker.handle_revert(
        revert_of(
            2,
            0,
            2,
            undone_by_rev_id=3,
            undone_by_user_key=REVIEWER,
            undone_by_cluebot=False,
            reverted_after=2 * HOUR,
        )
    )

    with pytest.raises(ConnectionError):
        checker.handle_edit(edit_event(2, 0, user=1, rev_sha1="new"))
    assert state.get_pending_revert(2) is not None
    assert predictions.get_outcome(2) is None

    checker.handle_edit(edit_event(2, 0, user=1, rev_sha1="new"))

    assert predictions.get_outcome(2)["junk"] is True
    assert [u.rev_id for u in undone] == [2]
    assert state.get_pending_revert(2) is None


def test_answer_checker_pending_revert_survives_crash_before_undone_emit(model):
    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    undone = []
    crashed = False

    def flaky_emit(event):
        nonlocal crashed
        if not crashed:
            crashed = True
            raise ConnectionError("Redpanda went away")
        undone.append(event)

    checker = AnswerChecker(predictions, state, on_undone=flaky_emit)
    checker.handle_revert(
        revert_of(
            2,
            0,
            2,
            undone_by_rev_id=3,
            undone_by_user_key=REVIEWER,
            undone_by_cluebot=False,
            reverted_after=2 * HOUR,
        )
    )

    with pytest.raises(ConnectionError):
        checker.handle_edit(edit_event(2, 0, user=1, rev_sha1="new"))
    assert predictions.get_outcome(2)["junk"] is True
    assert state.get_pending_revert(2) is not None
    assert undone == []

    checker.handle_edit(edit_event(2, 0, user=1, rev_sha1="new"))

    assert [u.rev_id for u in undone] == [2]
    assert state.get_pending_revert(2) is None


def test_answer_checker_skips_api_lookup_for_unrelated_old_reverts(model):
    asked = []
    pipeline = Pipeline(model, undo_resolver=lambda *args: asked.append(args))

    outcome = pipeline.revert(revert_of(999, -100, 0))

    assert outcome is None
    assert asked == []


def test_answer_checker_asks_wikipedia_when_its_record_cannot_tell(model):
    asked = []
    answer = ResolvedUndo(99, REVIEWER, False, START + HOUR, True, "mediawiki_api")

    def resolver(page_id, rev_id):
        asked.append((page_id, rev_id))
        return answer

    pipeline = Pipeline(model, undo_resolver=resolver)
    pipeline.edit(edit_event(2, 0, user=1))

    outcome = pipeline.revert(revert_of(2, 0, 1))

    assert asked == [(1, 2)]
    assert (outcome.junk, outcome.undo_rev_id, outcome.label_source) == (True, 99, "mediawiki_api")


class CrashingStateStore(InMemoryStateStore):
    """Loses the connection the first time memory is updated."""

    def __init__(self):
        super().__init__()
        self.crashed = False

    def record_edit_memory(self, *args):
        if not self.crashed:
            self.crashed = True
            raise ConnectionError("Redis went away")
        return super().record_edit_memory(*args)


def test_scorer_crash_recovery_no_duplicates_or_double_count_after_postgres_write(model):
    state, predictions = CrashingStateStore(), InMemoryPredictionStore()
    scorer = EditScorer(model, state, predictions)
    event = edit_event(2, 0, user=1)
    with pytest.raises(ConnectionError):
        scorer.handle_edit(event, now=event.at + 1)
    first = predictions.get_prediction(2)

    again = scorer.handle_edit(event, now=event.at + 99)

    assert again is None
    assert predictions.recent_predictions(10) == [first]
    assert first["predicted_at"] == event.at + 1
    assert state.get_page_memory(1).features(event.at, 1)[0] == 1.0
    assert state.get_user_memory(1).features(event.at)[0] == 1.0


def test_scorer_crash_recovery_no_duplicates_or_double_count_after_redis_write(model):
    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    scorer = EditScorer(model, state, predictions)
    event = edit_event(2, 0, user=1)
    first = scorer.handle_edit(event, now=event.at + 1)

    again = scorer.handle_edit(event, now=event.at + 99)

    assert again is None
    assert len(predictions.recent_predictions(10)) == 1
    assert predictions.get_prediction(2)["predicted_at"] == first.predicted_at
    assert state.get_page_memory(1).features(event.at, 1)[0] == 1.0
    assert state.get_user_memory(1).features(event.at)[0] == 1.0


def test_replay_pipeline_is_deterministic(model, history):
    first, second = Pipeline(model), Pipeline(model)

    first.replay(live_edits(history), live_reverts(history))
    second.replay(live_edits(history), live_reverts(history))

    rev_ids = [e["rev_id"] for e in history]
    assert len(first.predictions.recent_predictions(100)) == 6
    assert first.predictions.recent_predictions(100) == second.predictions.recent_predictions(100)
    assert [first.predictions.get_outcome(rev) for rev in rev_ids] == [
        second.predictions.get_outcome(rev) for rev in rev_ids
    ]


def test_delayed_live_undo_never_moves_clock_backwards(model):
    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    scorer = EditScorer(model, state, predictions)
    scorer.handle_edit(edit_event(1, user=1, at=1000), now=1000)
    scorer.handle_edit(edit_event(2, user=1, at=5000), now=5000)
    page_edits = state.get_page_memory(1).counts.read(5000)[:5]
    user_edits = state.get_user_memory(1).counts.read(5000)[:2]

    scorer.handle_undone(UndoneEvent(rev_id=1, page_id=1, user_key=1, at=2000, seconds_up=900))

    page, user = state.get_page_memory(1), state.get_user_memory(1)
    assert (page.counts.at, user.counts.at) == (5000, 5000)
    assert page.counts.read(5000)[:5] == page_edits
    assert user.counts.read(5000)[:2] == user_edits


def test_scorer_fills_a_missing_diff_from_the_cached_parent_size(model):
    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    scorer = EditScorer(model, state, predictions)
    scorer.handle_edit(edit_event(1, 0, user=REVIEWER, size=900, **EXPERIENCED))

    record = scorer.handle_edit(edit_event(2, 1, user=1, parent_rev_id=1, size=1000, diff=None))

    assert record.features["diff"] == 100


def test_scorer_asks_for_the_parent_size_when_it_is_not_cached(model):
    asked = []

    def parent_size(rev_id):
        asked.append(rev_id)
        return 950

    state, predictions = InMemoryStateStore(), InMemoryPredictionStore()
    scorer = EditScorer(model, state, predictions, parent_size_fetcher=parent_size)

    record = scorer.handle_edit(edit_event(2, 1, user=1, parent_rev_id=1, size=1000, diff=None))

    assert record.features["diff"] == 50
    assert asked == [1]
    assert state.get_rev_size(1) == 950


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parent_size_fetcher_reads_the_size_and_survives_errors():
    sizes = mock_client(
        lambda request: httpx.Response(
            200, json={"query": {"pages": [{"revisions": [{"size": 4321}]}]}}
        )
    )
    broken = mock_client(lambda request: httpx.Response(503))

    assert ParentSizeFetcher(sizes)(7) == 4321
    assert ParentSizeFetcher(broken)(7) is None


def wiki_api(request):
    params = request.url.params
    if params.get("list") == "users":
        return httpx.Response(
            200, json={"query": {"users": [{"userid": 42, "editcount": 5000, "groups": ["user"]}]}}
        )
    edit = {
        "revid": 2,
        "sha1": "new",
        "timestamp": "2026-12-28T10:00:00Z",
        "userid": 0,
        "user": "1.2.3.4",
    }
    if params["rvdir"] == "older":
        versions = [edit, {"revid": 1, "sha1": "base", "timestamp": "2026-12-28T09:00:00Z"}]
    else:
        undo = {
            "revid": 3,
            "sha1": "base",
            "timestamp": "2026-12-28T12:00:00Z",
            "userid": 42,
            "user": "Reviewer",
        }
        versions = [edit, undo]
    return httpx.Response(200, json={"query": {"pages": [{"revisions": versions}]}})


def test_mediawiki_resolver_finds_the_restoring_version_and_hashes_its_author():
    resolver = MediaWikiUndoResolver(mock_client(wiki_api), calls_per_second=1000)

    resolved = resolver.resolve(page_id=1, rev_id=2)

    assert resolved == ResolvedUndo(
        undo_rev_id=3,
        undone_by_user_key=user_key("42", "Reviewer"),
        undone_by_cluebot=False,
        reverted_at=1_798_459_200,
        undoer_is_experienced=True,
        label_source="mediawiki_api",
    )


def test_mediawiki_resolver_returns_none_when_wikipedia_fails():
    resolver = MediaWikiUndoResolver(
        mock_client(lambda request: httpx.Response(500)), calls_per_second=1000
    )

    assert resolver.resolve(page_id=1, rev_id=2) is None


@pytest.mark.parametrize(
    ("reply", "risk"),
    [
        (httpx.Response(200, json={"output": {"probabilities": {"true": 0.73}}}), 0.73),
        (httpx.Response(422, json={"detail": "revision not found"}), None),
    ],
    ids=["scored", "gone"],
)
def test_live_rival_scorer_records_the_risk_or_its_absence(reply, risk):
    rival = LiveRivalScorer(mock_client(lambda request: reply), calls_per_second=1000)

    record = rival.score(5)

    assert (record.rev_id, record.risk, record.status_code) == (5, risk, reply.status_code)
