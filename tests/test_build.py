import pyarrow as pa
import pytest

from trollradar.features import FEATURES, edit_features, is_new_user, tag_features
from trollradar.memory import PageMemory, UserMemory
from trollradar.training import build
from trollradar.training.download import SCHEMA

REVIEWER = 900


def run(spark, edits):
    table = pa.Table.from_pylist(edits, schema=SCHEMA)
    rows = build.build(spark.createDataFrame(table)).collect()
    return {row["rev_id"]: row.asDict() for row in rows}


@pytest.fixture
def history(edit):
    """Two pages. Edit 10 is junk undone after 2 h; edit 11 lands before that and 12 after."""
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


@pytest.fixture
def rows(spark, history):
    return run(spark, history)


def test_only_visible_new_user_edits_to_existing_pages_are_scored(rows):
    assert set(rows) == {10, 11, 12, 30, 31, 32}


def test_junk_means_undone_by_someone_else_within_48_hours(rows):
    undone_by_reviewer, undone_by_self, undone_too_late = rows[10], rows[30], rows[32]

    assert undone_by_reviewer["junk"] and undone_by_reviewer["seconds_up"] == 2 * 3600
    assert not undone_by_self["junk"]
    assert not undone_too_late["junk"]


def test_an_edit_counts_as_undone_only_after_it_was_undone(rows):
    before_the_undo, after_the_undo = rows[11], rows[12]

    assert before_the_undo["page_undone_1d"] == 0
    assert after_the_undo["page_undone_1d"] > 0.9
    assert after_the_undo["user_undone_1d"] > 0.9


def test_a_row_does_not_count_the_edit_itself(rows):
    first_on_page = rows[10]

    assert first_on_page["page_edits_1d"] == 0
    assert first_on_page["user_edits_1d"] == 0


@pytest.mark.parametrize("rev_id", [11, 12, 32])
def test_deleting_the_future_changes_no_input(spark, history, rows, rev_id):
    now = next(e["at"] for e in history if e["rev_id"] == rev_id)
    never_undone = {"reverted": False, "reverted_by": None, "reverted_after": None}
    past = [
        e
        if e["reverted_after"] is None or e["at"] + e["reverted_after"] < now
        else e | never_undone
        for e in history
        if e["at"] <= now
    ]

    without_future = run(spark, past)[rev_id]

    assert {f: without_future[f] for f in FEATURES} == {f: rows[rev_id][f] for f in FEATURES}


def test_spark_matches_replaying_events_one_by_one(history, rows):
    """The live scorer handles all pages mixed together; Spark handles them one at a time."""
    junk = {e["rev_id"] for e in history if rows.get(e["rev_id"], {}).get("junk")}
    events = [(e["at"], build.EDIT, e["rev_id"], e) for e in history]
    events += [
        (e["at"] + e["reverted_after"] + build.KNOWN_AFTER, build.UNDONE, e["rev_id"], e)
        for e in history
        if e["rev_id"] in junk
    ]
    pages, users, live = {}, {}, {}

    for at, kind, rev_id, e in sorted(events, key=lambda event: event[:3]):
        page = pages.setdefault(e["page_id"], PageMemory())
        user = users.setdefault(e["user_key"], UserMemory())
        if kind == build.UNDONE:
            page.saw_undone(at, e["reverted_after"])
            user.saw_undone(at)
            continue
        is_new = is_new_user(e["is_bot"], e["logged_out"], e["edit_count"])
        live[rev_id] = (
            edit_features(e)
            + tag_features(e)
            + page.features(at, e["user_key"])
            + user.features(at)
        )
        page.saw_edit(at, e["user_key"], is_new)
        if is_new:
            user.saw_edit(at)

    for rev_id, row in rows.items():
        assert live[rev_id] == pytest.approx([row[f] for f in FEATURES], rel=1e-6)
