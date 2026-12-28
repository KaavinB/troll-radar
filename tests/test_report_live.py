import json
import os
import subprocess
import sys
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.live.report_live import evaluate_live
from trollradar.live.store import InMemoryPredictionStore, PostgresStore
from trollradar.training.rival import MODEL as RIVAL_MODEL

START = 1_790_000_000  # 2026-09-21 14:13 UTC
HOUR = 3600
NOW = START + 10 * 24 * HOUR
POSTGRES_DSN = os.environ.get(
    "TROLLRADAR_POSTGRES_DSN", "postgresql://trollradar:trollradar@localhost:5432/trollradar"
)
integration = pytest.mark.skipif(
    os.environ.get("TROLLRADAR_INTEGRATION") != "1",
    reason="needs TROLLRADAR_INTEGRATION=1 and `docker compose up postgres`",
)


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
def store(request):
    if request.param == "memory":
        yield InMemoryPredictionStore()
        return
    with PostgresStore(request.getfixturevalue("postgres_conninfo")) as postgres:
        postgres.ensure_schema()
        yield postgres


@pytest.fixture
def facts_dir(tmp_path):
    backtest = {"facts": [{"what": "PR-AUC on all of them, us", "value": "0.625"}]}
    (tmp_path / "m1-backtest.json").write_text(json.dumps(backtest))
    return tmp_path


def add_edit(store, rev_id, risk, edit_at, page_id=1, outcome=None, rival_risk=None):
    store.insert_prediction(
        PredictionRecord(
            rev_id=rev_id,
            page_id=page_id,
            page_title=f"Page_{page_id}",
            user_key=100,
            edit_at=edit_at,
            predicted_at=edit_at + 1.5,
            latency_ms=100,
            risk=risk,
            flagged=risk >= 0.381,
            reason="Likely to be undone.",
            top_factors=(("size", 0.5),),
            daily_views=None,
            expected_views_at_risk=None,
            model_version="m1",
            features={"size": 900.0},
        )
    )
    if outcome == "stood":
        store.insert_outcome(
            OutcomeRecord(rev_id, edit_at + 48 * HOUR, junk=False, label_source="settled_48h")
        )
    elif outcome is not None:
        store.insert_outcome(
            OutcomeRecord(
                rev_id,
                settled_at=edit_at + outcome["seconds_up"],
                junk=True,
                reverted_at=edit_at + outcome["seconds_up"],
                seconds_up=outcome["seconds_up"],
                undone_by_user_key=555,
                undone_by_cluebot=outcome.get("cluebot", False),
                undo_rev_id=rev_id + 1000,
                undo_stood=outcome.get("stood", True),
            )
        )
    if rival_risk is not None:
        store.insert_rival_prediction(
            RivalRecord(rev_id, edit_at + 5.0, RIVAL_MODEL, rival_risk, 200)
        )


def test_empty_store_gives_zero_counts(store, facts_dir):
    facts = evaluate_live(store, now=NOW, facts_dir=facts_dir)

    assert facts == [
        ("First live edit scored", "none yet"),
        ("Last live edit scored", "none yet"),
        ("Live run length, days", "0.0"),
        ("New-user edits scored live", "0"),
        ("Typical seconds from save to score", "none yet"),
        ("Graded edits (48-hour check over)", "0"),
        ("Share of graded edits that were junk", "none yet"),
        ("Edits still awaiting their 48-hour check", "0"),
        ("Edits past 48 hours but not yet settled", "0"),
        ("Live accuracy", "waits for both junk and kept edits among graded edits"),
        ("Graded edits scored by both us and Wikipedia's AI", "0"),
    ]


def test_edit_undone_within_its_48_hours_is_not_graded_yet(store, facts_dir):
    add_edit(store, 1, risk=0.9, edit_at=START, outcome={"seconds_up": 300})
    add_edit(store, 2, risk=0.2, edit_at=START + HOUR, outcome="stood")
    add_edit(store, 3, risk=0.1, edit_at=NOW - 600, outcome={"seconds_up": 300})

    facts = dict(evaluate_live(store, now=NOW, facts_dir=facts_dir))

    assert facts["New-user edits scored live"] == "3"
    assert facts["Graded edits (48-hour check over)"] == "2"
    assert facts["Edits still awaiting their 48-hour check"] == "1"
    assert facts["Share of graded edits that were junk"] == "0.500"
    assert facts["Live PR-AUC, us"] == "1.000"


def test_edit_past_48_hours_without_outcome_is_counted_apart(store, facts_dir):
    add_edit(store, 1, risk=0.9, edit_at=START)

    facts = dict(evaluate_live(store, now=NOW, facts_dir=facts_dir))

    assert facts["Graded edits (48-hour check over)"] == "0"
    assert facts["Edits still awaiting their 48-hour check"] == "0"
    assert facts["Edits past 48 hours but not yet settled"] == "1"


def test_settled_live_run_is_graded_and_recalibrated(store, facts_dir):
    edits = [
        (1, 0.95, 1, {"seconds_up": 60, "cluebot": True}, 0.6),
        (2, 0.85, 2, {"seconds_up": 900, "stood": False}, 0.9),
        (3, 0.75, 1, "stood", 0.95),
        (4, 0.65, 2, {"seconds_up": 7200}, 0.3),
        (5, 0.55, 2, "stood", 0.5),
        (6, 0.30, 1, {"seconds_up": 30, "cluebot": True}, 0.2),
        (7, 0.05, 1, "stood", 0.01),
        (8, 0.05, 2, "stood", 0.02),
        (9, 0.05, 1, "stood", 0.03),
        (10, 0.05, 2, "stood", 0.04),
        (11, 0.05, 1, "stood", 0.05),
        (12, 0.05, 2, "stood", 0.06),
        (13, 0.05, 1, "stood", None),
        (14, 0.05, 2, "stood", None),
        (15, 0.05, 1, "stood", None),
        (16, 0.05, 2, "stood", None),
    ]
    for rev_id, risk, page_id, outcome, rival_risk in edits:
        edit_at = START + (rev_id - 1) * 3 * HOUR
        add_edit(store, rev_id, risk, edit_at, page_id, outcome, rival_risk)

    facts = evaluate_live(store, now=NOW, facts_dir=facts_dir, bootstrap_rounds=200)

    assert facts == [
        ("First live edit scored", "2026-09-21 14:13 UTC"),
        ("Last live edit scored", "2026-09-23 11:13 UTC"),
        ("Live run length, days", "1.9"),
        ("New-user edits scored live", "16"),
        ("Typical seconds from save to score", "1.5"),
        ("Graded edits (48-hour check over)", "16"),
        ("Share of graded edits that were junk", "0.250"),
        ("Edits still awaiting their 48-hour check", "0"),
        ("Edits past 48 hours but not yet settled", "0"),
        ("Live PR-AUC, us", "0.854"),
        ("October 2026 backtest PR-AUC, us", "0.625"),
        ("Live gap vs October 2026 backtest PR-AUC", "+0.229"),
        ("Frozen cut-off, set on September to catch half the junk", "0.381"),
        ("At the frozen cut-off: flags that were right", "60.0%"),
        ("At the frozen cut-off: junk caught", "75.0%"),
        ("At the frozen cut-off: false alarms", "2"),
        ("Live cut-off that catches half the graded junk", "0.850"),
        ("At the live cut-off: flags that were right", "100.0%"),
        ("At the live cut-off: junk caught", "50.0%"),
        ("At the live cut-off: false alarms", "0"),
        ("Flagged junk: typical minutes it stayed up", "15.0"),
        ("Flagged junk that stayed up more than 10 minutes", "66.7%"),
        ("Flagged junk that stayed up more than 1 hour", "33.3%"),
        ("Predicted 5% risk (10 edits): were junk", "0%"),
        ("Edits in risk bands with fewer than 10 edits, not shown", "6"),
        ("Graded junk undone by ClueBot NG", "2"),
        ("ClueBot NG flags that were right", "100.0%"),
        ("Our flags that were right, at the same number of flags", "50.0%"),
        ("Share of all junk ClueBot NG undid", "66.7%"),
        ("Junk later put back by an experienced editor", "25.0%"),
        ("Graded edits scored by both us and Wikipedia's AI", "12"),
        ("Live PR-AUC on them, us vs Wikipedia's AI", "0.854 vs 0.608"),
        ("Live lead in PR-AUC", "+0.246"),
        ("95% interval of our live lead", "+0.167 to +0.250"),
        (
            "Flags that were right when catching 50% of junk, us vs Wikipedia's AI",
            "100.0% vs 66.7%",
        ),
        ("False alarms when catching 50% of junk, us vs Wikipedia's AI", "0 vs 1"),
    ]


@pytest.mark.parametrize("outcome", ["stood", {"seconds_up": 120}], ids=["all_stood", "all_junk"])
def test_graded_edits_of_one_kind_give_no_accuracy(store, facts_dir, outcome):
    add_edit(store, 1, risk=0.9, edit_at=START, page_id=1, outcome=outcome, rival_risk=0.4)
    add_edit(store, 2, risk=0.1, edit_at=START + HOUR, page_id=2, outcome=outcome, rival_risk=0.6)

    facts = dict(evaluate_live(store, now=NOW, facts_dir=facts_dir))

    assert facts["Graded edits (48-hour check over)"] == "2"
    assert facts["Live accuracy"] == "waits for both junk and kept edits among graded edits"
    assert facts["Graded edits scored by both us and Wikipedia's AI"] == "2"
    assert "Live PR-AUC, us" not in facts
    assert "Live PR-AUC on them, us vs Wikipedia's AI" not in facts
    assert not any("nan" in str(value).lower() for value in facts.values())


def test_lead_interval_needs_more_than_one_page(store, facts_dir):
    add_edit(store, 1, risk=0.9, edit_at=START, outcome={"seconds_up": 120}, rival_risk=0.4)
    add_edit(store, 2, risk=0.1, edit_at=START + HOUR, outcome="stood", rival_risk=0.6)

    facts = dict(evaluate_live(store, now=NOW, facts_dir=facts_dir))

    assert facts["Live PR-AUC on them, us vs Wikipedia's AI"] == "1.000 vs 0.500"
    assert facts["95% interval of our live lead"] == "needs edits on 2 or more pages"


def test_missing_backtest_leaves_out_the_gap(store, tmp_path):
    add_edit(store, 1, risk=0.9, edit_at=START, outcome={"seconds_up": 120})
    add_edit(store, 2, risk=0.1, edit_at=START + HOUR, outcome="stood")

    facts = dict(evaluate_live(store, now=NOW, facts_dir=tmp_path))

    assert facts["Live PR-AUC, us"] == "1.000"
    assert "Live gap vs October 2026 backtest PR-AUC" not in facts


def test_importing_report_live_does_not_load_spark():
    code = "import sys, trollradar.live.report_live; print('pyspark' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.stdout.strip() == "False", result.stderr
