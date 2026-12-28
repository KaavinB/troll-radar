import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from trollradar.live.config import LiveConfig
from trollradar.live.drills import (
    _isolated_env,
    _redis_db_url,
    next_day,
    throughput_metrics,
    verify_recovery,
)

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        ("2026-10-01", "2026-10-02"),
        ("2026-10-31", "2026-11-01"),
        ("2026-12-31", "2027-01-01"),
        ("2028-02-28", "2028-02-29"),
        ("2028-02-29", "2028-03-01"),
    ],
)
def test_next_day(day, expected):
    assert next_day(day) == expected


def test_next_day_rejects_text_that_is_not_a_date():
    with pytest.raises(ValueError):
        next_day("2026-13-01")


def test_verify_recovery_passes_when_runs_match():
    predictions = {1: 0.9, 2: 0.1}
    outcomes = {1: True}

    result = verify_recovery(predictions, {1: 0.8, 2: 0.2}, 2, outcomes, {1: True})

    assert result == {
        "lost_predictions": 0,
        "extra_predictions": 0,
        "duplicate_predictions": 0,
        "outcome_mismatches": 0,
    }


@pytest.mark.parametrize(
    ("crash_predictions", "total_rows", "crash_outcomes", "problem"),
    [
        ({1: 0.9}, 1, {1: True}, "'lost_predictions': 1"),
        ({1: 0.9, 2: 0.1, 3: 0.5}, 3, {1: True}, "'extra_predictions': 1"),
        ({1: 0.9, 2: 0.1}, 3, {1: True}, "'duplicate_predictions': 1"),
        ({1: 0.9, 2: 0.1}, 2, {1: False}, "'outcome_mismatches': 1"),
        ({1: 0.9, 2: 0.1}, 2, {}, "'outcome_mismatches': 1"),
    ],
)
def test_verify_recovery_fails_on_any_difference(
    crash_predictions, total_rows, crash_outcomes, problem
):
    with pytest.raises(AssertionError, match=problem):
        verify_recovery({1: 0.9, 2: 0.1}, crash_predictions, total_rows, {1: True}, crash_outcomes)


def test_throughput_metrics():
    metrics = throughput_metrics(
        edits=900, reverts=100, producer_s=2.0, checker_s=4.0, scorer_s=4.0
    )

    assert metrics == {
        "producer_events_per_sec": 500.0,
        "checker_events_per_sec": 250.0,
        "scorer_edits_per_sec": 225.0,
        "end_to_end_seconds": 10.0,
        "realtime_speedup": 8640.0,
    }


def test_throughput_metrics_gives_no_rate_for_a_stage_that_took_no_time():
    metrics = throughput_metrics(edits=10, reverts=0, producer_s=0.0, checker_s=0.0, scorer_s=0.0)

    assert metrics["producer_events_per_sec"] is None
    assert metrics["checker_events_per_sec"] is None
    assert metrics["scorer_edits_per_sec"] is None
    assert metrics["realtime_speedup"] is None


def test_throughput_metrics_stays_finite_for_tiny_times():
    metrics = throughput_metrics(
        edits=10, reverts=0, producer_s=1e-9, checker_s=1e-9, scorer_s=1e-9
    )

    assert all(math.isfinite(value) for value in metrics.values())


def test_drills_use_a_spare_redis_database():
    assert _redis_db_url("redis://:secret@cache:6379/0", 2) == "redis://:secret@cache:6379/2"


def test_isolated_env_refuses_the_live_redis_database():
    live = LiveConfig(redis_url="redis://localhost:6379/2")

    with pytest.raises(ValueError, match="live state"), _isolated_env(live, redis_db=2):
        pass


def test_ci_workflow_lints_and_tests_against_redis_and_postgres():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    job = workflow["jobs"]["test"]
    commands = [step.get("run") for step in job["steps"]]
    integration = next(step for step in job["steps"] if "test_live_store.py" in step.get("run", ""))

    # YAML 1.1 reads the bare key `on` as true.
    assert set(workflow[True]) == {"push", "pull_request"}
    assert job["services"]["redis"]["image"] == "redis:7.4-alpine"
    assert job["services"]["postgres"]["image"] == "postgres:16-alpine"
    assert "uv run ruff check ." in commands
    assert "uv run ruff format --check ." in commands
    assert "uv run pytest -q" in commands
    assert integration["env"]["TROLLRADAR_INTEGRATION"] == "1"


def test_importing_drills_does_not_import_spark():
    check = "import sys, trollradar.live.drills; sys.exit('pyspark' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
