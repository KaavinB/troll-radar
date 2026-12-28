import json
import math
import os
import re
import subprocess
import sys
import uuid

import psycopg
import pytest
import yaml
from conftest import HOUR, START
from prometheus_client import REGISTRY, generate_latest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from test_live_ingestor import NOW, FakeSink, revision_create, tags_change
from test_live_pipeline import edit_event

from trollradar.live import checker, ingestor, scorer
from trollradar.live.checker import AnswerChecker
from trollradar.live.config import ROOT
from trollradar.live.ingestor import EventMerger, pump
from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.live.store import InMemoryPredictionStore, InMemoryStateStore, PostgresStore
from trollradar.live.telemetry import start_metrics_server, update_rolling_metrics
from trollradar.training.rival import MODEL

MONITORING = ROOT / "monitoring"
POSTGRES_DSN = os.environ.get(
    "TROLLRADAR_POSTGRES_DSN", "postgresql://trollradar:trollradar@localhost:5432/trollradar"
)
integration = pytest.mark.skipif(
    os.environ.get("TROLLRADAR_INTEGRATION") != "1",
    reason="needs TROLLRADAR_INTEGRATION=1 and `docker compose up postgres`",
)
ROLLING_GAUGES = (
    "trollradar_rolling_settled_total",
    "trollradar_rolling_junk_rate",
    "trollradar_rolling_mean_predicted_risk",
    "trollradar_rolling_flagged_precision",
    "trollradar_rolling_live_pr_auc",
    "trollradar_rolling_rival_pr_auc",
)
REDPANDA_METRICS = {
    "redpanda_kafka_under_replicated_replicas",
    "redpanda_cluster_unavailable_partitions",
    "redpanda_storage_disk_free_bytes",
}


@pytest.fixture(params=["memory", pytest.param("postgres", marks=integration)])
def store(request):
    if request.param == "memory":
        yield InMemoryPredictionStore()
        return
    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES_DSN, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            conninfo = make_conninfo(POSTGRES_DSN, options=f"-c search_path={schema}")
            with PostgresStore(conninfo) as postgres:
                postgres.ensure_schema()
                yield postgres
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def predict(store, rev_id, risk, *, junk=None, rival=None, hours=0.0):
    store.insert_prediction(
        PredictionRecord(
            rev_id=rev_id,
            page_id=1,
            page_title="Page",
            user_key=100,
            edit_at=START + int(hours * HOUR),
            predicted_at=START + hours * HOUR + 1,
            latency_ms=1000,
            risk=risk,
            flagged=risk >= 0.381,
            reason="",
            top_factors=(),
            daily_views=None,
            expected_views_at_risk=None,
            model_version="test",
            features={},
        )
    )
    if junk is not None:
        store.insert_outcome(OutcomeRecord(rev_id, START + 49 * HOUR, junk=junk))
    if rival is not None:
        store.insert_rival_prediction(RivalRecord(rev_id, START, MODEL, rival, 200))


def gauge(name):
    return REGISTRY.get_sample_value(name)


def exposed_names():
    lines = generate_latest().decode().splitlines()
    return {re.split(r"[{ ]", line)[0] for line in lines if line and not line.startswith("#")}


@pytest.mark.parametrize("port", [None, 0, -1])
def test_metrics_server_is_not_started_without_a_port(port):
    assert start_metrics_server(port) is False


def test_rolling_metrics_on_an_empty_store_are_none_and_zero():
    summary = update_rolling_metrics(InMemoryPredictionStore())

    assert summary == {
        "settled": 0,
        "junk_rate": None,
        "mean_risk": None,
        "precision": None,
        "live_pr_auc": None,
        "rival_paired": 0,
        "rival_pr_auc": None,
    }
    assert [gauge(name) for name in ROLLING_GAUGES] == [0.0] * len(ROLLING_GAUGES)


def test_rolling_metrics_with_one_class_leave_pr_auc_at_zero_not_nan(store):
    predict(store, 1, 0.9, junk=False, rival=0.8)
    predict(store, 2, 0.2, junk=False, rival=0.1, hours=1)

    summary = update_rolling_metrics(store)

    assert summary["junk_rate"] == 0.0
    assert summary["precision"] == 0.0
    assert summary["live_pr_auc"] is None
    assert summary["rival_pr_auc"] is None
    assert not any(math.isnan(gauge(name)) for name in ROLLING_GAUGES)
    assert gauge("trollradar_rolling_live_pr_auc") == 0.0


def test_rolling_metrics_score_settled_predictions_against_the_rival(store):
    predict(store, 1, 0.9, junk=True, rival=0.8, hours=1)
    predict(store, 2, 0.7, junk=False, rival=0.9, hours=2)
    predict(store, 3, 0.4, junk=True, rival=0.1, hours=3)
    predict(store, 4, 0.1, junk=False, hours=4)
    predict(store, 5, 0.95, rival=0.5, hours=5)

    summary = update_rolling_metrics(store)

    assert summary["settled"] == 4
    assert summary["junk_rate"] == pytest.approx(0.5)
    assert summary["mean_risk"] == pytest.approx(0.525)
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["live_pr_auc"] == pytest.approx(5 / 6)
    assert summary["rival_paired"] == 3
    assert summary["rival_pr_auc"] == pytest.approx(7 / 12)
    assert gauge("trollradar_rolling_live_pr_auc") == pytest.approx(5 / 6)


def test_rolling_metrics_skip_edits_whose_48_hours_are_not_over(store):
    predict(store, 1, 0.2, junk=False, hours=0)
    predict(store, 2, 0.9, junk=True, hours=10)

    summary = update_rolling_metrics(store, edited_before=START + 5 * HOUR)

    assert summary["settled"] == 1
    assert summary["junk_rate"] == 0.0


def test_exposition_lists_every_trollradar_metric():
    expected = {
        "trollradar_edits_published_total",
        "trollradar_reverts_published_total",
        "trollradar_sse_reconnects_total",
        "trollradar_last_edit_timestamp_seconds",
        "trollradar_merger_pending_edits",
        "trollradar_edits_seen_total",
        "trollradar_predictions_written_total",
        "trollradar_predictions_flagged_total",
        "trollradar_undos_applied_total",
        "trollradar_scoring_duration_seconds_bucket",
        "trollradar_edit_to_score_lag_seconds_bucket",
        "trollradar_predicted_risk_bucket",
        "trollradar_last_prediction_timestamp_seconds",
        "trollradar_reverts_seen_total",
        "trollradar_junk_recorded_total",
        "trollradar_cluebot_junk_total",
        "trollradar_rival_scored_total",
        "trollradar_rival_errors_total",
        "trollradar_expired_settled_total",
        *ROLLING_GAUGES,
    }

    assert expected <= exposed_names()


def test_pump_counts_published_events_and_the_newest_edit_time():
    edits_before = gauge("trollradar_edits_published_total")
    reverts_before = gauge("trollradar_reverts_published_total")
    frames = [
        (None, revision_create(1001)),
        (None, tags_change(["mw-reverted"], rev_id=900)),
        (None, revision_create(1002, at="2026-12-28T18:24:00Z")),
    ]

    pump(frames, EventMerger(), FakeSink(), clock=lambda: NOW)

    assert gauge("trollradar_edits_published_total") - edits_before == 2
    assert gauge("trollradar_reverts_published_total") - reverts_before == 1
    assert gauge("trollradar_last_edit_timestamp_seconds") == NOW + 15
    assert gauge("trollradar_merger_pending_edits") == 0


def failing_rival(rev_id):
    raise RuntimeError("down")


def silent_rival(rev_id):
    return RivalRecord(rev_id, START, MODEL, None, 503)


@pytest.mark.parametrize("rival", [failing_rival, silent_rival])
def test_rival_failures_and_missing_scores_count_as_errors(rival):
    before = gauge("trollradar_rival_errors_total")
    answer_checker = AnswerChecker(
        InMemoryPredictionStore(), InMemoryStateStore(), rival_scorer=rival
    )

    answer_checker.handle_edit(edit_event(1))

    assert gauge("trollradar_rival_errors_total") - before == 1


def test_prometheus_scrapes_each_service_on_its_default_port():
    config = yaml.safe_load((MONITORING / "prometheus.yml").read_text())

    jobs = {
        job["job_name"]: (job.get("metrics_path", "/metrics"), job["static_configs"][0]["targets"])
        for job in config["scrape_configs"]
    }

    assert config["global"]["scrape_interval"] == "15s"
    assert jobs == {
        "redpanda": ("/public_metrics", ["redpanda:9644"]),
        "ingestor": ("/metrics", [f"host.docker.internal:{ingestor.METRICS_PORT}"]),
        "scorer": ("/metrics", [f"host.docker.internal:{scorer.METRICS_PORT}"]),
        "checker": ("/metrics", [f"host.docker.internal:{checker.METRICS_PORT}"]),
        "web": ("/metrics", ["host.docker.internal:8000"]),
    }


def test_grafana_provisioning_points_at_prometheus_and_the_mounted_dashboards():
    provisioning = MONITORING / "grafana" / "provisioning"
    datasources = yaml.safe_load((provisioning / "datasources" / "prometheus.yml").read_text())
    providers = yaml.safe_load((provisioning / "dashboards" / "dashboards.yml").read_text())
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())

    [datasource] = datasources["datasources"]
    [provider] = providers["providers"]
    assert (datasource["uid"], datasource["url"], datasource["isDefault"]) == (
        "prometheus",
        "http://prometheus:9090",
        True,
    )
    assert (
        f"./monitoring/grafana/dashboards:{provider['options']['path']}:ro"
        in compose["services"]["grafana"]["volumes"]
    )


def test_every_dashboard_query_uses_prometheus_and_known_metrics():
    dashboard = json.loads((MONITORING / "grafana" / "dashboards" / "troll-radar.json").read_text())
    known = exposed_names() | REDPANDA_METRICS

    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == "prometheus", panel["title"]
        assert panel["targets"], panel["title"]
        for query in panel["targets"]:
            names = set(re.findall(r"\b(?:trollradar|redpanda)_\w+", query["expr"]))
            assert names, query["expr"]
            assert names <= known, query["expr"]


def test_importing_telemetry_does_not_load_spark():
    code = "import sys, trollradar.live.telemetry; print('pyspark' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.stdout.strip() == "False", result.stderr
