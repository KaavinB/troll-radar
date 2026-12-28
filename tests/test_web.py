import json
import os
import re
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from trollradar.facts import FACTS_DIR
from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.live.store import InMemoryPredictionStore, PostgresStore
from trollradar.training.rival import MODEL as RIVAL_MODEL
from trollradar.web.app import STATIC_DIR, create_app
from trollradar.web.queries import backtest_scoreboard

START = 1_790_000_000
POSTGRES_DSN = os.environ.get(
    "TROLLRADAR_POSTGRES_DSN", "postgresql://trollradar:trollradar@localhost:5432/trollradar"
)
integration = pytest.mark.skipif(
    os.environ.get("TROLLRADAR_INTEGRATION") != "1",
    reason="needs TROLLRADAR_INTEGRATION=1 and `docker compose up postgres`",
)
BANNED_WORDS = ("troll", "vandal", "fake", "liar", "malicious")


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
def client(store):
    return TestClient(create_app(store))


@pytest.fixture
def page_client():
    return TestClient(create_app(InMemoryPredictionStore()))


def prediction(rev_id, risk=0.6, edit_at=START, daily_views=1000.0, **changes):
    fields = {
        "rev_id": rev_id,
        "page_id": rev_id * 10,
        "page_title": f"Page_{rev_id}",
        "user_key": 100,
        "edit_at": edit_at,
        "predicted_at": edit_at + 1.5,
        "latency_ms": 100,
        "risk": risk,
        "flagged": risk >= 0.381,
        "reason": "Likely to be undone: earlier edits from this account were undone.",
        "top_factors": (("user_undone_30d", 0.84), ("size", -0.21), ("diff", 0.12)),
        "daily_views": daily_views,
        "expected_views_at_risk": None if daily_views is None else risk * daily_views,
        "model_version": "m1",
        "features": {"user_undone_30d": 1.0, "size": 900.0, "diff": 40.0},
    }
    return PredictionRecord(**(fields | changes))


def undone(rev_id, seconds_up=300, **changes):
    fields = {
        "rev_id": rev_id,
        "settled_at": START + 600.0,
        "junk": True,
        "reverted_at": START + seconds_up,
        "seconds_up": seconds_up,
        "undone_by_user_key": 555,
        "undo_rev_id": rev_id + 1000,
        "undo_stood": True,
    }
    return OutcomeRecord(**(fields | changes))


def stood(rev_id):
    return OutcomeRecord(rev_id, START + 48 * 3600.0, junk=False, label_source="settled_48h")


def rival(rev_id, risk):
    return RivalRecord(rev_id, START + 5.0, RIVAL_MODEL, risk, 200)


def strict_json(text):
    def refuse(constant):
        raise ValueError(f"{constant} is not valid JSON")

    return json.loads(text, parse_constant=refuse)


@pytest.fixture
def queue_store(store):
    store.insert_prediction(prediction(1, risk=0.9, daily_views=100.0, page_title="Ann_Wagner"))
    store.insert_prediction(prediction(2, risk=0.5, edit_at=START + 20, page_title="Bob_Smith"))
    store.insert_prediction(prediction(3, risk=0.95, edit_at=START + 30, daily_views=None))
    store.insert_prediction(prediction(4, risk=0.1, edit_at=START + 40, daily_views=10_000.0))
    return store


def queue_ids(client, **params):
    response = client.get("/api/queue", params=params)
    assert response.status_code == 200
    return [item["rev_id"] for item in response.json()["items"]]


@pytest.mark.parametrize(
    "path", ["/", "/favicon.svg", "/og-image.svg", "/static/styles.css", "/static/app.js"]
)
def test_static_assets_are_served(page_client, path):
    assert page_client.get(path).status_code == 200


@pytest.mark.parametrize("path", ["/favicon.svg", "/og-image.svg"])
def test_svg_assets_have_a_viewbox_and_svg_type(page_client, path):
    response = page_client.get(path)

    assert response.headers["content-type"].startswith("image/svg+xml")
    assert re.search(r'<svg[^>]*\sviewBox="0 0 \d+ \d+"', response.text)


def test_page_has_specific_metadata(page_client):
    html = page_client.get("/").text

    assert "<title>Troll Radar — Live Wikipedia Undo-Risk Queue</title>" in html
    assert 'property="og:image" content="/og-image.svg"' in html
    assert 'name="twitter:card" content="summary_large_image"' in html
    assert 'rel="icon" href="/favicon.svg"' in html


@pytest.mark.parametrize("name", ["index.html", "app.js"])
def test_public_copy_never_labels_editors(name):
    text = (STATIC_DIR / name).read_text().replace("Troll Radar", "").lower()

    assert [word for word in BANNED_WORDS if word in text] == []


def test_page_has_attribution_and_no_frozen_copyright_year(page_client):
    html = page_client.get("/").text

    for source in ("EventStreams", "Pageviews API", "Lift Wing", "CC BY-SA 4.0"):
        assert source in html
    assert re.search(r"©|&copy;|copyright", html, re.IGNORECASE) is None


def test_public_api_never_exposes_who_edited_or_undid(client, store):
    store.insert_prediction(prediction(7, user_key=999111222))
    store.insert_outcome(undone(7, undone_by_user_key=888777666))
    store.insert_rival_prediction(rival(7, 0.4))

    bodies = [
        client.get(path).text
        for path in (
            "/api/queue?flagged=false",
            "/api/queue?q=7",
            "/api/edits/7",
            "/api/scoreboard",
            "/api/health",
        )
    ]

    for body in bodies:
        lowered = body.lower()
        for secret in ("user_key", "999111222", "888777666", "username", "comment"):
            assert secret not in lowered


def test_queue_item_holds_only_public_fields(client, store):
    store.insert_prediction(prediction(7, page_title="Ann_Wagner"))
    store.insert_rival_prediction(rival(7, 0.4))

    item = client.get("/api/queue").json()["items"][0]

    assert set(item) == {
        "rev_id",
        "page_id",
        "page_title",
        "display_title",
        "diff_url",
        "article_url",
        "edit_at",
        "predicted_at",
        "latency_ms",
        "risk",
        "flagged",
        "reason",
        "top_factors",
        "daily_views",
        "expected_views_at_risk",
        "rival_risk",
        "status",
        "seconds_up",
        "model_version",
    }
    assert item["display_title"] == "Ann Wagner"
    assert item["diff_url"] == "https://en.wikipedia.org/w/index.php?diff=7"
    assert item["article_url"] == "https://en.wikipedia.org/wiki/Ann_Wagner"
    assert item["rival_risk"] == 0.4
    assert item["top_factors"][0] == {
        "feature": "user_undone_30d",
        "label": "Editor's edits undone, 30 days",
        "share": 0.84,
    }


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"sort": "views_at_risk"}, [2, 1, 3]),
        ({"sort": "views_at_risk", "flagged": "false"}, [4, 2, 1, 3]),
        ({"sort": "risk"}, [3, 1, 2]),
        ({"sort": "risk", "flagged": "false"}, [3, 1, 2, 4]),
        ({"sort": "recent"}, [3, 2, 1]),
        ({"sort": "recent", "flagged": "false"}, [4, 3, 2, 1]),
    ],
)
def test_queue_sorts_and_filters_flagged(client, queue_store, params, expected):
    assert queue_ids(client, **params) == expected


def test_queue_breaks_risk_ties_by_newest_edit(client, store):
    store.insert_prediction(prediction(1, risk=0.7, edit_at=START))
    store.insert_prediction(prediction(2, risk=0.7, edit_at=START + 60))

    assert queue_ids(client, sort="risk") == [2, 1]


@pytest.mark.parametrize(
    ("query", "flagged", "expected"),
    [
        ("ann wagner", "true", [1]),
        ("  ANN_WAG ", "true", [1]),
        ("bob smith", "true", [2]),
        ("2", "true", [2]),
        ("4", "true", []),
        ("4", "false", [4]),
        ("page_3", "true", [3]),
        ("no such article", "false", []),
    ],
)
def test_queue_search_by_title_or_revision(client, queue_store, query, flagged, expected):
    assert queue_ids(client, q=query, flagged=flagged) == expected


def test_queue_limit_is_applied_and_validated(client, queue_store):
    assert queue_ids(client, flagged="false", sort="recent", limit=2) == [4, 3]
    assert client.get("/api/queue", params={"limit": 0}).status_code == 422
    assert client.get("/api/queue", params={"limit": 201}).status_code == 422
    assert client.get("/api/queue", params={"sort": "nope"}).status_code == 422


@pytest.mark.parametrize(
    ("outcome", "status", "seconds_up"),
    [
        (None, "pending", None),
        (stood(1), "stood_48h", None),
        (undone(1, seconds_up=240), "undone", 240),
        (undone(1, seconds_up=90, undone_by_cluebot=True), "undone_cluebot", 90),
        (undone(1, seconds_up=600, undo_stood=False), "undo_reversed", 600),
        (
            undone(1, seconds_up=60, undone_by_cluebot=True, undo_stood=False),
            "undo_reversed",
            60,
        ),
    ],
    ids=["pending", "stood", "undone", "cluebot", "reversed", "cluebot-reversed"],
)
def test_status_follows_the_outcome(client, store, outcome, status, seconds_up):
    store.insert_prediction(prediction(1))
    if outcome is not None:
        store.insert_outcome(outcome)

    item = client.get("/api/queue").json()["items"][0]

    assert (item["status"], item["seconds_up"]) == (status, seconds_up)


def test_edit_detail_includes_the_outcome_without_the_undoer(client, store):
    store.insert_prediction(prediction(1))
    store.insert_outcome(undone(1, seconds_up=240, undone_by_cluebot=True))

    detail = client.get("/api/edits/1").json()

    assert detail["status"] == "undone_cluebot"
    assert detail["outcome"] == {
        "settled_at": START + 600.0,
        "junk": True,
        "reverted_at": START + 240,
        "seconds_up": 240,
        "undone_by_cluebot": True,
        "undo_stood": True,
        "label_source": "live_stream",
    }


def test_pending_edit_detail_has_no_outcome(client, store):
    store.insert_prediction(prediction(1))

    assert client.get("/api/edits/1").json()["outcome"] is None


def test_unknown_revision_is_not_found(client, store):
    store.insert_prediction(prediction(1))

    assert client.get("/api/edits/2").status_code == 404
    assert client.get("/api/edits/abc").status_code == 404


def test_scoreboard_on_an_empty_store_has_no_accuracy_yet(client):
    response = client.get("/api/scoreboard")

    live = strict_json(response.text)["live"]
    assert response.status_code == 200
    assert (live["predictions"], live["settled"], live["awaiting_48h"]) == (0, 0, 0)
    assert live["last_prediction_at"] is None
    for name in (
        "pr_auc",
        "precision_at_cutoff",
        "recall_at_cutoff",
        "false_alarms_at_cutoff",
        "median_minutes_saved",
        "rival_pr_auc",
        "ours_paired_pr_auc",
        "precision_at_50_recall_ours",
        "false_alarms_at_50_recall_rival",
        "median_latency_ms",
    ):
        assert live[name] is None, name


def test_scoreboard_with_only_stood_edits_has_counts_but_no_accuracy(client, store):
    for rev_id in (1, 2):
        store.insert_prediction(prediction(rev_id))
        store.insert_outcome(stood(rev_id))
        store.insert_rival_prediction(rival(rev_id, 0.3))

    live = strict_json(client.get("/api/scoreboard").text)["live"]

    assert (live["settled"], live["junk"], live["paired_with_rival"]) == (2, 0, 2)
    assert (live["pr_auc"], live["rival_pr_auc"], live["false_alarms_at_cutoff"]) == (
        None,
        None,
        None,
    )


def test_scoreboard_excludes_recent_early_undos_before_their_48h_window_ends(client, store):
    import time

    recent_at = int(time.time()) - 600
    store.insert_prediction(prediction(1, risk=0.9, edit_at=START))
    store.insert_outcome(stood(1))
    store.insert_prediction(prediction(2, risk=0.9, edit_at=recent_at))
    store.insert_outcome(undone(2, seconds_up=120))

    live = strict_json(client.get("/api/scoreboard").text)["live"]

    assert (live["predictions"], live["settled"], live["awaiting_48h"], live["junk"]) == (
        2,
        1,
        1,
        0,
    )
    assert live["pr_auc"] is None


def test_scoreboard_scores_settled_edits_against_wikipedias_ai(client, store):
    # (rev_id, our risk, outcome, Wikipedia's AI risk)
    edits = [
        (1, 0.9, undone(1, seconds_up=120), 0.6),
        (2, 0.8, stood(2), 0.7),
        (3, 0.6, undone(3, seconds_up=600, undone_by_cluebot=True), 0.2),
        (4, 0.2, stood(4), 0.1),
        (5, 0.1, undone(5, seconds_up=300), None),
        (6, 0.5, None, None),
    ]
    for rev_id, risk, outcome, rival_risk in edits:
        store.insert_prediction(prediction(rev_id, risk=risk, edit_at=START + rev_id))
        if outcome is not None:
            store.insert_outcome(outcome)
        if rival_risk is not None:
            store.insert_rival_prediction(rival(rev_id, rival_risk))

    live = strict_json(client.get("/api/scoreboard").text)["live"]

    assert {
        name: live[name]
        for name in (
            "predictions",
            "flagged",
            "awaiting_48h",
            "settled",
            "junk",
            "cluebot_junk",
            "rival_scored",
            "paired_with_rival",
            "false_alarms_at_cutoff",
            "false_alarms_at_50_recall_ours",
            "false_alarms_at_50_recall_rival",
        )
    } == {
        "predictions": 6,
        "flagged": 4,
        "awaiting_48h": 1,
        "settled": 5,
        "junk": 3,
        "cluebot_junk": 1,
        "rival_scored": 4,
        "paired_with_rival": 4,
        "false_alarms_at_cutoff": 1,
        "false_alarms_at_50_recall_ours": 0,
        "false_alarms_at_50_recall_rival": 1,
    }
    assert live["pr_auc"] == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert live["precision_at_cutoff"] == pytest.approx(2 / 3)
    assert live["recall_at_cutoff"] == pytest.approx(2 / 3)
    assert live["median_minutes_saved"] == pytest.approx(6.0)
    assert live["ours_paired_pr_auc"] == pytest.approx((1 + 2 / 3) / 2)
    assert live["rival_pr_auc"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert live["precision_at_50_recall_ours"] == pytest.approx(1.0)
    assert live["precision_at_50_recall_rival"] == pytest.approx(0.5)
    assert live["median_latency_ms"] == 100
    assert live["last_prediction_at"] == START + 6 + 1.5


def test_scoreboard_backtest_comes_from_the_facts_files(page_client):
    backtest = page_client.get("/api/scoreboard").json()["backtest"]

    assert backtest["pr_auc"] == {"ours": 0.619, "rival": 0.519}
    assert backtest["false_alarms_at_50_recall"] == {"ours": 752, "rival": 1378}
    assert backtest["precision_at_50_recall"] == {
        "ours": pytest.approx(0.615),
        "rival": pytest.approx(0.465),
    }
    assert backtest["lead_interval"] == [0.078, 0.121]
    assert backtest["edits_compared"] == 11934
    assert len(backtest["weeks"]) == 4
    assert backtest["label_agreement"] == 0.994
    assert backtest["label_edits_checked"] == 1986


def test_backtest_without_facts_files_is_empty(tmp_path):
    assert backtest_scoreboard(tmp_path) == {}
    assert backtest_scoreboard(FACTS_DIR) != {}


def test_health_reports_freshness(client, store):
    store.insert_prediction(prediction(1, edit_at=START))

    body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert body["predictions"] == 1
    assert body["last_prediction_at"] == START + 1.5
    assert body["freshness_seconds"] > 0


class BrokenStore(InMemoryPredictionStore):
    def live_summary(self) -> dict:
        raise psycopg.OperationalError("connection refused")


def test_health_is_unavailable_when_the_database_fails():
    client = TestClient(create_app(BrokenStore()))

    response = client.get("/api/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_metrics_report_requests_and_database_counts(client, store):
    store.insert_prediction(prediction(1))
    client.get("/api/queue")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert (
        'trollradar_web_requests_total{method="GET",route="/api/queue",status="200"} 1.0'
        in response.text
    )
    assert "trollradar_web_predictions 1.0" in response.text
    assert "trollradar_web_db_up 1.0" in response.text


def test_metrics_report_a_failed_database_read():
    client = TestClient(create_app(BrokenStore()))

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "trollradar_web_db_up 0.0" in response.text
