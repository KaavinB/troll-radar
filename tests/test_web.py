import json
import os
import re
import uuid
from itertools import pairwise

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from trollradar.facts import FACTS_DIR
from trollradar.live.config import LiveConfig
from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.live.store import InMemoryPredictionStore, PostgresStore
from trollradar.training.rival import MODEL as RIVAL_MODEL
from trollradar.web.app import STATIC_DIR, create_app
from trollradar.web.queries import (
    backtest_scoreboard,
    calibrate_rival_risk,
    edit_detail,
    live_scoreboard,
    queue_items,
)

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

    assert "<title>Troll Radar: Live Wikipedia Undo-Risk Queue</title>" in html
    assert 'property="og:image" content="/og-image.svg"' in html
    assert 'name="twitter:card" content="summary_large_image"' in html
    assert 'rel="icon" href="/favicon.svg"' in html


def test_page_explains_itself_to_a_first_time_visitor(page_client):
    html = page_client.get("/").text

    assert re.search(r'<details [^>]*id="guide"[^>]* open>', html)
    assert "How this page works" in html
    assert 'href="https://github.com/KaavinB/troll-radar"' in html


@pytest.mark.parametrize("name", ["index.html", "app.js", "styles.css", "og-image.svg"])
def test_web_assets_contain_no_em_dashes(name):
    text = (STATIC_DIR / name).read_text(encoding="utf-8")

    assert "\u2014" not in text


@pytest.mark.parametrize("name", ["index.html", "app.js"])
def test_public_copy_never_labels_editors(name):
    text = (STATIC_DIR / name).read_text()
    for allowed in ("Troll Radar", "github.com/KaavinB/troll-radar", "AbortController"):
        text = text.replace(allowed, "")

    assert [word for word in BANNED_WORDS if word in text.lower()] == []


def test_script_never_writes_markup_from_strings():
    script = (STATIC_DIR / "app.js").read_text()

    unsafe = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(")
    assert [name for name in unsafe if name in script] == []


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
            "/api/queue?view=undone",
            "/api/queue?view=disagreements&sort=disagreement",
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
        "rival_calibrated_risk",
        "rival_flagged",
        "status",
        "seconds_up",
        "model_version",
    }
    assert item["display_title"] == "Ann Wagner"
    assert item["diff_url"] == "https://en.wikipedia.org/w/index.php?diff=7"
    assert item["article_url"] == "https://en.wikipedia.org/wiki/Ann_Wagner"
    assert (item["rival_risk"], item["rival_flagged"]) == (0.4, False)
    assert item["rival_calibrated_risk"] == calibrate_rival_risk(0.4)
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


@pytest.fixture
def compared_store(store):
    # (rev_id, our risk, Wikipedia's AI risk, outcome). Only 2 and 3 were flagged by one model.
    edits = [
        (1, 0.45, 0.95, None),
        (2, 0.02, 0.95, undone(2)),
        (3, 0.72, 0.65, undone(3, undo_stood=False)),
        (4, 0.95, None, stood(4)),
        (5, 0.02, 0.70, None),
        (6, 0.20, None, undone(6, undone_by_cluebot=True)),
    ]
    for rev_id, risk, rival_risk, outcome in edits:
        store.insert_prediction(prediction(rev_id, risk=risk, edit_at=START + rev_id))
        if rival_risk is not None:
            store.insert_rival_prediction(rival(rev_id, rival_risk))
        if outcome is not None:
            store.insert_outcome(outcome)
    return store


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        ("flagged", [4, 3, 1]),
        ("undone", [6, 3, 2]),
        ("disagreements", [3, 2]),
        ("all", [6, 5, 4, 3, 2, 1]),
    ],
)
@pytest.mark.parametrize("flagged", ["true", "false"])
def test_queue_view_picks_the_rows_whatever_flagged_says(
    client, compared_store, view, expected, flagged
):
    assert queue_ids(client, view=view, flagged=flagged, sort="recent") == expected


def test_queue_sorts_by_disagreement_with_unscored_rows_last(client, compared_store):
    assert queue_ids(client, view="all", sort="disagreement") == [2, 3, 5, 1, 6, 4]
    assert queue_ids(client, sort="disagreement") == [3, 1, 4]


def test_queue_view_combines_with_search_and_limit(client, compared_store):
    assert queue_ids(client, view="undone", q="page_2") == [2]
    assert queue_ids(client, view="undone", q="4") == []
    assert queue_ids(client, view="disagreements", q="page_3") == [3]
    assert queue_ids(client, view="disagreements", sort="disagreement", limit=1) == [2]


@pytest.mark.parametrize(
    ("risk", "rival_risk", "rival_flagged", "disagreements"),
    [
        (0.02, 0.70, False, []),
        (0.45, 0.95, True, []),
        (0.72, 0.65, False, [1]),
        (0.02, 0.95, True, [1]),
        (0.02, 0.844, True, [1]),
    ],
    ids=["neither", "both", "only-ours", "only-rival", "rival-exactly-at-cutoff"],
)
def test_models_disagree_only_when_one_of_them_flags_the_edit(
    client, store, risk, rival_risk, rival_flagged, disagreements
):
    store.insert_prediction(prediction(1, risk=risk))
    store.insert_rival_prediction(rival(1, rival_risk))

    queued = client.get("/api/queue", params={"view": "all"}).json()["items"][0]
    detail = client.get("/api/edits/1").json()

    assert (queued["rival_flagged"], detail["rival_flagged"]) == (rival_flagged, rival_flagged)
    assert queue_ids(client, view="disagreements") == disagreements


@pytest.mark.parametrize(
    ("raw", "calibrated"),
    [(0.50, 0.073), (0.70, 0.150), (0.844, 0.283), (0.95, 0.568), (0.99, 0.864)],
)
def test_calibration_matches_the_october_fit(raw, calibrated):
    assert calibrate_rival_risk(raw) == pytest.approx(calibrated, abs=0.001)


@pytest.mark.parametrize("raw", [None, float("nan"), float("inf"), float("-inf")])
def test_calibration_of_a_missing_score_is_none(raw):
    assert calibrate_rival_risk(raw) is None


@pytest.mark.parametrize("raw", [0.0, 1.0])
def test_calibration_of_an_extreme_score_is_a_valid_probability(raw):
    assert 0.0 < calibrate_rival_risk(raw) < 1.0


def test_calibration_keeps_the_ranking_of_wikipedias_ai():
    raw = [0.01, 0.1, 0.3, 0.5, 0.7, 0.844, 0.9, 0.95, 0.99]

    calibrated = [calibrate_rival_risk(score) for score in raw]

    assert all(low < high for low, high in pairwise(calibrated))


def test_api_returns_the_calibrated_score_beside_the_raw_one(client, store):
    store.insert_prediction(prediction(1))
    store.insert_rival_prediction(rival(1, 0.70))

    queued = client.get("/api/queue").json()["items"][0]
    detail = client.get("/api/edits/1").json()

    for item in (queued, detail):
        assert item["rival_risk"] == 0.70
        assert item["rival_calibrated_risk"] == pytest.approx(0.150, abs=0.001)


def test_rival_flagged_is_none_without_a_score_from_wikipedias_ai(client, store):
    store.insert_prediction(prediction(1))
    store.insert_prediction(prediction(2))
    store.insert_rival_prediction(rival(2, None))

    queued = client.get("/api/queue").json()["items"]
    details = [client.get(f"/api/edits/{rev_id}").json() for rev_id in (1, 2)]

    assert [item["rival_flagged"] for item in queued + details] == [None] * 4
    assert [item["rival_calibrated_risk"] for item in queued + details] == [None] * 4


def insert_pairs(store, pairs):
    for rev_id, risk, rival_risk in pairs:
        store.insert_prediction(prediction(rev_id, risk=risk))
        store.insert_rival_prediction(rival(rev_id, rival_risk))


def test_disagreement_sort_puts_a_narrow_split_above_a_wide_gap_that_agrees(client, store):
    insert_pairs(store, [(1, 0.40, 0.80), (2, 0.02, 0.70), (3, 0.72, 0.65)])

    assert queue_ids(client, view="all", sort="disagreement") == [3, 1, 2]


def test_disagreement_sort_measures_each_score_from_its_own_cutoff(client, store):
    # Raw gaps are 0.07, 0.35 and 0.65. Measured from the cutoffs they are 0.78, 0.97 and 0.89.
    insert_pairs(store, [(1, 0.72, 0.65), (2, 0.40, 0.05), (3, 0.30, 0.95)])

    assert queue_ids(client, view="disagreements", sort="disagreement") == [2, 3, 1]


def test_disagreement_sort_breaks_ties_by_newest_edit_then_revision(client, store):
    for rev_id, edit_at in [(1, START + 60), (2, START), (3, START)]:
        store.insert_prediction(prediction(rev_id, risk=0.72, edit_at=edit_at))
        store.insert_rival_prediction(rival(rev_id, 0.65))

    assert queue_ids(client, view="disagreements", sort="disagreement") == [1, 3, 2]


def test_configured_cutoffs_reach_every_endpoint(store):
    config = LiveConfig(flag_cutoff=0.9, rival_flag_cutoff=0.5)
    client = TestClient(create_app(store, config=config))
    # With the default cutoffs all three would be splits, and 2 would rank above 1.
    insert_pairs(store, [(1, 0.98, 0.45), (2, 0.92, 0.20), (3, 0.95, 0.60)])

    live = client.get("/api/scoreboard").json()["live"]

    assert queue_ids(client, view="disagreements", sort="disagreement") == [1, 2]
    assert client.get("/api/queue", params={"q": "3"}).json()["items"][0]["rival_flagged"] is True
    assert client.get("/api/edits/3").json()["rival_flagged"] is True
    assert (live["flag_cutoff"], live["rival_flag_cutoff"]) == (0.9, 0.5)
    assert live["rival_calibrated_cutoff"] == pytest.approx(0.073, abs=0.001)


def test_scoreboard_reports_both_default_cutoffs(client):
    live = client.get("/api/scoreboard").json()["live"]

    assert (live["flag_cutoff"], live["rival_flag_cutoff"]) == (0.381, 0.844)
    assert live["rival_calibrated_cutoff"] == pytest.approx(0.283, abs=0.001)


def test_rival_flag_cutoff_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("TROLLRADAR_RIVAL_FLAG_CUTOFF", "0.7")

    assert LiveConfig.from_env().rival_flag_cutoff == 0.7


@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1, 1.1, float("nan")])
def test_queries_reject_a_cutoff_that_is_not_between_0_and_1(cutoff):
    store = InMemoryPredictionStore()

    with pytest.raises(ValueError):
        queue_items(store, flag_cutoff=cutoff)
    with pytest.raises(ValueError):
        queue_items(store, rival_flag_cutoff=cutoff)
    with pytest.raises(ValueError):
        edit_detail(store, 1, rival_flag_cutoff=cutoff)
    with pytest.raises(ValueError):
        live_scoreboard(store, flag_cutoff=cutoff)
    with pytest.raises(ValueError):
        live_scoreboard(store, rival_flag_cutoff=cutoff)


def test_disagreements_leave_out_failed_calls_to_wikipedias_ai(client, store):
    store.insert_prediction(prediction(1))
    store.insert_rival_prediction(rival(1, None))

    assert queue_ids(client, view="disagreements") == []


@pytest.mark.parametrize(
    ("params", "view", "flagged_only"),
    [
        ({}, "flagged", True),
        ({"flagged": "false"}, "all", False),
        ({"view": "undone"}, "undone", True),
        ({"view": "all", "flagged": "true"}, "all", True),
    ],
)
def test_queue_response_names_the_view_beside_the_existing_keys(client, params, view, flagged_only):
    body = client.get("/api/queue", params={**params, "q": " ann "}).json()

    assert body == {
        "items": [],
        "sort": "views_at_risk",
        "view": view,
        "flagged_only": flagged_only,
        "query": "ann",
    }


def test_queue_rejects_an_unknown_view(client):
    assert client.get("/api/queue", params={"view": "nope"}).status_code == 422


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


def test_undone_total_counts_recent_undos_that_accuracy_leaves_out(store):
    now = START + 72 * 3600
    store.insert_prediction(prediction(1, risk=0.9, edit_at=START))
    store.insert_outcome(undone(1))
    store.insert_prediction(prediction(2, risk=0.8, edit_at=now - 600))
    store.insert_outcome(undone(2))
    store.insert_prediction(prediction(3, risk=0.7, edit_at=now - 300))

    live = live_scoreboard(store, now=now)

    assert (live["undone_total"], live["junk"], live["settled"]) == (2, 1, 1)
    assert live["pr_auc"] is None


def test_activity_on_an_empty_store_is_twelve_empty_buckets(client):
    live = strict_json(client.get("/api/scoreboard").text)["live"]

    starts = [bucket["start"] for bucket in live["activity"]]
    assert live["undone_total"] == 0
    assert starts == [starts[0] + 300 * index for index in range(12)]
    assert [
        (bucket["total"], bucket["flagged"], bucket["undone"]) for bucket in live["activity"]
    ] == [(0, 0, 0)] * 12


def test_activity_counts_the_last_hour_in_five_minute_buckets(store):
    now = START + 3600
    # (rev_id, edit time, risk, undone)
    edits = [
        (1, now - 3601, 0.9, True),
        (2, now - 3600, 0.9, False),
        (3, now - 3301, 0.1, True),
        (4, now - 3300, 0.9, True),
        (5, now - 301, 0.9, False),
        (6, now - 300, 0.1, False),
        (7, now, 0.9, True),
        (8, now + 1, 0.9, True),
    ]
    for rev_id, edit_at, risk, was_undone in edits:
        store.insert_prediction(prediction(rev_id, risk=risk, edit_at=edit_at))
        if was_undone:
            store.insert_outcome(undone(rev_id))

    activity = live_scoreboard(store, now=now + 0.9)["activity"]

    assert [bucket["start"] for bucket in activity] == list(range(now - 3600, now, 300))
    assert [(bucket["total"], bucket["flagged"], bucket["undone"]) for bucket in activity] == [
        (2, 1, 1),
        (1, 1, 1),
        *[(0, 0, 0)] * 8,
        (1, 1, 0),
        (2, 1, 1),
    ]


def test_activity_does_not_count_stood_edits_as_undone(store):
    store.insert_prediction(prediction(1, edit_at=START))
    store.insert_outcome(stood(1))

    last = live_scoreboard(store, now=START)["activity"][-1]

    assert last == {"start": START - 300, "total": 1, "flagged": 1, "undone": 0}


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


def test_backtest_calibration_is_read_from_the_facts_file():
    bands = backtest_scoreboard(FACTS_DIR)["calibration"]

    assert [(band["predicted"], band["actual"], band["edits"]) for band in bands] == [
        (0.04, 0.05, 251228),
        (0.14, 0.15, 119331),
        (0.25, 0.26, 60100),
        (0.35, 0.35, 34949),
        (0.45, 0.45, 23547),
        (0.55, 0.55, 17019),
        (0.65, 0.65, 12964),
        (0.75, 0.76, 10735),
        (0.85, 0.87, 9450),
        (0.94, 0.96, 7367),
    ]


def test_backtest_calibration_is_sorted_and_skips_unreadable_facts(tmp_path):
    facts = [
        {"what": "Predicted 60.5% risk (1,200 edits): were junk", "value": "61%"},
        {"what": "Predicted 5% risk (30 edits): were junk", "value": "4%"},
        {"what": "Predicted 90% risk (10 edits): were junk", "value": "unknown"},
        {"what": "PR-AUC, us", "value": "0.5"},
    ]
    (tmp_path / "m1-backtest.json").write_text(json.dumps({"facts": facts}))

    assert backtest_scoreboard(tmp_path)["calibration"] == [
        {"predicted": 0.05, "actual": 0.04, "edits": 30},
        {"predicted": 0.605, "actual": 0.61, "edits": 1200},
    ]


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
