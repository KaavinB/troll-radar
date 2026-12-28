import numpy as np
import pytest
import xgboost as xgb

from trollradar.features import EDIT_FEATURES, TAG_FEATURES, edit_features, tag_features
from trollradar.live.explain import BANNED_WORDS, PHRASES, describe, score_and_explain
from trollradar.live.schema import parse_revision_create
from trollradar.memory import PAGE_FEATURES, USER_FEATURES, PageMemory, UserMemory
from trollradar.training.model import CHOSEN, MODEL_PATH

NAMES = list(CHOSEN.features)
PREFIXES = ("Likely to be undone: ", "Moderate undo risk: ", "Lower undo risk: ")


def plain_edit(**changes) -> dict[str, float]:
    """A logged-out editor's small edit to a page we have never seen, as model inputs."""
    payload = {
        "database": "enwiki",
        "page_namespace": 0,
        "page_id": 7,
        "page_title": "Example article",
        "rev_id": 1000,
        "rev_parent_id": 999,
        "rev_timestamp": "2026-12-28T18:23:45Z",
        "rev_len": 5000,
        "comment": "typo",
        "performer": {"user_text": "192.0.2.1"},
    }
    event = parse_revision_create(payload, ingested_at=1.0).with_enrichment(diff=12, tags=[])
    row = event.to_feature_dict()
    values = dict(zip(EDIT_FEATURES, edit_features(row), strict=True))
    values |= dict(zip(TAG_FEATURES, tag_features(row), strict=True))
    values |= dict(zip(PAGE_FEATURES, PageMemory().features(event.at, event.user_key), strict=True))
    values |= dict(zip(USER_FEATURES, UserMemory().features(event.at), strict=True))
    return {name: values[name] for name in NAMES} | changes


@pytest.fixture(scope="module")
def model():
    """Junk here depends on the warning tag, logged-out editors, page history and removals."""
    rng = np.random.default_rng(0)
    rows = np.zeros((4000, len(NAMES)), dtype=np.float32)
    column = {name: i for i, name in enumerate(NAMES)}
    rows[:, column["filter_tag"]] = rng.integers(0, 2, 4000)
    rows[:, column["logged_out"]] = rng.integers(0, 2, 4000)
    rows[:, column["page_undone_7d"]] = rng.exponential(1.0, 4000)
    rows[:, column["diff"]] = rng.normal(0, 400, 4000)
    logit = (
        -2.5
        + 3.0 * rows[:, column["filter_tag"]]
        + 1.0 * rows[:, column["logged_out"]]
        + 1.5 * (rows[:, column["page_undone_7d"]] > 1)
        + 1.0 * (rows[:, column["diff"]] < -200)
    )
    labels = rng.random(4000) < 1 / (1 + np.exp(-logit))
    data = xgb.DMatrix(rows, label=labels, feature_names=NAMES)
    params = {"objective": "binary:logistic", "max_depth": 3, "nthread": 1, "seed": 0}
    return xgb.train(params, data, num_boost_round=40)


def test_every_model_feature_has_a_phrase():
    assert set(PHRASES) == set(NAMES)


def test_risky_edit_names_its_strongest_reasons(model):
    risky = plain_edit(filter_tag=1.0, page_undone_7d=4.0, diff=-600.0)

    risk, sentence, top = score_and_explain(model, risky)

    assert 0.381 <= risk <= 1.0
    assert sentence.startswith("Likely to be undone: ")
    assert "it triggered an automated edit warning" in sentence
    assert [name for name, _ in top][0] == "filter_tag"
    assert [abs(share) for _, share in top] == sorted((abs(s) for _, s in top), reverse=True)


def test_quiet_edit_gets_a_lower_risk_sentence(model):
    quiet = plain_edit(logged_out=0.0, account_days=400.0, earlier_edits=50.0)

    risk, sentence, top = score_and_explain(model, quiet)

    assert 0.0 <= risk < 0.381 / 2
    assert sentence.startswith("Lower undo risk: ")
    assert "it triggered no automated edit warnings" in sentence
    assert len(top) == 3


def test_risk_matches_the_model_prediction(model):
    edit = plain_edit(filter_tag=1.0)

    risk, _, _ = score_and_explain(model, edit)

    data = xgb.DMatrix(np.array([[edit[name] for name in NAMES]]), feature_names=NAMES)
    assert risk == pytest.approx(float(model.predict(data)[0]))


def test_correlated_features_are_said_once():
    values = plain_edit(
        page_undone_7d=2.0, page_undone_90d=5.0, page_hours_since_undone=3.0, filter_tag=1.0
    )
    contributions = {
        "page_undone_7d": 0.9,
        "page_hours_since_undone": 0.85,
        "page_undone_90d": 0.8,
        "filter_tag": 0.3,
    }

    sentence = describe(values, contributions, risk=0.7)

    assert sentence == (
        "Likely to be undone: this page has had recent edits undone"
        " and it triggered an automated edit warning."
    )


def test_page_history_that_lowered_risk_is_described_as_clean():
    values = plain_edit(page_undone_share=0.05)

    sentence = describe(values, {"page_undone_share": -0.6, "logged_out": 0.1}, risk=0.05)

    assert sentence == "Lower undo risk: this page rarely has edits undone."


def test_removed_text_from_a_logged_out_editor():
    values = plain_edit(diff=-450.0, logged_out=1.0)

    sentence = describe(values, {"diff": 0.5, "logged_out": 0.4}, risk=0.5)

    assert sentence == (
        "Likely to be undone: it removed a noticeable amount of text"
        " and it came from a temporary or logged-out editor."
    )


def test_middle_risk_gives_the_single_biggest_factor():
    values = plain_edit(user_undone_30d=1.5)

    sentence = describe(values, {"user_undone_30d": 0.4, "diff": -0.1}, risk=0.25)

    assert sentence == "Moderate undo risk: earlier edits from this account were undone."


def test_sentence_still_reads_when_no_factor_points_the_right_way():
    assert describe(plain_edit(), {"diff": -0.2}, risk=0.9) == (
        "Likely to be undone: several small signals add up."
    )


@pytest.mark.parametrize("feature", NAMES)
def test_phrases_never_use_banned_words(feature):
    sentences = [
        describe(plain_edit(**{feature: value}), {feature: share}, risk=risk)
        for value in (-1.0, 0.0, 0.5, 1.0, 30.0, 1e6)
        for share, risk in ((1.0, 0.9), (1.0, 0.25), (-1.0, 0.01))
    ]

    words = " ".join(sentences).lower()
    assert not [word for word in BANNED_WORDS if word in words]
    assert all(s.startswith(PREFIXES) and s.count(".") == 1 for s in sentences)


@pytest.mark.parametrize("seed", range(10))
def test_a_sentence_never_repeats_a_reason(seed):
    rng = np.random.default_rng(seed)
    values = plain_edit(**{name: float(rng.choice([0.0, 1.0, 3.0])) for name in NAMES})
    contributions = {name: float(rng.normal()) for name in NAMES}

    sentence = describe(values, contributions, risk=float(rng.choice([0.9, 0.01])))

    reasons = sentence.split(": ", 1)[1].rstrip(".").split(" and ")
    assert len(reasons) == len(set(reasons)) == 2


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="needs the trained model in data/model.json")
def test_trained_model_scores_and_explains_a_live_edit():
    trained = xgb.Booster()
    trained.load_model(MODEL_PATH)

    risk, sentence, top = score_and_explain(trained, plain_edit(filter_tag=1.0, diff=-800.0))

    assert 0.0 <= risk <= 1.0
    assert sentence.startswith(PREFIXES) and sentence.endswith(".")
    assert not [word for word in BANNED_WORDS if word in sentence.lower()]
    assert len(top) == 3
