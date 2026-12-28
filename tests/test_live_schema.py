from datetime import date
from pathlib import Path

import httpx
import pytest

from trollradar.features import EDIT_FEATURES, edit_features, tag_features
from trollradar.live.config import LiveConfig
from trollradar.live.pageviews import PageviewsClient
from trollradar.live.schema import (
    EditEvent,
    RevertEvent,
    UndoneEvent,
    extract_tag_flags,
    parse_iso_epoch,
    parse_recentchange_diff,
    parse_revision_create,
    parse_tags_change,
)
from trollradar.training import download

SAVED_AT = 1_798_482_225  # 2026-12-28T18:23:45Z
DAY = 86_400


def revision_create(performer=None, **changes):
    payload = {
        "database": "enwiki",
        "page_namespace": 0,
        "page_id": 7,
        "page_title": "Example article",
        "rev_id": 1000,
        "rev_parent_id": 999,
        "rev_timestamp": "2026-12-28T18:23:45Z",
        "rev_len": 5000,
        "rev_minor_edit": False,
        "rev_sha1": "abc123",
        "comment": "/* History */ Secret summary words",
        "performer": {
            "user_id": 42,
            "user_text": "Private Person",
            "user_groups": ["*", "user", "autoconfirmed"],
            "user_is_bot": False,
            "user_edit_count": 5,
            "user_registration_dt": "2026-12-25T18:23:45Z",
        }
        | (performer or {}),
    }
    return payload | changes


def seen(event):
    return dict(zip(EDIT_FEATURES, edit_features(event.to_feature_dict()), strict=True))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-12-28T18:23:45Z", SAVED_AT),
        ("2026-12-28T18:23:47.096Z", SAVED_AT + 2),
        ("2026-12-28T18:23:45+00:00", SAVED_AT),
        ("not a time", None),
        ("", None),
        (None, None),
    ],
)
def test_iso_times_become_utc_seconds(text, expected):
    assert parse_iso_epoch(text) == expected


def test_temporary_account_counts_as_logged_out_with_edits_before_this_one():
    payload = revision_create(
        {"user_id": 77, "user_text": "~2026-12345-6", "user_groups": ["temp"], "user_edit_count": 3}
    )

    event = parse_revision_create(payload, ingested_at=1.0)

    assert (event.logged_out, event.edit_count) == (True, 4)
    assert (seen(event)["earlier_edits"], seen(event)["account_days"]) == (3.0, -1.0)
    assert event.is_scored()


def test_registered_account_age_and_edit_count_match_the_history_convention():
    event = parse_revision_create(revision_create(), ingested_at=1.0)

    assert (event.logged_out, event.edit_count, event.at) == (False, 6, SAVED_AT)
    assert (seen(event)["earlier_edits"], seen(event)["account_days"]) == (5.0, 3.0)
    assert (event.summary_length, event.in_section) == (len("Secret summary words"), True)
    assert event.user_key == download.user_key("42", "Private Person")


def test_ip_editor_has_no_edit_count_and_is_new():
    payload = revision_create(
        {
            "user_id": None,
            "user_text": "192.0.2.1",
            "user_edit_count": None,
            "user_registration_dt": None,
        }
    )

    event = parse_revision_create(payload, ingested_at=1.0)

    assert (event.logged_out, event.edit_count, event.registered_at) == (True, None, None)
    assert event.is_new_user()


@pytest.mark.parametrize(
    "performer",
    [{"user_is_bot": True}, {"user_groups": ["bot", "user"]}],
)
def test_bots_are_not_new_users(performer):
    event = parse_revision_create(revision_create(performer), ingested_at=1.0)

    assert event.is_bot
    assert not event.is_scored()


def test_experienced_editor_is_not_scored():
    event = parse_revision_create(revision_create({"user_edit_count": 101}), ingested_at=1.0)

    assert not event.is_new_user()


@pytest.mark.parametrize("parent", [0, None])
def test_page_creation_is_not_scored(parent):
    event = parse_revision_create(revision_create(rev_parent_id=parent), ingested_at=1.0)

    assert (event.has_parent, event.parent_rev_id) == (False, None)
    assert event.to_feature_dict()["page_edits"] == 1
    assert not event.is_scored()


def test_hidden_author_is_remembered_but_not_scored():
    event = parse_revision_create(revision_create() | {"performer": {}}, ingested_at=1.0)

    assert (event.user_key, event.hidden) == (None, True)
    assert not event.is_scored()


@pytest.mark.parametrize(
    "changes",
    [
        {"database": "dewiki"},
        {"page_namespace": 1},
        {"page_id": None},
        {"rev_id": "1000"},
        {"rev_timestamp": "yesterday"},
    ],
)
def test_skips_anything_that_is_not_an_english_article_edit(changes):
    assert parse_revision_create(revision_create(**changes)) is None


def test_no_username_or_summary_text_leaves_the_parser():
    event = parse_revision_create(revision_create(), ingested_at=1.0)
    revert = parse_tags_change(tags_change(["mw-reverted"], [], user_text="Private Person"))[2]

    sent = event.to_json() + revert.to_json()

    assert "Private Person" not in sent
    assert "Secret summary" not in sent
    assert "comment" not in sent and "user_text" not in sent


def test_feature_dict_feeds_the_training_feature_functions():
    event = parse_revision_create(revision_create(rev_minor_edit=True), ingested_at=1.0)

    features = event.with_enrichment(diff=-300, tags=["mobile edit"]).to_feature_dict()

    assert edit_features(features)[EDIT_FEATURES.index("diff")] == -300.0
    assert tag_features(features) == (0.0, 1.0, 0.0, 0.0)


def test_enrichment_adds_tag_flags_without_clearing_earlier_ones():
    event = parse_revision_create(revision_create(), ingested_at=1.0)

    enriched = event.with_enrichment(tags=["visualeditor"]).with_enrichment(tags=["mw-undo"])

    assert (enriched.visual_editor, enriched.is_restore, enriched.diff) == (True, True, None)


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["mw-rollback"], (True, False, False, False)),
        (["mobile edit", "mobile web edit"], (False, True, False, False)),
        (["visualeditor-wikitext"], (False, False, True, False)),
        (["possible vandalism"], (False, False, False, True)),
        (["Replaced"], (False, False, False, True)),
        (["mw-reverted", "mw-replace"], (False, False, False, False)),
        ([], (False, False, False, False)),
    ],
)
def test_tag_flags_are_read_like_the_history(tags, expected):
    assert extract_tag_flags(tags) == expected


def recent_change(**changes):
    payload = {
        "wiki": "enwiki",
        "namespace": 0,
        "type": "edit",
        "revision": {"old": 999, "new": 1000},
        "length": {"old": 5300, "new": 5000},
    }
    return payload | changes


def test_recent_change_gives_the_size_change():
    assert parse_recentchange_diff(recent_change()) == (1000, -300)


@pytest.mark.parametrize(
    "changes",
    [
        {"wiki": "dewiki"},
        {"namespace": 2},
        {"type": "new"},
        {"type": "log"},
        {"length": {"new": 5000}},
    ],
)
def test_recent_change_skips_anything_but_article_edits(changes):
    assert parse_recentchange_diff(recent_change(**changes)) is None


def tags_change(tags, prior, **changes):
    payload = {
        "database": "enwiki",
        "page_namespace": 0,
        "page_id": 7,
        "page_title": "Example article",
        "rev_id": 1000,
        "rev_timestamp": "2026-12-28T18:23:45Z",
        "tags": tags,
        "prior_state": {"tags": prior},
        "meta": {"dt": "2026-12-28T18:30:45.123Z"},
    }
    return payload | changes


def test_newly_reverted_edit_becomes_a_revert_event():
    rev_id, tags, revert = parse_tags_change(tags_change(["mw-reverted", "mobile edit"], []))

    assert (rev_id, tags) == (1000, ["mw-reverted", "mobile edit"])
    assert (revert.rev_at, revert.detected_at) == (SAVED_AT, SAVED_AT + 420)
    assert revert.tags == ("mw-reverted", "mobile edit")


@pytest.mark.parametrize(
    ("tags", "prior"),
    [
        (["mw-reverted", "mobile edit"], ["mw-reverted"]),
        (["mobile edit"], []),
    ],
)
def test_no_revert_event_unless_the_reverted_tag_is_new(tags, prior):
    _, found, revert = parse_tags_change(tags_change(tags, prior))

    assert found == tags
    assert revert is None


def test_revert_detection_time_falls_back_to_the_edit_time():
    revert = parse_tags_change(tags_change(["mw-reverted"], [], meta={}))[2]

    assert revert.detected_at == SAVED_AT


@pytest.mark.parametrize(
    "changes", [{"database": "dewiki"}, {"page_namespace": 4}, {"rev_id": None}]
)
def test_tags_change_skips_anything_but_english_articles(changes):
    assert parse_tags_change(tags_change(["mw-reverted"], [], **changes)) is None


@pytest.mark.parametrize(
    "event",
    [
        parse_revision_create(revision_create(), ingested_at=1_798_482_226.5),
        RevertEvent(
            1000, 7, "Example", SAVED_AT, SAVED_AT + 60, ("mw-reverted",), 1001, -5, True, 60
        ),
        UndoneEvent(rev_id=1000, page_id=7, user_key=-5, at=SAVED_AT + 60, seconds_up=60),
    ],
)
def test_events_survive_a_json_round_trip(event):
    assert type(event).from_json(event.to_json().encode()) == event


def test_edit_event_rejects_unknown_fields():
    raw = parse_revision_create(revision_create(), ingested_at=1.0).to_json()

    with pytest.raises(TypeError):
        EditEvent.from_json(raw[:-1] + ',"comment":"hi"}')


def test_config_reads_environment_and_keeps_defaults(monkeypatch):
    monkeypatch.setenv("TROLLRADAR_FLAG_CUTOFF", "0.5")
    monkeypatch.setenv("TROLLRADAR_ENABLE_RIVAL", "false")
    monkeypatch.setenv("TROLLRADAR_TAPE_DIR", "/tmp/tape")
    monkeypatch.setenv("TROLLRADAR_REDIS_URL", "")

    config = LiveConfig.from_env()

    assert (config.flag_cutoff, config.enable_rival, config.tape_dir) == (
        0.5,
        False,
        Path("/tmp/tape"),
    )
    assert (config.redis_url, config.enable_pageviews) == ("redis://localhost:6379/0", True)


def test_config_rejects_an_unclear_flag(monkeypatch):
    monkeypatch.setenv("TROLLRADAR_ENABLE_PAGEVIEWS", "maybe")

    with pytest.raises(ValueError):
        LiveConfig.from_env()


def pageviews(handler):
    return PageviewsClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_pageviews_average_the_seven_full_days_before_today():
    requested = []

    def handler(request):
        requested.append(request.url.path)
        return httpx.Response(
            200, json={"items": [{"views": v} for v in (10, 20, 30, 40, 50, 60, 70)]}
        )

    with pageviews(handler) as client:
        average = client.daily_average("Example article", today=date(2026, 12, 28))

    assert average == 40.0
    assert requested[0].endswith("/user/Example_article/daily/20261221/20261227")


def test_page_without_pageview_data_has_zero_views():
    with pageviews(lambda request: httpx.Response(404)) as client:
        assert client.daily_average("Brand new page", today=date(2026, 12, 28)) == 0.0


def raise_timeout(request):
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500),
        lambda request: httpx.Response(429),
        lambda request: httpx.Response(200, text="not json"),
        raise_timeout,
    ],
)
def test_failed_pageview_lookup_returns_none(handler):
    with pageviews(handler) as client:
        assert client.daily_average("Example", today=date(2026, 12, 28)) is None


def test_pageview_titles_are_fully_escaped():
    requested = []

    def handler(request):
        requested.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"items": []})

    with pageviews(handler) as client:
        client.daily_average("AC/DC song: Café", today=date(2026, 12, 28))

    assert "/user/AC%2FDC_song%3A_Caf%C3%A9/daily/" in requested[0]
