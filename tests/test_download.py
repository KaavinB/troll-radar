import pytest

from trollradar.training import download


def raw_line(changes=None):
    fields = [""] * download.COLUMNS
    values = {
        download.ENTITY: "revision",
        download.EVENT: "create",
        download.AT: "2026-10-05 01:02:03.0",
        download.COMMENT: "/* History */ fixed typo",
        download.USER_ID: "42",
        download.USER_TEXT: "Example person",
        download.ANONYMOUS: "false",
        download.TEMPORARY: "false",
        download.PAGE_ID: "7",
        download.NAMESPACE: "0",
        download.REV_ID: "1000",
        download.TAGS: "mobile edit,mobile web edit",
    }
    for position, value in (values | (changes or {})).items():
        fields[position] = value
    return "\t".join(fields) + "\n"


def as_row(line):
    return dict(zip(download.SCHEMA.names, download.parse(line), strict=True))


def test_keeps_an_article_edit_without_names_or_text():
    row = as_row(raw_line())

    assert (row["rev_id"], row["page_id"], row["mobile"]) == (1000, 7, True)
    assert (row["summary_length"], row["in_section"]) == (len("fixed typo"), True)
    assert not any(isinstance(value, str) for value in row.values())


def test_time_is_read_as_utc():
    assert download.to_epoch("2026-10-05 01:02:03.0") == 1_791_162_123


@pytest.mark.parametrize(
    "line",
    [
        raw_line({download.ENTITY: "user"}),
        raw_line({download.NAMESPACE: "3"}),
        raw_line({download.PAGE_ID: ""}),
        raw_line({download.IMPORTED: "true"}),
        "a broken line",
    ],
)
def test_skips_anything_that_is_not_an_article_edit(line):
    assert download.parse(line) is None


def test_user_key_is_stable_and_tells_users_apart():
    assert download.user_key("42", "A") == download.user_key("42", "renamed")
    assert download.user_key("", "192.0.2.1") != download.user_key("", "192.0.2.2")


def test_an_author_hidden_later_is_unknown_instead_of_a_shared_user():
    row = as_row(
        raw_line({download.USER_ID: "", download.USER_TEXT: "", download.HIDDEN_PARTS: "user"})
    )

    assert row["user_key"] is None
    assert row["hidden"]


def test_month_list_crosses_the_new_year():
    assert download.months("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
