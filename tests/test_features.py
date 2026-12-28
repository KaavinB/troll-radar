import pytest

from trollradar.features import EDIT_FEATURES, edit_features, is_new_user


@pytest.mark.parametrize(
    ("is_bot", "logged_out", "edit_count", "expected"),
    [
        (False, True, None, True),
        (False, False, 1, True),
        (False, False, 101, True),
        (False, False, 102, False),
        (True, True, None, False),
    ],
)
def test_who_counts_as_a_new_user(is_bot, logged_out, edit_count, expected):
    assert is_new_user(is_bot, logged_out, edit_count) is expected


def test_edit_count_and_page_count_leave_out_the_edit_itself(edit):
    first_ever = edit(1, 0, logged_out=False, edit_count=1, registered_at=0, page_edits=2)

    seen = dict(zip(EDIT_FEATURES, edit_features(first_ever), strict=True))

    assert seen["earlier_edits"] == 0
    assert seen["page_earlier_edits"] == 1


def test_clock_features_are_in_utc(edit):
    monday_afternoon = 1_798_466_400  # 2026-12-28 14:00 UTC

    seen = dict(zip(EDIT_FEATURES, edit_features(edit(1, 0, at=monday_afternoon)), strict=True))

    assert (seen["hour"], seen["weekday"]) == (14, 1)


def test_missing_values_do_not_break_scoring(edit):
    bare = edit(1, 0, size=None, diff=None, page_created_at=None, page_edits=None)

    seen = dict(zip(EDIT_FEATURES, edit_features(bare), strict=True))

    assert (seen["size"], seen["page_age_days"], seen["account_days"]) == (0, -1, -1)
