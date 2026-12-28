import pytest

from trollradar.memory import DAY, HOUR, PAGE_FEATURES, FadingCounts, PageMemory, UserMemory


def page_features(page, now, user=1):
    return dict(zip(PAGE_FEATURES, page.features(now, user), strict=True))


def test_count_halves_after_one_half_life():
    counts = FadingCounts((DAY, 7 * DAY))
    counts.add(0, (4.0, 4.0))

    after_a_day = counts.read(DAY)

    assert after_a_day == pytest.approx([2.0, 4.0 * 0.5 ** (1 / 7)])


def test_reading_does_not_change_the_count():
    counts = FadingCounts((DAY,))
    counts.add(0, (4.0,))

    counts.read(10 * DAY)

    assert counts.read(0) == [4.0]


def test_page_never_seen_before_has_no_history():
    seen = page_features(PageMemory(), now=1000 * DAY)

    assert seen["page_edits_7d"] == 0
    assert seen["page_undone_share"] == pytest.approx(1 / 5)
    assert seen["page_hours_to_undo"] == -1
    assert seen["page_last_by_same_user"] == 0


def test_page_remembers_who_edited_last_and_how_fast_junk_was_undone():
    page = PageMemory()
    page.saw_edit(0, user=1, is_new=True)
    page.saw_undone(2 * HOUR, seconds_up=2 * HOUR)

    seen = page_features(page, now=3 * HOUR, user=1)

    assert seen["page_hours_since_edit"] == 3
    assert seen["page_hours_since_undone"] == 1
    assert seen["page_hours_to_undo"] == pytest.approx(2)
    assert seen["page_last_by_same_user"] == 1
    assert seen["page_last_by_new_user"] == 1


def test_experienced_edits_do_not_count_as_new_user_edits():
    page = PageMemory()
    page.saw_edit(0, user=1, is_new=False)

    seen = page_features(page, now=0)

    assert seen["page_edits_1d"] == 1
    assert seen["page_new_edits_1d"] == 0


def test_user_memory_counts_earlier_edits_that_were_undone():
    user = UserMemory()
    user.saw_edit(0)
    user.saw_undone(0)

    edits_1d, _, undone_1d, _, share, hours_since = user.features(DAY)

    assert (edits_1d, undone_1d, hours_since) == (0.5, 0.5, 24)
    assert share > 1 / 5
