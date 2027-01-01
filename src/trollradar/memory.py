"""What we remember about each page and each user.

The same classes run inside the Spark job that rebuilds history and inside the live scorer, so
the model sees numbers computed the same way in both. Events must arrive in time order.

Counts fade instead of using fixed windows: a count with a 7-day half-life is worth half as much
a week later. That needs a few numbers per page instead of a list of past edits.
"""

import math
from typing import Self

HOUR = 3600.0
DAY = 24 * HOUR
MAX_STORED_COUNT = 1e30

# (what is counted, half-life in seconds)
PAGE_COUNTS = (
    ("edits", DAY),
    ("edits", 7 * DAY),
    ("new_edits", DAY),
    ("new_edits", 7 * DAY),
    ("new_edits", 90 * DAY),
    ("undone", 6 * HOUR),
    ("undone", DAY),
    ("undone", 7 * DAY),
    ("undone", 90 * DAY),
    ("hours_to_undo", 90 * DAY),
)
USER_COUNTS = (
    ("edits", DAY),
    ("edits", 30 * DAY),
    ("undone", DAY),
    ("undone", 30 * DAY),
)
LONG_AGO = 1e6  # hours, used when something has never happened

PAGE_FEATURES = (
    "page_edits_1d",
    "page_edits_7d",
    "page_new_edits_1d",
    "page_new_edits_7d",
    "page_new_edits_90d",
    "page_undone_6h",
    "page_undone_1d",
    "page_undone_7d",
    "page_undone_90d",
    "page_undone_share",
    "page_hours_to_undo",
    "page_hours_since_edit",
    "page_hours_since_undone",
    "page_last_by_same_user",
    "page_last_by_new_user",
)
USER_FEATURES = (
    "user_edits_1d",
    "user_edits_30d",
    "user_undone_1d",
    "user_undone_30d",
    "user_undone_share",
    "user_hours_since_edit",
)


class FadingCounts:
    """Several counts that each halve after their own half-life."""

    __slots__ = ("half_lives", "values", "at")

    def __init__(self, half_lives: tuple[float, ...]):
        self.half_lives = half_lives
        self.values = [0.0] * len(half_lives)
        self.at = 0.0

    def read(self, now: float) -> list[float]:
        gap = max(now - self.at, 0.0)
        return [
            value * 0.5 ** (gap / half_life)
            if value and math.isfinite(value) and abs(value) <= MAX_STORED_COUNT
            else 0.0
            for value, half_life in zip(self.values, self.half_lives, strict=True)
        ]

    def add(self, now: float, amounts: tuple[float, ...]) -> None:
        self.values = [
            value + amount for value, amount in zip(self.read(now), amounts, strict=True)
        ]
        self.at = max(now, self.at)

    def to_dict(self) -> dict:
        return {"half_lives": list(self.half_lives), "values": list(self.values), "at": self.at}

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        counts = cls(tuple(float(half_life) for half_life in data["half_lives"]))
        counts.values = [float(value) for value in data["values"]]
        counts.at = float(data["at"])
        return counts


def _amounts(counts: tuple, **what: float) -> tuple[float, ...]:
    return tuple(what.get(name, 0.0) for name, _ in counts)


def _hours_since(now: float, then: float | None) -> float:
    return LONG_AGO if then is None else max(now - then, 0.0) / HOUR


def _restore_counts(data: dict, counts: tuple) -> FadingCounts:
    restored = FadingCounts.from_dict(data)
    if restored.half_lives != tuple(half_life for _, half_life in counts):
        raise ValueError(f"saved half-lives {restored.half_lives} do not match the current ones")
    return restored


class PageMemory:
    __slots__ = ("counts", "last_edit", "last_undone", "last_user", "last_was_new")

    EXPERIENCED = _amounts(PAGE_COUNTS, edits=1.0)
    NEW = _amounts(PAGE_COUNTS, edits=1.0, new_edits=1.0)

    def __init__(self):
        self.counts = FadingCounts(tuple(half_life for _, half_life in PAGE_COUNTS))
        self.last_edit = self.last_undone = self.last_user = None
        self.last_was_new = False

    def features(self, now: float, user: int) -> tuple[float, ...]:
        """In the order of PAGE_FEATURES."""
        c = self.counts.read(now)
        new_90d, undone_90d, hours_to_undo = c[4], c[8], c[9]
        return (
            *c[:9],
            (undone_90d + 1.0) / (new_90d + 5.0),
            hours_to_undo / undone_90d if undone_90d > 0.01 else -1.0,
            _hours_since(now, self.last_edit),
            _hours_since(now, self.last_undone),
            float(self.last_user == user),
            float(self.last_was_new),
        )

    def saw_edit(self, now: float, user: int, is_new: bool) -> None:
        self.counts.add(now, self.NEW if is_new else self.EXPERIENCED)
        self.last_edit, self.last_user, self.last_was_new = now, user, is_new

    def saw_undone(self, now: float, seconds_up: float) -> None:
        self.counts.add(now, _amounts(PAGE_COUNTS, undone=1.0, hours_to_undo=seconds_up / HOUR))
        self.last_undone = now

    def to_dict(self) -> dict:
        return {
            "counts": self.counts.to_dict(),
            "last_edit": self.last_edit,
            "last_undone": self.last_undone,
            "last_user": self.last_user,
            "last_was_new": self.last_was_new,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        page = cls()
        page.counts = _restore_counts(data["counts"], PAGE_COUNTS)
        page.last_edit, page.last_undone = data["last_edit"], data["last_undone"]
        page.last_user, page.last_was_new = data["last_user"], bool(data["last_was_new"])
        return page


class UserMemory:
    __slots__ = ("counts", "last_edit")

    EDIT = _amounts(USER_COUNTS, edits=1.0)
    UNDONE = _amounts(USER_COUNTS, undone=1.0)

    def __init__(self):
        self.counts = FadingCounts(tuple(half_life for _, half_life in USER_COUNTS))
        self.last_edit = None

    def features(self, now: float) -> tuple[float, ...]:
        """In the order of USER_FEATURES."""
        edits_1d, edits_30d, undone_1d, undone_30d = self.counts.read(now)
        return (
            edits_1d,
            edits_30d,
            undone_1d,
            undone_30d,
            (undone_30d + 1.0) / (edits_30d + 5.0),
            _hours_since(now, self.last_edit),
        )

    def saw_edit(self, now: float) -> None:
        self.counts.add(now, self.EDIT)
        self.last_edit = now

    def saw_undone(self, now: float) -> None:
        self.counts.add(now, self.UNDONE)

    def to_dict(self) -> dict:
        return {"counts": self.counts.to_dict(), "last_edit": self.last_edit}

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        user = cls()
        user.counts = _restore_counts(data["counts"], USER_COUNTS)
        user.last_edit = data["last_edit"]
        return user
