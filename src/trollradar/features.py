"""The numbers the model sees for one edit. Shared by training and the live scorer."""

from trollradar.memory import DAY, HOUR, PAGE_FEATURES, USER_FEATURES

NEW_USER_MAX_EARLIER_EDITS = 100

EDIT_FEATURES = (
    "logged_out",
    "earlier_edits",
    "account_days",
    "size",
    "diff",
    "diff_share",
    "minor",
    "summary_length",
    "in_section",
    "hour",
    "weekday",
    "page_age_days",
    "page_earlier_edits",
)
# Known seconds after the save, from the separate feed of edit tags.
TAG_FEATURES = ("is_restore", "mobile", "visual_editor", "filter_tag")

FEATURES = (*EDIT_FEATURES, *TAG_FEATURES, *PAGE_FEATURES, *USER_FEATURES)


def is_new_user(is_bot: bool, logged_out: bool, edit_count: int | None) -> bool:
    """`edit_count` is the user's total including this edit; it is missing when logged out."""
    if is_bot:
        return False
    return logged_out or (edit_count or 0) - 1 <= NEW_USER_MAX_EARLIER_EDITS


def edit_features(edit: dict) -> tuple[float, ...]:
    """In the order of EDIT_FEATURES. Uses only the edit itself."""
    at, size, diff = edit["at"], edit["size"] or 0, edit["diff"] or 0
    before = max(size - diff, 0)
    registered, created = edit["registered_at"], edit["page_created_at"]
    return (
        float(edit["logged_out"]),
        float(max((edit["edit_count"] or 1) - 1, 0)),
        -1.0 if registered is None or edit["logged_out"] else max(at - registered, 0) / DAY,
        float(size),
        float(diff),
        diff / (before + 100.0),
        float(edit["minor"]),
        float(edit["summary_length"]),
        float(edit["in_section"]),
        at % DAY // HOUR,
        float((at // DAY + 4) % 7),  # 0 is Sunday; 1970-01-01 was a Thursday
        -1.0 if created is None else max(at - created, 0) / DAY,
        float(max((edit["page_edits"] or 1) - 1, 0)),
    )


def tag_features(edit: dict) -> tuple[float, ...]:
    return tuple(float(edit[name]) for name in TAG_FEATURES)
