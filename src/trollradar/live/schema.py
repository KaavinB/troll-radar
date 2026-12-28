"""Events passed between the live stages, and parsers for Wikimedia's public streams.

Like the training download, no event holds a username, an edit summary or edit text: users
become a one-way hash and summaries become a length.
"""

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Self

from trollradar import features
from trollradar.training import download

WIKI = "enwiki"
ARTICLES = 0
KNOWN_AFTER = 60
REVERTED_TAG = "mw-reverted"
REVERT_ACTION_TAGS = frozenset({"mw-undo", "mw-rollback", "mw-manual-revert"})


def parse_iso_epoch(text: str | None) -> int | None:
    """'2026-12-28T18:23:45Z' as whole seconds since 1970. Times without a zone are UTC."""
    if not isinstance(text, str) or not text:
        return None
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp())


def extract_tag_flags(tags: Iterable[str]) -> tuple[bool, bool, bool, bool]:
    """(is_restore, mobile, visual_editor, filter_tag), read the same way as the training data."""
    tags = tuple(tags)
    joined = ",".join(tags).lower()
    return (
        any(tag in REVERT_ACTION_TAGS for tag in tags),
        "mobile" in joined,
        "visualeditor" in joined,
        any(word in joined for word in download.FILTER_WORDS),
    )


class _Json:
    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> Self:
        return cls(**json.loads(raw))


@dataclass(frozen=True)
class EditEvent(_Json):
    rev_id: int
    page_id: int
    page_title: str
    user_key: int | None
    at: int
    logged_out: bool
    edit_count: int | None
    registered_at: int | None
    is_bot: bool
    is_cluebot: bool
    has_parent: bool
    parent_rev_id: int | None
    rev_sha1: str | None
    size: int | None
    diff: int | None
    minor: bool
    hidden: bool
    summary_length: int
    in_section: bool
    is_restore: bool
    mobile: bool
    visual_editor: bool
    filter_tag: bool
    ingested_at: float

    def is_new_user(self) -> bool:
        return self.user_key is not None and features.is_new_user(
            self.is_bot, self.logged_out, self.edit_count
        )

    def is_scored(self) -> bool:
        return self.is_new_user() and not self.hidden and self.has_parent

    def to_feature_dict(self) -> dict:
        """The input `features.edit_features` and `features.tag_features` expect."""
        return {
            "at": self.at,
            "logged_out": self.logged_out,
            "edit_count": self.edit_count,
            "registered_at": self.registered_at,
            "size": self.size,
            "diff": self.diff,
            "minor": self.minor,
            "summary_length": self.summary_length,
            "in_section": self.in_section,
            "page_created_at": None,
            "page_edits": 2 if self.has_parent else 1,
            "is_restore": self.is_restore,
            "mobile": self.mobile,
            "visual_editor": self.visual_editor,
            "filter_tag": self.filter_tag,
        }

    def with_enrichment(
        self, *, diff: int | None = None, tags: Iterable[str] | None = None
    ) -> "EditEvent":
        """Adds what the other streams know: the size change, and tags (which only add flags)."""
        changes: dict = {}
        if diff is not None:
            changes["diff"] = diff
        if tags is not None:
            is_restore, mobile, visual_editor, filter_tag = extract_tag_flags(tags)
            changes |= {
                "is_restore": self.is_restore or is_restore,
                "mobile": self.mobile or mobile,
                "visual_editor": self.visual_editor or visual_editor,
                "filter_tag": self.filter_tag or filter_tag,
            }
        return replace(self, **changes)


@dataclass(frozen=True)
class RevertEvent(_Json):
    rev_id: int
    page_id: int
    page_title: str
    rev_at: int
    detected_at: int
    tags: tuple[str, ...]
    undone_by_rev_id: int | None = None
    undone_by_user_key: int | None = None
    undone_by_cluebot: bool | None = None
    reverted_after: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "tags", tuple(self.tags))


@dataclass(frozen=True)
class UndoneEvent(_Json):
    rev_id: int
    page_id: int
    user_key: int
    at: int
    seconds_up: int


def _is_int(value: object) -> bool:
    return type(value) is int


def parse_revision_create(payload: dict, ingested_at: float | None = None) -> EditEvent | None:
    """An article edit from `mediawiki.revision-create`, or None for anything else."""
    if payload.get("database") != WIKI or payload.get("page_namespace") != ARTICLES:
        return None
    page_id, rev_id = payload.get("page_id"), payload.get("rev_id")
    at = parse_iso_epoch(payload.get("rev_timestamp"))
    if not _is_int(page_id) or not _is_int(rev_id) or at is None:
        return None

    performer = payload.get("performer") or {}
    user_id = performer.get("user_id")
    user_text = performer.get("user_text") or ""
    user_groups = performer.get("user_groups") or ()
    user_key = download.user_key(str(user_id) if user_id else "", user_text)
    # The stream counts edits before this one; the history and `features` count this one too.
    raw_edit_count = performer.get("user_edit_count")
    parent_rev_id = payload.get("rev_parent_id") or None
    summary_length, in_section = download.summary_shape(payload.get("comment") or "")
    return EditEvent(
        rev_id=rev_id,
        page_id=page_id,
        page_title=payload.get("page_title") or "",
        user_key=user_key,
        at=at,
        logged_out=(not user_id) or ("temp" in user_groups),
        edit_count=int(raw_edit_count) + 1 if raw_edit_count is not None else None,
        registered_at=parse_iso_epoch(performer.get("user_registration_dt")),
        is_bot=bool(performer.get("user_is_bot")) or ("bot" in user_groups),
        is_cluebot=user_text == "ClueBot NG",
        has_parent=bool(parent_rev_id),
        parent_rev_id=parent_rev_id,
        rev_sha1=payload.get("rev_sha1"),
        size=payload.get("rev_len"),
        diff=None,
        minor=bool(payload.get("rev_minor_edit", False)),
        hidden=user_key is None,
        summary_length=summary_length,
        in_section=in_section,
        is_restore=False,
        mobile=False,
        visual_editor=False,
        filter_tag=False,
        ingested_at=time.time() if ingested_at is None else ingested_at,
    )


def parse_recentchange_diff(payload: dict) -> tuple[int, int] | None:
    """(rev_id, change in bytes) for an article edit from `mediawiki.recentchange`."""
    if payload.get("wiki") != WIKI or payload.get("namespace") != ARTICLES:
        return None
    if payload.get("type") != "edit":
        return None
    rev_id = (payload.get("revision") or {}).get("new")
    length = payload.get("length") or {}
    new, old = length.get("new"), length.get("old")
    if not (_is_int(rev_id) and _is_int(new) and _is_int(old)):
        return None
    return rev_id, new - old


def parse_tags_change(payload: dict) -> tuple[int, list[str], RevertEvent | None] | None:
    """(rev_id, tags, revert) from `mediawiki.revision-tags-change`.

    `revert` is set only when this change is the one that added the reverted tag.
    """
    if payload.get("database") != WIKI or payload.get("page_namespace") != ARTICLES:
        return None
    rev_id, page_id = payload.get("rev_id"), payload.get("page_id")
    if not _is_int(rev_id) or not _is_int(page_id):
        return None
    tags = [tag for tag in payload.get("tags") or () if isinstance(tag, str)]
    prior = (payload.get("prior_state") or {}).get("tags") or ()
    rev_at = parse_iso_epoch(payload.get("rev_timestamp"))
    if REVERTED_TAG not in tags or REVERTED_TAG in prior or rev_at is None:
        return rev_id, tags, None
    detected_at = parse_iso_epoch((payload.get("meta") or {}).get("dt"))
    revert = RevertEvent(
        rev_id=rev_id,
        page_id=page_id,
        page_title=payload.get("page_title") or "",
        rev_at=rev_at,
        detected_at=rev_at if detected_at is None else detected_at,
        tags=tuple(tags),
    )
    return rev_id, tags, revert
