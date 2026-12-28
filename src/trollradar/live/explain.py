"""Score one edit and say in one plain sentence what drove the score.

The reasons come from TreeSHAP: XGBoost splits each score exactly into one share per feature.
Each phrase describes the feature's actual value, so it stays true whichever way it pushed.
"""

from collections.abc import Callable

import numpy as np
import xgboost as xgb

from trollradar.memory import LONG_AGO

BANNED_WORDS = ("troll", "vandal", "fake", "liar", "malicious")
WEEKDAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
NONE_YET = 0.05  # a fading count below this means it has not really happened

Values = dict[str, float]

PAGE_UNDONE = "this page has had recent edits undone"
PAGE_CLEAN = "this page rarely has edits undone"
USER_UNDONE = "earlier edits from this account were undone"
USER_QUIET = "the editor has no other recent edits"
NO_EARLIER_EDIT = "no earlier edit to this page is on record"


def _logged_out(v: Values, up: bool) -> str:
    if v["logged_out"] >= 0.5:
        return "it came from a temporary or logged-out editor"
    return "it came from a registered account"


def _earlier_edits(v: Values, up: bool) -> str:
    count = v["earlier_edits"]
    if count < 1:
        if v["logged_out"] >= 0.5:
            return "the editor has no recorded edit history"
        return "it is the account's first edit"
    if count < 10:
        return "the editor has made only a few edits before"
    return "the editor has made dozens of earlier edits"


def _account_days(v: Values, up: bool) -> str:
    days = v["account_days"]
    if days < 0:
        return "it came from a temporary or logged-out editor"
    if days < 1:
        return "the account was created less than a day earlier"
    if days < 30:
        return "the account is less than a month old"
    return "the account is more than a month old"


def _size(v: Values, up: bool) -> str:
    if v["size"] < 3_000:
        return "the article is very short"
    if v["size"] > 60_000:
        return "the article is long"
    return "the article is of moderate length"


def _diff(v: Values, up: bool) -> str:
    diff = v["diff"]
    if diff <= -100:
        return "it removed a noticeable amount of text"
    if diff < 0:
        return "it removed a little text"
    if diff == 0:
        return "it left the article's length unchanged"
    if diff < 500:
        return "it added a little text"
    return "it added a large amount of text"


def _diff_share(v: Values, up: bool) -> str:
    share = v["diff_share"]
    if share <= -0.2:
        return "it removed a large part of the article"
    if share < 0:
        return "it removed a little text"
    if share == 0:
        return "it left the article's length unchanged"
    if share < 0.2:
        return "it was small next to the article's size"
    return "it grew the article by a large fraction"


def _minor(v: Values, up: bool) -> str:
    return "it was marked as minor" if v["minor"] >= 0.5 else "it was not marked as minor"


def _summary_length(v: Values, up: bool) -> str:
    return "it came with an edit summary" if v["summary_length"] > 0 else "it has no edit summary"


def _in_section(v: Values, up: bool) -> str:
    if v["in_section"] >= 0.5:
        return "it was made to a single section"
    return "it was not tied to one section"


def _hour(v: Values, up: bool) -> str:
    return f"it was made around {int(v['hour']) % 24:02d}:00 UTC"


def _weekday(v: Values, up: bool) -> str:
    return f"it was made on a {WEEKDAYS[int(v['weekday']) % 7]}"


def _is_restore(v: Values, up: bool) -> str:
    if v["is_restore"] >= 0.5:
        return "it undid an earlier edit"
    return "it did not undo another edit"


def _mobile(v: Values, up: bool) -> str:
    return "it was made on mobile" if v["mobile"] >= 0.5 else "it was not made on mobile"


def _visual_editor(v: Values, up: bool) -> str:
    if v["visual_editor"] >= 0.5:
        return "it used the visual editor"
    return "it did not use the visual editor"


def _filter_tag(v: Values, up: bool) -> str:
    if v["filter_tag"] >= 0.5:
        return "it triggered an automated edit warning"
    return "it triggered no automated edit warnings"


def _page_activity(name: str) -> Callable[[Values, bool], str]:
    def phrase(v: Values, up: bool) -> str:
        if v[name] >= 1:
            return "this page has been edited often lately"
        return "this page has seen few edits lately"

    return phrase


def _page_newcomers(name: str) -> Callable[[Values, bool], str]:
    def phrase(v: Values, up: bool) -> str:
        if v[name] >= 1:
            return "other new editors have been editing this page"
        return "few new editors have edited this page lately"

    return phrase


def _page_undone(name: str) -> Callable[[Values, bool], str]:
    def phrase(v: Values, up: bool) -> str:
        return PAGE_UNDONE if v[name] >= NONE_YET else PAGE_CLEAN

    return phrase


def _page_undone_share(v: Values, up: bool) -> str:
    if not up:
        return PAGE_CLEAN
    if v["page_undone_90d"] >= NONE_YET:
        return PAGE_UNDONE
    return "this page has little edit history to go on"


def _page_hours_to_undo(v: Values, up: bool) -> str:
    hours = v["page_hours_to_undo"]
    if hours < 0:
        return PAGE_CLEAN
    if hours < 1:
        return "undone edits on this page are usually reversed within an hour"
    return "undone edits on this page usually stay up for hours"


def _page_hours_since_undone(v: Values, up: bool) -> str:
    hours = v["page_hours_since_undone"]
    if hours >= LONG_AGO / 2:
        return PAGE_CLEAN
    if hours < 24:
        return "an edit on this page was undone in the past day"
    return PAGE_UNDONE


def _page_hours_since_edit(v: Values, up: bool) -> str:
    hours = v["page_hours_since_edit"]
    if hours >= LONG_AGO / 2:
        return NO_EARLIER_EDIT
    if hours < 1:
        return "this page was edited less than an hour earlier"
    if hours < 24:
        return "this page was edited earlier the same day"
    return "this page had not been edited for over a day"


def _page_last_by_same_user(v: Values, up: bool) -> str:
    if v["page_hours_since_edit"] >= LONG_AGO / 2:
        return NO_EARLIER_EDIT
    if v["page_last_by_same_user"] >= 0.5:
        return "it followed the same editor's previous edit to this page"
    return "the previous edit to this page was by someone else"


def _page_last_by_new_user(v: Values, up: bool) -> str:
    if v["page_hours_since_edit"] >= LONG_AGO / 2:
        return NO_EARLIER_EDIT
    if v["page_last_by_new_user"] >= 0.5:
        return "the previous edit to this page was also by a new editor"
    return "the previous edit to this page was by an experienced editor"


def _user_activity(name: str) -> Callable[[Values, bool], str]:
    def phrase(v: Values, up: bool) -> str:
        return "the editor has been active lately" if v[name] >= 0.5 else USER_QUIET

    return phrase


def _user_undone(name: str) -> Callable[[Values, bool], str]:
    def phrase(v: Values, up: bool) -> str:
        if v[name] >= NONE_YET:
            return USER_UNDONE
        if v["user_edits_30d"] < NONE_YET:
            return USER_QUIET
        return "the editor's recent edits have stood"

    return phrase


def _user_undone_share(v: Values, up: bool) -> str:
    if not up:
        return "the editor's recent edits have stood"
    if v["user_undone_30d"] >= NONE_YET:
        return USER_UNDONE
    return "the editor has little recent history to go on"


def _user_hours_since_edit(v: Values, up: bool) -> str:
    hours = v["user_hours_since_edit"]
    if hours >= LONG_AGO / 2:
        return USER_QUIET
    if hours < 1:
        return "the editor made another edit within the past hour"
    return "the editor's last edit was over an hour earlier"


# feature -> (group, phrase). Features in one group say the same thing, so a sentence uses one.
PHRASES: dict[str, tuple[str, Callable[[Values, bool], str]]] = {
    "logged_out": ("identity", _logged_out),
    "earlier_edits": ("experience", _earlier_edits),
    "account_days": ("identity", _account_days),
    "size": ("article_size", _size),
    "diff": ("change_size", _diff),
    "diff_share": ("change_size", _diff_share),
    "minor": ("minor", _minor),
    "summary_length": ("summary", _summary_length),
    "in_section": ("section", _in_section),
    "hour": ("hour", _hour),
    "weekday": ("weekday", _weekday),
    "is_restore": ("restore", _is_restore),
    "mobile": ("mobile", _mobile),
    "visual_editor": ("visual_editor", _visual_editor),
    "filter_tag": ("filter", _filter_tag),
    "page_edits_1d": ("page_activity", _page_activity("page_edits_1d")),
    "page_edits_7d": ("page_activity", _page_activity("page_edits_7d")),
    "page_new_edits_1d": ("page_newcomers", _page_newcomers("page_new_edits_1d")),
    "page_new_edits_7d": ("page_newcomers", _page_newcomers("page_new_edits_7d")),
    "page_new_edits_90d": ("page_newcomers", _page_newcomers("page_new_edits_90d")),
    "page_undone_6h": ("page_undone", _page_undone("page_undone_6h")),
    "page_undone_1d": ("page_undone", _page_undone("page_undone_1d")),
    "page_undone_7d": ("page_undone", _page_undone("page_undone_7d")),
    "page_undone_90d": ("page_undone", _page_undone("page_undone_90d")),
    "page_undone_share": ("page_undone", _page_undone_share),
    "page_hours_to_undo": ("page_undone", _page_hours_to_undo),
    "page_hours_since_edit": ("page_activity", _page_hours_since_edit),
    "page_hours_since_undone": ("page_undone", _page_hours_since_undone),
    "page_last_by_same_user": ("page_last", _page_last_by_same_user),
    "page_last_by_new_user": ("page_last", _page_last_by_new_user),
    "user_edits_1d": ("user_activity", _user_activity("user_edits_1d")),
    "user_edits_30d": ("user_activity", _user_activity("user_edits_30d")),
    "user_undone_1d": ("user_undone", _user_undone("user_undone_1d")),
    "user_undone_30d": ("user_undone", _user_undone("user_undone_30d")),
    "user_undone_share": ("user_undone", _user_undone_share),
    "user_hours_since_edit": ("user_activity", _user_hours_since_edit),
}


def _phrases(ranked: list[tuple[str, float]], values: Values, limit: int) -> list[str]:
    """Phrases for the first features in `ranked`, one per group and never the same twice."""
    chosen: list[str] = []
    groups: set[str] = set()
    for name, contribution in ranked:
        group, phrase = PHRASES[name]
        text = phrase(values, contribution > 0)
        if group in groups or text in chosen:
            continue
        groups.add(group)
        chosen.append(text)
        if len(chosen) == limit:
            break
    return chosen


def describe(
    values: Values, contributions: dict[str, float], risk: float, flag_cutoff: float = 0.381
) -> str:
    """One sentence for a score. `contributions` holds each feature's TreeSHAP share."""
    by_size = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    if risk >= flag_cutoff:
        pushing_up = [item for item in by_size if item[1] > 0]
        reasons = _phrases(pushing_up, values, 2) or ["several small signals add up"]
        return f"Likely to be undone: {' and '.join(reasons)}."
    if risk >= flag_cutoff * 0.5:
        reasons = _phrases(by_size, values, 1) or ["no single signal stands out"]
        return f"Moderate undo risk: {reasons[0]}."
    pushing_down = [item for item in by_size if item[1] < 0]
    reasons = _phrases(pushing_down, values, 2) or ["nothing about it stands out"]
    return f"Lower undo risk: {' and '.join(reasons)}."


def score_and_explain(
    model: xgb.Booster, feature_values: dict[str, float], flag_cutoff: float = 0.381
) -> tuple[float, str, tuple[tuple[str, float], ...]]:
    """(risk from 0 to 1, one sentence, the three biggest TreeSHAP shares)."""
    names = list(model.feature_names)
    row = np.array([[float(feature_values[name]) for name in names]], dtype=np.float32)
    data = xgb.DMatrix(row, feature_names=names)
    risk = min(max(float(model.predict(data)[0]), 0.0), 1.0)
    shares = model.predict(data, pred_contribs=True)[0][:-1]
    contributions = dict(zip(names, (float(share) for share in shares), strict=True))
    by_size = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    top = tuple((name, round(share, 4)) for name, share in by_size[:3])
    values = {name: float(feature_values[name]) for name in names}
    return risk, describe(values, contributions, risk, flag_cutoff), top
