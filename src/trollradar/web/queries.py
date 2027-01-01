"""Read-only queries behind the public API.

Every public row is built by `_public_item`, which copies an explicit list of fields. Who made an
edit, who undid it, and the edit's text or summary are never selected, so they cannot leak.

PostgreSQL answers with joins; the in-memory store used by tests has no query language, so its
tables are joined in Python with the same filters and order.
"""

import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import numpy as np

from trollradar.facts import FACTS_DIR
from trollradar.live.store import SETTLE_HORIZON, InMemoryPredictionStore, PredictionStore
from trollradar.metrics import cutoff_for_recall, pr_auc, precision_and_recall
from trollradar.training.rival import MODEL as RIVAL_MODEL

Sort = Literal["views_at_risk", "risk", "recent", "disagreement"]
View = Literal["flagged", "undone", "disagreements", "all"]

# Each model flags at the score where it catches half of the undone edits. Their raw scores are on
# different scales, so they are only compared through these cut-offs.
DEFAULT_FLAG_CUTOFF = 0.381
DEFAULT_RIVAL_FLAG_CUTOFF = 0.844

# Platt scaling fitted on 11,934 random October 2026 edits. It turns the raw score from Wikipedia's
# AI into a chance of being undone, like our own score, without changing how it ranks edits.
RIVAL_PLATT_SLOPE = 0.956650
RIVAL_PLATT_INTERCEPT = -2.543813

ACTIVITY_BUCKETS = 12
ACTIVITY_BUCKET_SECONDS = 300

WIKI = "https://en.wikipedia.org"

PREDICTION_FIELDS = (
    "rev_id",
    "page_id",
    "page_title",
    "edit_at",
    "predicted_at",
    "latency_ms",
    "risk",
    "flagged",
    "reason",
    "top_factors",
    "daily_views",
    "expected_views_at_risk",
    "model_version",
)
OUTCOME_FIELDS = (
    "settled_at",
    "junk",
    "reverted_at",
    "seconds_up",
    "undone_by_cluebot",
    "undo_stood",
    "label_source",
)

FACTOR_LABELS = {
    "logged_out": "Logged-out editor",
    "earlier_edits": "Editor's earlier edits",
    "account_days": "Account age",
    "size": "Article length",
    "diff": "Characters changed",
    "diff_share": "Change relative to article",
    "minor": "Marked as minor",
    "summary_length": "Edit summary length",
    "in_section": "Section edit",
    "hour": "Hour of day (UTC)",
    "weekday": "Day of week",
    "page_age_days": "Article age",
    "page_earlier_edits": "Article's earlier edits",
    "is_restore": "Undoes another edit",
    "mobile": "Made on mobile",
    "visual_editor": "Visual editor",
    "filter_tag": "Automated edit warning",
    "page_edits_1d": "Article edits, past day",
    "page_edits_7d": "Article edits, past week",
    "page_new_edits_1d": "New-editor edits to article, past day",
    "page_new_edits_7d": "New-editor edits to article, past week",
    "page_new_edits_90d": "New-editor edits to article, 90 days",
    "page_undone_6h": "Article edits undone, past 6 hours",
    "page_undone_1d": "Article edits undone, past day",
    "page_undone_7d": "Article edits undone, past week",
    "page_undone_90d": "Article edits undone, 90 days",
    "page_undone_share": "Share of article's new-editor edits undone",
    "page_hours_to_undo": "Typical time to undo on this article",
    "page_hours_since_edit": "Time since article's last edit",
    "page_hours_since_undone": "Time since article's last undo",
    "page_last_by_same_user": "Follows the same editor's edit",
    "page_last_by_new_user": "Previous edit by a new editor",
    "user_edits_1d": "Editor's edits, past day",
    "user_edits_30d": "Editor's edits, 30 days",
    "user_undone_1d": "Editor's edits undone, past day",
    "user_undone_30d": "Editor's edits undone, 30 days",
    "user_undone_share": "Share of editor's edits undone",
    "user_hours_since_edit": "Time since editor's last edit",
}

_SELECT = (
    "SELECT "
    + ", ".join(
        [f"p.{name}" for name in PREDICTION_FIELDS]
        + [f"o.{name}" for name in OUTCOME_FIELDS]
        + ["r.risk AS rival_risk"]
    )
    + " FROM predictions p"
    " LEFT JOIN outcomes o ON o.rev_id = p.rev_id"
    " LEFT JOIN rival_predictions r ON r.rev_id = p.rev_id AND r.model_name = %(rival_model)s"
)


def _cutoff_margin(score: float, cutoff: float) -> float:
    """How far a score is from its cut-off: -1 at score 0, 0 at the cut-off, +1 at score 1."""
    if score >= cutoff:
        return (score - cutoff) / (1.0 - cutoff)
    return (score - cutoff) / cutoff


def _cutoff_margin_sql(score: str, cutoff: str) -> str:
    return (
        f"CASE WHEN {score} >= {cutoff} THEN ({score} - {cutoff}) / (1.0 - {cutoff}) "
        f"ELSE ({score} - {cutoff}) / {cutoff} END"
    )


def _is_split(row: dict, rival_flag_cutoff: float) -> bool:
    """Whether exactly one model flagged an edit that both scored."""
    if row["rival_risk"] is None:
        return False
    return bool(row["flagged"]) != (row["rival_risk"] >= rival_flag_cutoff)


def _disagreement_key(row: dict, flag_cutoff: float, rival_flag_cutoff: float) -> tuple:
    if row["rival_risk"] is None:
        return (True, False, 0.0, -row["edit_at"], -row["rev_id"])
    gap = abs(
        _cutoff_margin(row["risk"], flag_cutoff)
        - _cutoff_margin(row["rival_risk"], rival_flag_cutoff)
    )
    return (False, not _is_split(row, rival_flag_cutoff), -gap, -row["edit_at"], -row["rev_id"])


_SPLIT_SQL = "p.flagged <> (r.risk >= %(rival_cutoff)s)"

_ORDER_SQL: dict[str, str] = {
    "views_at_risk": (
        "p.expected_views_at_risk DESC NULLS LAST, p.risk DESC, p.edit_at DESC, p.rev_id DESC"
    ),
    "risk": "p.risk DESC, p.edit_at DESC, p.rev_id DESC",
    "recent": "p.edit_at DESC, p.rev_id DESC",
    "disagreement": (
        f"(r.risk IS NULL), ({_SPLIT_SQL}) DESC, "
        f"ABS({_cutoff_margin_sql('p.risk', '%(flag_cutoff)s')}"
        f" - {_cutoff_margin_sql('r.risk', '%(rival_cutoff)s')}) DESC, "
        "p.edit_at DESC, p.rev_id DESC"
    ),
}

_ORDER_KEY = {
    "views_at_risk": lambda row, *_: (
        row["expected_views_at_risk"] is None,
        -(row["expected_views_at_risk"] or 0.0),
        -row["risk"],
        -row["edit_at"],
        -row["rev_id"],
    ),
    "risk": lambda row, *_: (-row["risk"], -row["edit_at"], -row["rev_id"]),
    "recent": lambda row, *_: (-row["edit_at"], -row["rev_id"]),
    "disagreement": _disagreement_key,
}

_VIEW_SQL: dict[str, str] = {
    "flagged": "p.flagged",
    "undone": "(o.settled_at IS NOT NULL AND o.junk)",
    "disagreements": f"(r.risk IS NOT NULL AND ({_SPLIT_SQL}))",
    "all": "TRUE",
}

_VIEW_FILTER = {
    "flagged": lambda row, _: row["flagged"],
    "undone": lambda row, _: row["settled_at"] is not None and row["junk"],
    "disagreements": _is_split,
    "all": lambda row, _: True,
}


def _finite(value: float | None) -> float | None:
    """JSON has no NaN or Infinity, so those become None."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def calibrate_rival_risk(
    raw: float | None,
    *,
    slope: float = RIVAL_PLATT_SLOPE,
    intercept: float = RIVAL_PLATT_INTERCEPT,
) -> float | None:
    """The chance of being undone within 48 hours that a raw score from Wikipedia's AI stands for.
    A missing or non-finite score stays None."""
    raw = _finite(raw)
    if raw is None:
        return None
    score = min(max(raw, 1e-6), 1.0 - 1e-6)
    z = slope * math.log(score / (1.0 - score)) + intercept
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _check_cutoffs(*cutoffs: float) -> None:
    for cutoff in cutoffs:
        if not 0.0 < cutoff < 1.0:
            raise ValueError(f"a flag cut-off must be between 0 and 1, got {cutoff!r}")


def _normalize_title(text: str) -> str:
    return " ".join(text.replace("_", " ").split()).lower()


def _sql(store: PredictionStore, query: str, params: dict) -> list[dict]:
    return store._all(query, params)  # type: ignore[attr-defined]


def _memory_rows(store: InMemoryPredictionStore) -> list[dict]:
    rows = []
    for rev_id, prediction in store._predictions.items():
        outcome = store._outcomes.get(rev_id) or {}
        rival = store._rivals.get((rev_id, RIVAL_MODEL)) or {}
        row = {name: prediction[name] for name in PREDICTION_FIELDS}
        row |= {name: outcome.get(name) for name in OUTCOME_FIELDS}
        row["rival_risk"] = rival.get("risk")
        rows.append(row)
    return rows


def _status(row: dict) -> str:
    if row["settled_at"] is None:
        return "pending"
    if not row["junk"]:
        return "stood_48h"
    if row["undo_stood"] is False:
        return "undo_reversed"
    if row["undone_by_cluebot"]:
        return "undone_cluebot"
    return "undone"


def _factors(stored: list) -> list[dict]:
    return [
        {
            "feature": name,
            "label": FACTOR_LABELS.get(name, name.replace("_", " ").capitalize()),
            "share": _finite(share),
        }
        for name, share in stored
    ]


def _public_item(row: dict, *, rival_flag_cutoff: float = DEFAULT_RIVAL_FLAG_CUTOFF) -> dict:
    title = row["page_title"]
    rival_risk = _finite(row["rival_risk"])
    junk = row["settled_at"] is not None and row["junk"]
    return {
        "rev_id": row["rev_id"],
        "page_id": row["page_id"],
        "page_title": title,
        "display_title": title.replace("_", " "),
        "diff_url": f"{WIKI}/w/index.php?diff={row['rev_id']}",
        "article_url": f"{WIKI}/wiki/{quote(title.replace(' ', '_'))}",
        "edit_at": row["edit_at"],
        "predicted_at": _finite(row["predicted_at"]),
        "latency_ms": row["latency_ms"],
        "risk": _finite(row["risk"]),
        "flagged": bool(row["flagged"]),
        "reason": row["reason"],
        "top_factors": _factors(row["top_factors"]),
        "daily_views": _finite(row["daily_views"]),
        "expected_views_at_risk": _finite(row["expected_views_at_risk"]),
        "rival_risk": rival_risk,
        "rival_calibrated_risk": calibrate_rival_risk(rival_risk),
        "rival_flagged": None if rival_risk is None else bool(rival_risk >= rival_flag_cutoff),
        "status": _status(row),
        "seconds_up": int(row["seconds_up"]) if junk and row["seconds_up"] is not None else None,
        "model_version": row["model_version"],
    }


def queue_items(
    store: PredictionStore,
    *,
    sort: Sort = "views_at_risk",
    flagged_only: bool = True,
    view: View | None = None,
    query: str = "",
    limit: int = 50,
    flag_cutoff: float = DEFAULT_FLAG_CUTOFF,
    rival_flag_cutoff: float = DEFAULT_RIVAL_FLAG_CUTOFF,
) -> list[dict]:
    """Scored edits for the queue. `flagged_only` picks the rows unless a `view` is given. A
    query of digits matches a revision id; any other text matches part of the article title,
    ignoring case and treating `_` as a space.

    The disagreements view keeps edits that exactly one model flagged. The disagreement sort puts
    those first, then the widest gap between the two scores, each measured from its own cut-off."""
    _check_cutoffs(flag_cutoff, rival_flag_cutoff)
    if sort not in _ORDER_SQL:
        raise ValueError(f"unknown sort {sort!r}")
    if view is None:
        view = "flagged" if flagged_only else "all"
    if view not in _VIEW_SQL:
        raise ValueError(f"unknown view {view!r}")
    query = query.strip()
    rev_id = int(query) if query.isdigit() else None
    title = _normalize_title(query) if query and rev_id is None else None
    limit = max(limit, 0)

    if isinstance(store, InMemoryPredictionStore):
        rows = [
            row
            for row in _memory_rows(store)
            if _VIEW_FILTER[view](row, rival_flag_cutoff)
            and (rev_id is None or row["rev_id"] == rev_id)
            and (title is None or title in _normalize_title(row["page_title"]))
        ]
        rows.sort(key=lambda row: _ORDER_KEY[sort](row, flag_cutoff, rival_flag_cutoff))
        rows = rows[:limit]
    else:
        conditions = [_VIEW_SQL[view]]
        if rev_id is not None:
            conditions.append("p.rev_id = %(rev_id)s")
        if title is not None:
            conditions.append("strpos(replace(lower(p.page_title), '_', ' '), %(title)s) > 0")
        statement = (
            f"{_SELECT} WHERE {' AND '.join(conditions)} "
            f"ORDER BY {_ORDER_SQL[sort]} LIMIT %(limit)s"
        )
        params = {
            "rival_model": RIVAL_MODEL,
            "rev_id": rev_id,
            "title": title,
            "limit": limit,
            "flag_cutoff": flag_cutoff,
            "rival_cutoff": rival_flag_cutoff,
        }
        rows = _sql(store, statement, params)
    return [_public_item(row, rival_flag_cutoff=rival_flag_cutoff) for row in rows]


def edit_detail(
    store: PredictionStore,
    rev_id: int,
    *,
    rival_flag_cutoff: float = DEFAULT_RIVAL_FLAG_CUTOFF,
) -> dict | None:
    _check_cutoffs(rival_flag_cutoff)
    if isinstance(store, InMemoryPredictionStore):
        rows = [row for row in _memory_rows(store) if row["rev_id"] == rev_id]
    else:
        statement = f"{_SELECT} WHERE p.rev_id = %(rev_id)s"
        rows = _sql(store, statement, {"rival_model": RIVAL_MODEL, "rev_id": rev_id})
    if not rows:
        return None
    row = rows[0]
    item = _public_item(row, rival_flag_cutoff=rival_flag_cutoff)
    item["outcome"] = (
        None
        if row["settled_at"] is None
        else {
            "settled_at": _finite(row["settled_at"]),
            "junk": bool(row["junk"]),
            "reverted_at": row["reverted_at"],
            "seconds_up": row["seconds_up"],
            "undone_by_cluebot": bool(row["undone_by_cluebot"]),
            "undo_stood": row["undo_stood"],
            "label_source": row["label_source"],
        }
    )
    return item


def last_prediction_at(store: PredictionStore) -> float | None:
    if isinstance(store, InMemoryPredictionStore):
        times = [row["predicted_at"] for row in store._predictions.values()]
        return _finite(max(times)) if times else None
    rows = _sql(store, "SELECT max(predicted_at) AS last FROM predictions", {})
    return _finite(rows[0]["last"])


def _settled_rows(store: PredictionStore, edited_before: float) -> list[dict]:
    """Only edits whose 48-hour window is over, so early undos do not bias live accuracy."""
    if isinstance(store, InMemoryPredictionStore):
        return [
            row
            for row in _memory_rows(store)
            if row["settled_at"] is not None and row["edit_at"] <= edited_before
        ]
    return _sql(
        store,
        "SELECT p.risk, o.junk, o.seconds_up, o.undone_by_cluebot, r.risk AS rival_risk "
        "FROM predictions p JOIN outcomes o ON o.rev_id = p.rev_id "
        "LEFT JOIN rival_predictions r "
        "ON r.rev_id = p.rev_id AND r.model_name = %(rival_model)s "
        "WHERE p.edit_at <= %(edited_before)s",
        {"rival_model": RIVAL_MODEL, "edited_before": edited_before},
    )


def _recent_activity(store: PredictionStore, now: float) -> list[dict]:
    """Edits saved in the hour ending at `now`, in five-minute buckets from oldest to newest.
    A bucket holds edits from its start up to the next start; the last one includes `now`."""
    end = int(now)
    first = end - ACTIVITY_BUCKETS * ACTIVITY_BUCKET_SECONDS
    last = ACTIVITY_BUCKETS - 1
    buckets = [
        {"start": first + index * ACTIVITY_BUCKET_SECONDS, "total": 0, "flagged": 0, "undone": 0}
        for index in range(ACTIVITY_BUCKETS)
    ]
    if isinstance(store, InMemoryPredictionStore):
        for rev_id, prediction in store._predictions.items():
            if not first <= prediction["edit_at"] <= end:
                continue
            index = min((prediction["edit_at"] - first) // ACTIVITY_BUCKET_SECONDS, last)
            outcome = store._outcomes.get(rev_id) or {}
            buckets[index]["total"] += 1
            buckets[index]["flagged"] += bool(prediction["flagged"])
            buckets[index]["undone"] += bool(outcome.get("junk"))
        return buckets
    rows = _sql(
        store,
        "SELECT LEAST((p.edit_at - %(first)s) / %(width)s, %(last)s) AS bucket, "
        "count(*) AS total, count(*) FILTER (WHERE p.flagged) AS flagged, "
        "count(*) FILTER (WHERE o.junk) AS undone "
        "FROM predictions p LEFT JOIN outcomes o ON o.rev_id = p.rev_id "
        "WHERE p.edit_at BETWEEN %(first)s AND %(end)s GROUP BY 1",
        {"first": first, "end": end, "width": ACTIVITY_BUCKET_SECONDS, "last": last},
    )
    for row in rows:
        buckets[row["bucket"]] |= {name: row[name] for name in ("total", "flagged", "undone")}
    return buckets


def _has_both_classes(junk: np.ndarray) -> bool:
    return bool(junk.any() and not junk.all())


def _at_half_recall(junk: np.ndarray, scores: np.ndarray) -> tuple[float | None, int]:
    flagged = scores >= cutoff_for_recall(junk, scores, 0.5)
    precision, _ = precision_and_recall(junk, flagged)
    return _finite(precision), int(np.sum(flagged & ~junk))


def live_scoreboard(
    store: PredictionStore,
    flag_cutoff: float = DEFAULT_FLAG_CUTOFF,
    *,
    rival_flag_cutoff: float = DEFAULT_RIVAL_FLAG_CUTOFF,
    now: float | None = None,
) -> dict:
    """Counts and accuracy of the live run. Only edits whose 48-hour check has passed enter the
    graded set, and accuracy needs both undone and stood edits; until then it is None.
    `undone_total` and `activity` also count recent undos, so they never feed an accuracy number."""
    _check_cutoffs(flag_cutoff, rival_flag_cutoff)
    now = time.time() if now is None else float(now)
    summary = store.live_summary()
    settled = _settled_rows(store, edited_before=now - SETTLE_HORIZON)
    junk = np.array([bool(row["junk"]) for row in settled], dtype=bool)
    risk = np.array([float(row["risk"]) for row in settled], dtype=float)
    flagged = risk >= flag_cutoff

    board = {
        "predictions": int(summary["predictions"]),
        "flagged": int(summary["flagged"]),
        "awaiting_48h": int(summary["predictions"]) - len(settled),
        "settled": len(settled),
        "junk": int(junk.sum()),
        "cluebot_junk": sum(bool(row["junk"] and row["undone_by_cluebot"]) for row in settled),
        "undone_total": int(summary["junk"]),
        "activity": _recent_activity(store, now),
        "rival_scored": int(summary["rival_scored"]),
        "median_latency_ms": _finite(summary["median_latency_ms"]),
        "last_prediction_at": last_prediction_at(store),
        "flag_cutoff": flag_cutoff,
        "rival_flag_cutoff": rival_flag_cutoff,
        "rival_calibrated_cutoff": calibrate_rival_risk(rival_flag_cutoff),
        "pr_auc": None,
        "precision_at_cutoff": None,
        "recall_at_cutoff": None,
        "false_alarms_at_cutoff": None,
        "median_minutes_saved": None,
        "paired_with_rival": 0,
        "rival_pr_auc": None,
        "ours_paired_pr_auc": None,
        "precision_at_50_recall_ours": None,
        "precision_at_50_recall_rival": None,
        "false_alarms_at_50_recall_ours": None,
        "false_alarms_at_50_recall_rival": None,
    }

    minutes_up = [
        row["seconds_up"] / 60
        for row, hit in zip(settled, flagged & junk, strict=True)
        if hit and row["seconds_up"] is not None
    ]
    if minutes_up:
        board["median_minutes_saved"] = _finite(statistics.median(minutes_up))

    if _has_both_classes(junk):
        precision, recall = precision_and_recall(junk, flagged)
        board |= {
            "pr_auc": _finite(pr_auc(junk, risk)),
            "precision_at_cutoff": _finite(precision),
            "recall_at_cutoff": _finite(recall),
            "false_alarms_at_cutoff": int(np.sum(flagged & ~junk)),
        }

    paired = [row for row in settled if row["rival_risk"] is not None]
    board["paired_with_rival"] = len(paired)
    paired_junk = np.array([bool(row["junk"]) for row in paired], dtype=bool)
    if _has_both_classes(paired_junk):
        ours = np.array([float(row["risk"]) for row in paired], dtype=float)
        theirs = np.array([float(row["rival_risk"]) for row in paired], dtype=float)
        ours_precision, ours_false = _at_half_recall(paired_junk, ours)
        rival_precision, rival_false = _at_half_recall(paired_junk, theirs)
        board |= {
            "ours_paired_pr_auc": _finite(pr_auc(paired_junk, ours)),
            "rival_pr_auc": _finite(pr_auc(paired_junk, theirs)),
            "precision_at_50_recall_ours": ours_precision,
            "precision_at_50_recall_rival": rival_precision,
            "false_alarms_at_50_recall_ours": ours_false,
            "false_alarms_at_50_recall_rival": rival_false,
        }
    return board


def _read_facts(path: Path) -> tuple[str | None, dict[str, object]] | None:
    try:
        recorded = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    return recorded.get("measured_at"), {fact["what"]: fact["value"] for fact in recorded["facts"]}


def _number(text: object) -> float | None:
    """Reads 0.619, "11,934", "+0.099" or "61.5%" (as 0.615)."""
    if isinstance(text, int | float) and not isinstance(text, bool):
        return _finite(text)
    if not isinstance(text, str):
        return None
    cleaned = text.strip().replace(",", "")
    scale = 1.0
    if cleaned.endswith("%"):
        cleaned, scale = cleaned[:-1], 0.01
    try:
        return _finite(float(cleaned) * scale)
    except ValueError:
        return None


def _count(text: object) -> int | None:
    value = _number(text)
    return None if value is None else round(value)


def _split(text: object, separator: str, parse) -> tuple | None:
    if not isinstance(text, str) or separator not in text:
        return None
    first, second = (parse(part) for part in text.split(separator, 1))
    return None if first is None or second is None else (first, second)


def _pair(text: object, parse=_number) -> dict | None:
    """Reads "0.601 vs 0.510" as ours vs Wikipedia's AI."""
    split = _split(text, " vs ", parse)
    return None if split is None else {"ours": split[0], "rival": split[1]}


_CALIBRATION_FACT = re.compile(r"Predicted (\d+(?:\.\d+)?%) risk \(([\d,]+) edits\): were junk")


def _calibration(facts: dict[str, object]) -> list[dict]:
    """How often edits given each predicted risk were really undone, from the lowest risk up."""
    bands = []
    for what, value in facts.items():
        found = _CALIBRATION_FACT.fullmatch(what)
        actual = _number(value)
        if found is None or actual is None:
            continue
        bands.append(
            {
                "predicted": round(_number(found[1]), 6),
                "actual": round(actual, 6),
                "edits": _count(found[2]),
            }
        )
    return sorted(bands, key=lambda band: band["predicted"])


def backtest_scoreboard(facts_dir: Path = FACTS_DIR) -> dict:
    """The October 2026 backtest and the live label check, read from the facts files. Missing
    files leave their part out; a missing fact reads as None."""
    board: dict = {}
    backtest = _read_facts(facts_dir / "m1-backtest.json")
    if backtest is not None:
        measured_at, facts = backtest
        interval = _split(facts.get("95% interval of our lead"), " to ", _number)
        board |= {
            "measured_at": measured_at,
            "edits_compared": _count(facts.get("Random October edits scored by both")),
            "junk_share": _number(facts.get("Share of them that were junk")),
            "pr_auc": {
                "ours": _number(facts.get("PR-AUC, us")),
                "rival": _number(facts.get("PR-AUC, Wikipedia's AI")),
            },
            "lead": _number(facts.get("Our lead in PR-AUC")),
            "lead_interval": None if interval is None else list(interval),
            "weeks": [
                _pair(facts.get(f"Week {week} PR-AUC, us vs Wikipedia's AI"))
                for week in range(1, 5)
            ],
            "calibration": _calibration(facts),
            "precision_at_50_recall": _pair(
                facts.get("Flags that were right when catching 50% of junk, us vs Wikipedia's AI")
            ),
            "false_alarms_at_50_recall": _pair(
                facts.get("False alarms when catching 50% of junk, us vs Wikipedia's AI"),
                parse=_count,
            ),
            "flag_cutoff": _number(
                facts.get("Flagging cut-off, set on September to catch half the junk")
            ),
            "precision_at_cutoff": _number(facts.get("At that cut-off: flags that were right")),
            "recall_at_cutoff": _number(facts.get("At that cut-off: junk caught")),
            "minutes_up_flagged_junk": _number(
                facts.get("Flagged junk: typical minutes it stayed up")
            ),
            "put_back_share": _number(facts.get("Junk later put back by an experienced editor")),
            "cluebot_precision": _number(facts.get("ClueBot NG flags that were right")),
            "ours_precision_at_cluebot_flags": _number(
                facts.get("Our flags that were right, at the same number of flags")
            ),
            "cluebot_share_of_junk": _number(facts.get("Share of all junk ClueBot NG undid")),
        }
    parity = _read_facts(facts_dir / "m2-label-parity.json")
    if parity is not None:
        measured_at, facts = parity
        board |= {
            "label_measured_at": measured_at,
            "label_edits_checked": _count(facts.get("Random edits checked against the live API")),
            "label_agreement": _number(
                facts.get("Tag + undone by someone else within 48h vs junk: agreement")
            ),
        }
    return board
