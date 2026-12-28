"""Prometheus metrics for the live services, and the rolling accuracy the checker reports.

Each service exposes its own metrics on its own port. The rolling numbers look only at edits whose
48-hour wait is over, because a fresh edit is settled early only when it is undone: counting those
would make the junk rate look far higher than it is.
"""

import math
import sys

import numpy as np
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from trollradar.live.store import InMemoryPredictionStore, PostgresStore, PredictionStore
from trollradar.metrics import pr_auc
from trollradar.training.rival import MODEL as RIVAL_MODEL

EDITS_PUBLISHED = Counter("trollradar_edits_published_total", "Article edits published to Redpanda")
REVERTS_PUBLISHED = Counter(
    "trollradar_reverts_published_total", "Revert events published to Redpanda"
)
SSE_RECONNECTS = Counter("trollradar_sse_reconnects_total", "Wikimedia EventStreams reconnects")
LAST_EDIT_TIMESTAMP = Gauge(
    "trollradar_last_edit_timestamp_seconds", "UTC epoch of the newest published edit"
)
MERGER_PENDING = Gauge(
    "trollradar_merger_pending_edits", "Edits currently waiting in the ingestor merge window"
)

EDITS_SEEN = Counter("trollradar_edits_seen_total", "Edit events consumed by the scorer")
PREDICTIONS_WRITTEN = Counter("trollradar_predictions_written_total", "New-user predictions stored")
PREDICTIONS_FLAGGED = Counter(
    "trollradar_predictions_flagged_total", "Predictions at or above the flagging cutoff"
)
UNDOS_APPLIED = Counter(
    "trollradar_undos_applied_total", "Confirmed undos applied to online memory"
)
SCORING_DURATION = Histogram(
    "trollradar_scoring_duration_seconds",
    "Time to compute features, model score, and TreeSHAP reason",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
EDIT_TO_SCORE_LAG = Histogram(
    "trollradar_edit_to_score_lag_seconds",
    "Seconds from Wikipedia save time to stored prediction",
    buckets=(0.5, 1, 2, 4, 6, 10, 15, 30, 60, 120),
)
PREDICTED_RISK = Histogram(
    "trollradar_predicted_risk",
    "Distribution of predicted undo probabilities for drift tracking",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
LAST_PREDICTION_TIMESTAMP = Gauge(
    "trollradar_last_prediction_timestamp_seconds", "UTC epoch of the newest stored prediction"
)

REVERTS_SEEN = Counter(
    "trollradar_reverts_seen_total", "Revert events consumed by the answer checker"
)
JUNK_RECORDED = Counter("trollradar_junk_recorded_total", "Third-party 48h junk outcomes recorded")
CLUEBOT_JUNK_RECORDED = Counter(
    "trollradar_cluebot_junk_total", "Junk outcomes undone by ClueBot NG"
)
RIVAL_SCORED = Counter("trollradar_rival_scored_total", "Live edits scored by Wikipedia AI")
RIVAL_ERRORS = Counter(
    "trollradar_rival_errors_total", "Failed or missing Wikipedia AI score lookups"
)
EXPIRED_SETTLED = Counter(
    "trollradar_expired_settled_total", "Predictions settled as not junk after 48h"
)
ROLLING_SETTLED = Gauge(
    "trollradar_rolling_settled_total", "Settled predictions in the rolling evaluation window"
)
ROLLING_JUNK_RATE = Gauge(
    "trollradar_rolling_junk_rate", "Actual junk share among settled predictions"
)
ROLLING_MEAN_RISK = Gauge(
    "trollradar_rolling_mean_predicted_risk", "Mean predicted risk among settled predictions"
)
ROLLING_PRECISION = Gauge(
    "trollradar_rolling_flagged_precision", "Share of flagged settled predictions that were junk"
)
ROLLING_LIVE_PR_AUC = Gauge("trollradar_rolling_live_pr_auc", "Live PR-AUC on settled predictions")
ROLLING_RIVAL_PR_AUC = Gauge(
    "trollradar_rolling_rival_pr_auc", "Wikipedia AI live PR-AUC on paired settled predictions"
)

_SETTLED_SQL = """
SELECT p.risk, p.flagged, o.junk, r.risk AS rival_risk
FROM predictions p
JOIN outcomes o ON o.rev_id = p.rev_id
LEFT JOIN rival_predictions r ON r.rev_id = p.rev_id AND r.model_name = %(model)s
WHERE p.edit_at <= %(edited_before)s
ORDER BY p.edit_at DESC, p.rev_id DESC
LIMIT %(window)s
"""


def start_metrics_server(port: int | None) -> bool:
    """Serve /metrics on `port`. No port, or 0, serves nothing, so tests and replays never clash."""
    if port is None or port <= 0:
        return False
    start_http_server(port)
    return True


def _settled_rows(store: PredictionStore, window: int, edited_before: float) -> list[dict]:
    """The newest `window` predictions that have an outcome, with the rival's risk when known."""
    if isinstance(store, PostgresStore):
        params = {"model": RIVAL_MODEL, "edited_before": edited_before, "window": max(window, 0)}
        return store._all(_SETTLED_SQL, params)
    rivals = store._rivals if isinstance(store, InMemoryPredictionStore) else {}
    rows = []
    for pred in store.recent_predictions(limit=sys.maxsize):
        if len(rows) >= window:
            break
        if pred["edit_at"] > edited_before:
            continue
        outcome = store.get_outcome(pred["rev_id"])
        if outcome is None:
            continue
        rival = rivals.get((pred["rev_id"], RIVAL_MODEL), {})
        rows.append(
            {
                "risk": pred["risk"],
                "flagged": pred["flagged"],
                "junk": outcome["junk"],
                "rival_risk": rival.get("risk"),
            }
        )
    return rows


def _pr_auc_if_defined(junk: np.ndarray, risk: np.ndarray) -> float | None:
    return pr_auc(junk, risk) if junk.any() and not junk.all() else None


def update_rolling_metrics(
    store: PredictionStore, *, window: int = 2000, edited_before: float | None = None
) -> dict:
    """Accuracy on the newest settled predictions, also written to the rolling gauges.

    Pass `edited_before` as the settling cutoff so only edits whose 48 hours are over count.
    A number that cannot be computed yet is None here and 0 on its gauge.
    """
    cutoff = math.inf if edited_before is None else float(edited_before)
    rows = _settled_rows(store, window, cutoff)
    risk = np.array([row["risk"] for row in rows], dtype=float)
    junk = np.array([bool(row["junk"]) for row in rows], dtype=bool)
    flagged = np.array([bool(row["flagged"]) for row in rows], dtype=bool)
    paired = [row for row in rows if row["rival_risk"] is not None]
    rival_junk = np.array([bool(row["junk"]) for row in paired], dtype=bool)
    rival_risk = np.array([row["rival_risk"] for row in paired], dtype=float)

    summary = {
        "settled": len(rows),
        "junk_rate": float(junk.mean()) if len(rows) else None,
        "mean_risk": float(risk.mean()) if len(rows) else None,
        "precision": float(junk[flagged].mean()) if flagged.any() else None,
        "live_pr_auc": _pr_auc_if_defined(junk, risk),
        "rival_paired": len(paired),
        "rival_pr_auc": _pr_auc_if_defined(rival_junk, rival_risk),
    }
    ROLLING_SETTLED.set(summary["settled"])
    for gauge, key in (
        (ROLLING_JUNK_RATE, "junk_rate"),
        (ROLLING_MEAN_RISK, "mean_risk"),
        (ROLLING_PRECISION, "precision"),
        (ROLLING_LIVE_PR_AUC, "live_pr_auc"),
        (ROLLING_RIVAL_PR_AUC, "rival_pr_auc"),
    ):
        gauge.set(summary[key] if summary[key] is not None else 0.0)
    return summary
