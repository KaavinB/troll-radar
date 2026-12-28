"""Rows the live scorer writes to PostgreSQL."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PredictionRecord:
    rev_id: int
    page_id: int
    page_title: str
    user_key: int
    edit_at: int
    predicted_at: float
    latency_ms: int
    risk: float
    flagged: bool
    reason: str
    top_factors: tuple[tuple[str, float], ...]
    daily_views: float | None
    expected_views_at_risk: float | None
    model_version: str
    features: dict[str, float]


@dataclass(frozen=True)
class OutcomeRecord:
    rev_id: int
    settled_at: float
    junk: bool
    reverted_at: int | None = None
    seconds_up: int | None = None
    undone_by_user_key: int | None = None
    undone_by_cluebot: bool = False
    undo_rev_id: int | None = None
    undo_stood: bool | None = None
    label_source: str = "live_stream"


@dataclass(frozen=True)
class RivalRecord:
    rev_id: int
    scored_at: float
    model_name: str
    risk: float | None
    status_code: int
