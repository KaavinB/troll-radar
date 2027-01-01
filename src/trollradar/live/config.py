"""Settings for the live pipeline, read from TROLLRADAR_* environment variables."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _flag(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"expected true or false, got {text!r}")


@dataclass(frozen=True)
class LiveConfig:
    kafka_brokers: str = "localhost:19092"
    edits_topic: str = "wiki.edits"
    reverts_topic: str = "wiki.reverts"
    undone_topic: str = "wiki.undone"
    redis_url: str = "redis://localhost:6379/0"
    postgres_dsn: str = "postgresql://trollradar:trollradar@localhost:5432/trollradar"
    model_path: Path = ROOT / "data" / "model.json"
    flag_cutoff: float = 0.381
    rival_flag_cutoff: float = 0.844
    merge_window_seconds: float = 2.5
    tape_dir: Path | None = None
    tape_retention_hours: int = 24
    enable_pageviews: bool = True
    enable_rival: bool = True
    rival_rate_per_sec: float = 2.0
    metrics_port: int | None = None

    @classmethod
    def from_env(cls) -> "LiveConfig":
        """Unset or empty variables keep their defaults."""
        parsers: dict[str, Callable[[str], object]] = {
            "kafka_brokers": str,
            "edits_topic": str,
            "reverts_topic": str,
            "undone_topic": str,
            "redis_url": str,
            "postgres_dsn": str,
            "model_path": Path,
            "flag_cutoff": float,
            "rival_flag_cutoff": float,
            "merge_window_seconds": float,
            "tape_dir": Path,
            "tape_retention_hours": int,
            "enable_pageviews": _flag,
            "enable_rival": _flag,
            "rival_rate_per_sec": float,
            "metrics_port": int,
        }
        values = {}
        for name, parse in parsers.items():
            if raw := os.environ.get(f"TROLLRADAR_{name.upper()}", "").strip():
                values[name] = parse(raw)
        return cls(**values)
