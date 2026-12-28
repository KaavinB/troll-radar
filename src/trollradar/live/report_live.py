"""Grade the live run the way the October 2026 backtest was graded, and set a new cut-off on it.

Only edits whose 48-hour check is over are graded. An edit undone ten minutes ago is still
waiting: grading it now would count early undos before the edits that will stand, and make the
live run look worse than it is.
"""

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from trollradar.facts import FACTS_DIR, record
from trollradar.live.config import LiveConfig
from trollradar.live.store import (
    SETTLE_HORIZON,
    InMemoryPredictionStore,
    PostgresStore,
    PredictionStore,
)
from trollradar.metrics import (
    calibration,
    cutoff_for_recall,
    gain_interval,
    pr_auc,
    precision_and_recall,
)
from trollradar.training.rival import MODEL as RIVAL_MODEL
from trollradar.web.queries import _memory_rows

COMMAND = "uv run python -m trollradar.live.report_live"
BACKTEST_PR_AUC = "PR-AUC on all of them, us"
GRADED = "Graded edits (48-hour check over)"
NOT_YET = "none yet"
MIN_BAND_EDITS = 10

_ROWS = (
    "SELECT p.rev_id, p.page_id, p.edit_at, p.predicted_at, p.risk, o.settled_at, o.junk, "
    "o.seconds_up, o.undone_by_cluebot, o.undo_stood, r.risk AS rival_risk "
    "FROM predictions p LEFT JOIN outcomes o ON o.rev_id = p.rev_id "
    "LEFT JOIN rival_predictions r ON r.rev_id = p.rev_id AND r.model_name = %(rival_model)s"
)


def _rows(store: PredictionStore) -> list[dict]:
    """Every prediction with its outcome and rival score, oldest first."""
    if isinstance(store, InMemoryPredictionStore):
        rows = _memory_rows(store)
    else:
        rows = store._all(_ROWS, {"rival_model": RIVAL_MODEL})  # type: ignore[attr-defined]
    return sorted(rows, key=lambda row: (row["edit_at"], row["rev_id"]))


def _utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")


def _has_both_classes(junk: np.ndarray) -> bool:
    return bool(junk.any() and not junk.all())


def _backtest_pr_auc(facts_dir: Path) -> float | None:
    try:
        recorded = json.loads((facts_dir / "m1-backtest.json").read_text())
    except FileNotFoundError:
        return None
    values = {fact["what"]: fact["value"] for fact in recorded["facts"]}
    return float(values[BACKTEST_PR_AUC]) if BACKTEST_PR_AUC in values else None


def _window(rows: list[dict]) -> list[tuple[str, object]]:
    if not rows:
        first = last = lag = NOT_YET
        days = 0.0
    else:
        first, last = _utc(rows[0]["edit_at"]), _utc(rows[-1]["edit_at"])
        days = (rows[-1]["edit_at"] - rows[0]["edit_at"]) / (24 * 3600)
        lag = f"{statistics.median(row['predicted_at'] - row['edit_at'] for row in rows):.1f}"
    return [
        ("First live edit scored", first),
        ("Last live edit scored", last),
        ("Live run length, days", f"{days:.1f}"),
        ("New-user edits scored live", f"{len(rows):,}"),
        ("Typical seconds from save to score", lag),
    ]


def _at_cutoff(name: str, junk: np.ndarray, flagged: np.ndarray) -> list[tuple[str, object]]:
    precision, recall = precision_and_recall(junk, flagged)
    return [
        (f"At {name}: flags that were right", f"{precision:.1%}" if flagged.any() else "no flags"),
        (f"At {name}: junk caught", f"{recall:.1%}"),
        (f"At {name}: false alarms", f"{int(np.sum(flagged & ~junk)):,}"),
    ]


def _minutes_up(graded: list[dict], hits: np.ndarray) -> list[tuple[str, object]]:
    up = np.array(
        [
            row["seconds_up"] / 60
            for row, hit in zip(graded, hits, strict=True)
            if hit and row["seconds_up"] is not None
        ]
    )
    if not up.size:
        return [("Flagged junk: typical minutes it stayed up", "no flagged junk")]
    return [
        ("Flagged junk: typical minutes it stayed up", f"{np.median(up):.1f}"),
        ("Flagged junk that stayed up more than 10 minutes", f"{(up > 10).mean():.1%}"),
        ("Flagged junk that stayed up more than 1 hour", f"{(up > 60).mean():.1%}"),
    ]


def _calibration(junk: np.ndarray, ours: np.ndarray) -> list[tuple[str, object]]:
    bands = calibration(junk, ours)
    facts: list[tuple[str, object]] = [
        (f"Predicted {predicted:.0%} risk ({edits:,} edits): were junk", f"{actual:.0%}")
        for edits, predicted, actual in bands
        if edits >= MIN_BAND_EDITS
    ]
    if hidden := sum(edits for edits, _, _ in bands if edits < MIN_BAND_EDITS):
        facts.append(
            (
                f"Edits in risk bands with fewer than {MIN_BAND_EDITS} edits, not shown",
                f"{hidden:,}",
            )
        )
    return facts


def _against_cluebot(
    graded: list[dict], junk: np.ndarray, ours: np.ndarray
) -> list[tuple[str, object]]:
    """Same rule as the backtest: a flag is right if the edit was junk and the undo stood."""
    stood = np.array([row["undo_stood"] is True for row in graded], dtype=bool)
    bot = junk & np.array([bool(row["undone_by_cluebot"]) for row in graded], dtype=bool)
    right = junk & stood
    facts: list[tuple[str, object]] = [("Graded junk undone by ClueBot NG", f"{bot.sum():,}")]
    if bot.any():
        top = np.zeros(len(graded), dtype=bool)
        top[np.argsort(-ours, kind="stable")[: bot.sum()]] = True
        facts += [
            ("ClueBot NG flags that were right", f"{right[bot].mean():.1%}"),
            ("Our flags that were right, at the same number of flags", f"{right[top].mean():.1%}"),
        ]
    if right.any():
        facts.append(
            ("Share of all junk ClueBot NG undid", f"{(bot & right).sum() / right.sum():.1%}")
        )
    facts.append(("Junk later put back by an experienced editor", f"{1 - stood[junk].mean():.1%}"))
    return facts


def _accuracy(graded: list[dict], flag_cutoff: float, facts_dir: Path) -> list[tuple[str, object]]:
    junk = np.array([bool(row["junk"]) for row in graded], dtype=bool)
    ours = np.array([float(row["risk"]) for row in graded])
    live = pr_auc(junk, ours)
    facts: list[tuple[str, object]] = [("Live PR-AUC, us", f"{live:.3f}")]
    backtest = _backtest_pr_auc(facts_dir)
    if backtest is not None:
        gap = round(round(live, 3) - backtest, 3) + 0.0
        facts += [
            ("October 2026 backtest PR-AUC, us", f"{backtest:.3f}"),
            ("Live gap vs October 2026 backtest PR-AUC", f"{gap:+.3f}"),
        ]
    flagged = ours >= flag_cutoff
    live_cutoff = cutoff_for_recall(junk, ours, 0.5)
    return [
        *facts,
        ("Frozen cut-off, set on September to catch half the junk", f"{flag_cutoff:.3f}"),
        *_at_cutoff("the frozen cut-off", junk, flagged),
        ("Live cut-off that catches half the graded junk", f"{live_cutoff:.3f}"),
        *_at_cutoff("the live cut-off", junk, ours >= live_cutoff),
        *_minutes_up(graded, junk & flagged),
        *_calibration(junk, ours),
        *_against_cluebot(graded, junk, ours),
    ]


def _lead_interval(
    junk: np.ndarray, ours: np.ndarray, theirs: np.ndarray, pages: np.ndarray, rounds: int
) -> str:
    if len(np.unique(pages)) < 2:
        return "needs edits on 2 or more pages"
    # A resample can pick only pages without junk; its PR-AUC is then undefined (0/0).
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = gain_interval(junk, ours, theirs, pages, rounds=rounds)
    if not (np.isfinite(low) and np.isfinite(high)):
        return "too few pages with junk to resample"
    return f"{low:+.3f} to {high:+.3f}"


def _against_wikipedia_ai(paired: list[dict], rounds: int) -> list[tuple[str, object]]:
    facts: list[tuple[str, object]] = [
        ("Graded edits scored by both us and Wikipedia's AI", f"{len(paired):,}")
    ]
    junk = np.array([bool(row["junk"]) for row in paired], dtype=bool)
    if not _has_both_classes(junk):
        return facts
    ours = np.array([float(row["risk"]) for row in paired])
    theirs = np.array([float(row["rival_risk"]) for row in paired])
    pages = np.array([row["page_id"] for row in paired])
    scores = pr_auc(junk, ours), pr_auc(junk, theirs)
    right, false_alarms = [], []
    for risk in (ours, theirs):
        flagged = risk >= cutoff_for_recall(junk, risk, 0.5)
        right.append(precision_and_recall(junk, flagged)[0])
        false_alarms.append(int(np.sum(flagged & ~junk)))
    return [
        *facts,
        ("Live PR-AUC on them, us vs Wikipedia's AI", "{:.3f} vs {:.3f}".format(*scores)),
        ("Live lead in PR-AUC", f"{scores[0] - scores[1]:+.3f}"),
        ("95% interval of our live lead", _lead_interval(junk, ours, theirs, pages, rounds)),
        (
            "Flags that were right when catching 50% of junk, us vs Wikipedia's AI",
            f"{right[0]:.1%} vs {right[1]:.1%}",
        ),
        (
            "False alarms when catching 50% of junk, us vs Wikipedia's AI",
            f"{false_alarms[0]:,} vs {false_alarms[1]:,}",
        ),
    ]


def evaluate_live(
    store: PredictionStore,
    *,
    flag_cutoff: float = 0.381,
    now: float | None = None,
    facts_dir: Path = FACTS_DIR,
    bootstrap_rounds: int = 1000,
) -> list[tuple[str, object]]:
    """Facts about the live run. An edit is graded only once its 48-hour check is over and its
    outcome is stored; accuracy needs both junk and kept edits among the graded ones."""
    if bootstrap_rounds < 1:
        raise ValueError(f"bootstrap_rounds must be at least 1, got {bootstrap_rounds}")
    rows = _rows(store)
    edited_before = (time.time() if now is None else float(now)) - SETTLE_HORIZON
    graded = [
        row for row in rows if row["edit_at"] <= edited_before and row["settled_at"] is not None
    ]
    awaiting = sum(row["edit_at"] > edited_before for row in rows)
    junk = np.array([bool(row["junk"]) for row in graded], dtype=bool)

    facts = [
        *_window(rows),
        (GRADED, f"{len(graded):,}"),
        ("Share of graded edits that were junk", f"{junk.mean():.3f}" if graded else NOT_YET),
        ("Edits still awaiting their 48-hour check", f"{awaiting:,}"),
        ("Edits past 48 hours but not yet settled", f"{len(rows) - len(graded) - awaiting:,}"),
    ]
    if _has_both_classes(junk):
        facts += _accuracy(graded, flag_cutoff, facts_dir)
    else:
        facts.append(("Live accuracy", "waits for both junk and kept edits among graded edits"))
    paired = [row for row in graded if row["rival_risk"] is not None]
    return facts + _against_wikipedia_ai(paired, bootstrap_rounds)


def main() -> None:
    config = LiveConfig.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-section", default="m4-live")
    parser.add_argument("--no-record", action="store_true", help="print only")
    parser.add_argument(
        "--min-settled", type=int, default=1, help="graded edits needed before recording"
    )
    parser.add_argument("--cutoff", type=float, default=config.flag_cutoff)
    parser.add_argument("--bootstrap-rounds", type=int, default=1000)
    args = parser.parse_args()

    with PostgresStore(config.postgres_dsn) as store:
        facts = evaluate_live(
            store, flag_cutoff=args.cutoff, bootstrap_rounds=args.bootstrap_rounds
        )
    for what, value in facts:
        print(f"{what}: {value}")
    if args.no_record:
        return
    graded = int(str(dict(facts)[GRADED]).replace(",", ""))
    if graded < args.min_settled:
        raise SystemExit(
            f"not recorded: {graded} graded edits, --min-settled is {args.min_settled}"
        )
    print(f"wrote {record(args.output_section, COMMAND, facts)}")


if __name__ == "__main__":
    main()
