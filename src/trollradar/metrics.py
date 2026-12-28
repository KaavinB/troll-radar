"""Scores used for both the backtest and the live run."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def pr_auc(junk: np.ndarray, risk: np.ndarray, weight: np.ndarray | None = None) -> float:
    return float(average_precision_score(junk, risk, sample_weight=weight))


def cutoff_for_recall(junk: np.ndarray, risk: np.ndarray, recall: float) -> float:
    """The highest cut-off that still catches this share of the junk."""
    _, caught, cutoffs = precision_recall_curve(junk, risk)
    return float(cutoffs[np.flatnonzero(caught[:-1] >= recall)[-1]])


def precision_and_recall(junk: np.ndarray, flagged: np.ndarray) -> tuple[float, float]:
    right = float(np.sum(junk & flagged))
    precision = right / flagged.sum() if flagged.any() else float("nan")
    return precision, right / junk.sum()


def gain_interval(
    junk: np.ndarray,
    ours: np.ndarray,
    theirs: np.ndarray,
    pages: np.ndarray,
    rounds: int = 1000,
) -> tuple[float, float]:
    """95% interval for our PR-AUC minus theirs.

    Resamples whole pages, because edits to one page during one fight are not independent.
    """
    rng = np.random.default_rng(0)
    names, page = np.unique(pages, return_inverse=True)
    gains = []
    for _ in range(rounds):
        times_picked = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weight = times_picked[page]
        gains.append(pr_auc(junk, ours, weight) - pr_auc(junk, theirs, weight))
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def calibration(junk: np.ndarray, risk: np.ndarray, bins: int = 10) -> list[tuple]:
    """(edits, average predicted risk, share that was junk) for each equal-width risk band."""
    band = np.minimum((risk * bins).astype(int), bins - 1)
    return [
        (int(here.sum()), float(risk[here].mean()), float(junk[here].mean()))
        for here in (band == b for b in range(bins))
        if here.any()
    ]
