import numpy as np
import pytest

from trollradar import metrics

JUNK = np.array([True, True, False, True, False, False])
RISK = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])


@pytest.mark.parametrize(("recall", "cutoff"), [(0.5, 0.8), (1.0, 0.6)])
def test_cutoff_is_the_strictest_one_that_catches_enough(recall, cutoff):
    assert metrics.cutoff_for_recall(JUNK, RISK, recall) == cutoff


def test_precision_and_recall():
    precision, recall = metrics.precision_and_recall(JUNK, RISK >= 0.6)

    assert precision == 3 / 4
    assert recall == 1


def test_gain_interval_is_above_zero_only_for_a_better_ranking():
    rng = np.random.default_rng(1)
    junk = rng.random(3000) < 0.2
    pages = rng.integers(0, 800, 3000)
    good = junk + rng.normal(0, 0.5, 3000)
    poor = junk + rng.normal(0, 1.5, 3000)

    better = metrics.gain_interval(junk, good, poor, pages, rounds=100)
    equal = metrics.gain_interval(junk, good, good, pages, rounds=100)

    assert better[0] > 0
    assert equal == (0, 0)


def test_gain_interval_treats_a_page_as_one_unit():
    """Copying every edit on a page adds no information, so the interval must not shrink."""
    rng = np.random.default_rng(2)
    junk = rng.random(300) < 0.3
    ours, theirs = junk + rng.normal(0, 1, 300), junk + rng.normal(0, 1, 300)
    pages = np.arange(300)

    once = metrics.gain_interval(junk, ours, theirs, pages, rounds=200)
    copied = metrics.gain_interval(*(np.repeat(a, 5) for a in (junk, ours, theirs, pages)), 200)

    assert copied == pytest.approx(once)


def test_calibration_compares_predicted_with_actual_share():
    risk = np.array([0.05, 0.05, 0.95, 1.0])
    junk = np.array([False, True, True, True])

    assert metrics.calibration(junk, risk) == [(2, 0.05, 0.5), (2, pytest.approx(0.975), 1.0)]
