"""Tests for the TOST sensitivity sweep in statistics.py."""
import numpy as np

from code.statistics import tost_sensitivity_sweep


def test_tost_sensitivity_sweep_runs_all_bounds_and_labels_them():
    # Paired per-fold differences (leaky - leakage-free), not raw CV levels:
    # this is what equivalence_test_tost expects.
    diffs = np.array([0.001, 0.003, -0.001, 0.002, 0.004, -0.002, 0.001, 0.003, -0.001, 0.002])
    delta = float(np.mean(diffs))

    result = tost_sensitivity_sweep(
        diffs, delta, bounds=(0.005, 0.01, 0.015), n_train=180, n_test=20)

    assert set(result.keys()) == {0.005, 0.01, 0.015}
    for bound, row in result.items():
        assert row["delta"] == round(delta, 4)
        assert "is_equivalent" in row
    # A tighter bound is strictly harder to satisfy than a looser one for the
    # same delta/SE, so equivalence should never flip from true at the tight
    # bound to false at a looser bound.
    tightest, loosest = result[0.005]["is_equivalent"], result[0.015]["is_equivalent"]
    if tightest:
        assert loosest
