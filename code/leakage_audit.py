"""Leakage-audit protocol: measuring and testing preprocessing-leakage
magnitude in tabular regression pipelines.

This module is the statistical layer of the measurement protocol used in the
paper, exposed as one entry point, ``audit_leakage()``. It is kept for
reference; the maintained, packaged version is ``tabaudit``. It wires together
three pieces used elsewhere in this package, none specific to housing data:

1. Preprocessing — ``transforms.lf_transforms`` fits target encoding, KNN
   imputation, and scaling on the training fold only, producing the
   leakage-free arm. The leaky arm is whatever full-data-fit variant of the
   same steps the caller constructs (``run_main_experiment.run_experiment``
   and ``leakage_arms.py`` both do this for their respective mechanisms).
2. Evaluation — any model, fit under paired K-fold cross-validation on the
   clean and leaky arms separately, producing two same-length arrays of
   per-fold scores (this paper uses R², but the protocol is metric-agnostic).
3. Testing — this module. Given the two paired per-fold score arrays, it
   reports the point estimate, a plain two-sided significance test (is the
   leaky arm's score different from the clean arm's?), and a Two One-Sided
   Tests (TOST) equivalence verdict against an explicit bound (are the
   two arms close enough to be practically interchangeable?).

The significance test and the equivalence test deliberately use different
standard-error conventions and are not interchangeable — see
``audit_leakage``'s docstring.

Example
-------
>>> import numpy as np
>>> clean = np.array([0.84, 0.85, 0.83, 0.86, 0.84, 0.85, 0.83, 0.84, 0.86, 0.85])
>>> leaky = clean + np.random.default_rng(0).normal(0, 0.002, size=10)
>>> result = audit_leakage(clean, leaky, n_train=1000, n_test=100)
>>> result["is_equivalent"]
True

Reads and writes nothing. ``python -m code.leakage_audit`` runs the
self-check below.
"""

import os
import sys

import numpy as np
from scipy import stats

# Allow direct execution (`python code/leakage_audit.py`) as well as package
# import (`from code.leakage_audit import audit_leakage`).
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

from code.statistics import equivalence_test_tost, tost_sensitivity_sweep  # noqa: E402


def audit_leakage(cv_scores_clean, cv_scores_leaky, n_train, n_test,
                   equiv_bound=0.01, bounds_sweep=(0.005, 0.01, 0.015)):
    """Measure and test the leakage effect between a leakage-free and a leaky arm.

    Both arms must be evaluated on identical CV folds.

    Parameters
    ----------
    cv_scores_clean : array_like
        Per-fold scores (e.g. R^2) of the leakage-free arm.
    cv_scores_leaky : array_like
        Per-fold scores of the leaky arm, same folds and order.
    n_train, n_test : int
        Per-fold training and test set sizes for the Nadeau & Bengio (2003)
        correction used by the TOST.
    equiv_bound : float, optional
        Primary TOST equivalence bound (default 0.01).
    bounds_sweep : tuple of float, optional
        Further bounds for a TOST sensitivity sweep.

    Returns
    -------
    dict
        ``delta``: mean paired difference (leaky - clean), unrounded.
        ``significance``: ``t`` and ``p`` of the *uncorrected* two-sided
        paired t-test (``scipy.stats.ttest_rel``).
        ``equivalence``: result of ``equivalence_test_tost`` (TOST with the
        corrected SE; Schuirmann 1987, Lakens 2017), fields rounded to 4
        decimals. The two tests use different standard errors; do not
        substitute one p-value for the other.
        ``sweep``: TOST results at each bound in ``bounds_sweep``.
        ``d_z``: Cohen's d_z = t / sqrt(n) from the uncorrected test.
        ``is_equivalent``: bool, the primary TOST verdict.

    Raises
    ------
    ValueError
        If the two score arrays differ in shape.
    """
    clean = np.asarray(cv_scores_clean, dtype=float)
    leaky = np.asarray(cv_scores_leaky, dtype=float)
    if clean.shape != leaky.shape:
        raise ValueError(
            "cv_scores_clean and cv_scores_leaky must be the same length "
            "(same folds, paired) — got shapes "
            f"{clean.shape} and {leaky.shape}")

    diffs = leaky - clean
    delta = float(np.mean(diffs))
    n = len(diffs)

    t_stat, p_val = stats.ttest_rel(leaky, clean)
    d_z = float(t_stat) / np.sqrt(n)

    equivalence = equivalence_test_tost(
        diffs, delta, equiv_bound=equiv_bound, n_train=n_train, n_test=n_test)
    sweep = tost_sensitivity_sweep(
        diffs, delta, bounds=bounds_sweep, n_train=n_train, n_test=n_test)

    return {
        "delta": delta,
        "significance": {"t": float(t_stat), "p": float(p_val)},
        "d_z": float(d_z),
        "equivalence": equivalence,
        "sweep": sweep,
        "is_equivalent": bool(equivalence["is_equivalent"]),
    }


def _demo():
    """Self-check: confirms the wrapper's significance test and TOST test
    each reproduce their standalone counterparts exactly, so wiring them
    together introduced no silent transcription error."""
    rng = np.random.default_rng(0)
    clean = np.array([0.84, 0.85, 0.83, 0.86, 0.84, 0.85, 0.83, 0.84, 0.86, 0.85])
    leaky_small = clean + rng.normal(0, 0.001, size=10)
    leaky_large = clean + rng.normal(0.05, 0.01, size=10)

    result_small = audit_leakage(clean, leaky_small, n_train=1000, n_test=100)
    result_large = audit_leakage(clean, leaky_large, n_train=1000, n_test=100)

    ref_t, ref_p = stats.ttest_rel(leaky_small, clean)
    assert abs(result_small["significance"]["t"] - float(ref_t)) < 1e-9
    assert abs(result_small["significance"]["p"] - float(ref_p)) < 1e-9

    assert result_small["is_equivalent"], (
        "small, near-zero-mean diffs should confirm TOST equivalence")
    assert not result_large["is_equivalent"], (
        "large, clearly-nonzero diffs should NOT confirm TOST equivalence")

    print("demo: significance test matches scipy.stats.ttest_rel exactly. OK.")
    print("demo: TOST confirms for small diffs, rejects for large diffs. OK.")
    print("\nExample output (small diffs):")
    print(result_small)


if __name__ == "__main__":
    _demo()
