"""Statistical tests for paired cross-validation comparisons.

The main tools are the corrected resampled t-test of Nadeau & Bengio (2003),
which inflates the variance of the mean fold difference by (1/k + n_test/n_train)
to account for overlapping training sets (degrees of freedom k - 1, as in
Bouckaert & Frank 2004), and the two one-sided tests (TOST) procedure for
equivalence (Schuirmann 1987; Lakens 2017) with the same corrected standard
error. Reads nothing; writes nothing.
"""

import numpy as np
from scipy import stats


def nadeau_bengio_ttest(scores1, scores2, n_train, n_test):
    """Corrected resampled paired t-test (Nadeau & Bengio 2003).

    Parameters
    ----------
    scores1, scores2 : array_like
        Per-fold scores of the two compared arms, same folds and order.
    n_train, n_test : int
        Training and test set sizes used in the variance correction.

    Returns
    -------
    tuple of float
        (t, two-sided p) with k - 1 degrees of freedom, rounded to 4 decimals;
        (0.0, 1.0) when the corrected variance is zero.
    """
    diff = np.array(scores1) - np.array(scores2)
    k = len(diff)
    mean_d = np.mean(diff)
    var_d = np.var(diff, ddof=1)
    correction = (1 / k) + (n_test / n_train)
    corrected = correction * var_d
    if corrected <= 0:
        return 0.0, 1.0
    t_stat = mean_d / np.sqrt(corrected)
    p_val = 2 * stats.t.sf(np.abs(t_stat), k - 1)
    return round(float(t_stat), 4), round(float(p_val), 4)


def model_comparison_tests(cv_gb, cv_rf, cv_ann):
    """Uncorrected paired t-tests between model families on the same CV folds.

    Parameters
    ----------
    cv_gb, cv_rf, cv_ann : array_like
        Per-fold R^2 of Gradient Boosting, Random Forest and the ANN.

    Returns
    -------
    dict
        Keys ``"gb_vs_ann"``, ``"rf_vs_ann"``, ``"gb_vs_rf"``, each a
        (t, p) tuple rounded to 4 decimals (``scipy.stats.ttest_rel``).
    """
    t_gb_ann, p_gb_ann = stats.ttest_rel(cv_gb, cv_ann)
    t_rf_ann, p_rf_ann = stats.ttest_rel(cv_rf, cv_ann)
    t_gb_rf, p_gb_rf = stats.ttest_rel(cv_gb, cv_rf)
    return {
        "gb_vs_ann": (round(float(t_gb_ann), 4), round(float(p_gb_ann), 4)),
        "rf_vs_ann": (round(float(t_rf_ann), 4), round(float(p_rf_ann), 4)),
        "gb_vs_rf":  (round(float(t_gb_rf), 4), round(float(p_gb_rf), 4)),
    }


def variance_tests(melb_seeds, kc_seeds, ames_seeds):
    """Levene and Bartlett tests for equal ANN seed variance across datasets.

    Parameters
    ----------
    melb_seeds, kc_seeds, ames_seeds : array_like
        Per-seed ANN test R^2 for Melbourne, King County and Ames.

    Returns
    -------
    dict
        ``"levene"`` and ``"bartlett"``: (statistic, p) over the three
        datasets; ``"melb_vs_ames"`` and ``"kc_vs_ames"``: pairwise Levene p.
    """
    from scipy.stats import levene, bartlett

    stat_l, p_l = levene(melb_seeds, kc_seeds, ames_seeds)
    stat_b, p_b = bartlett(melb_seeds, kc_seeds, ames_seeds)
    stat_ma, p_ma = levene(melb_seeds, ames_seeds)
    stat_ka, p_ka = levene(kc_seeds, ames_seeds)
    return {
        "levene":     (round(float(stat_l), 4), round(float(p_l), 6)),
        "bartlett":   (round(float(stat_b), 4), round(float(p_b), 6)),
        "melb_vs_ames": round(float(p_ma), 6),
        "kc_vs_ames":   round(float(p_ka), 6),
    }


def equivalence_test_tost(diffs, delta, equiv_bound=0.01, n_train=None, n_test=None):
    """TOST equivalence test on paired per-fold differences.

    Two one-sided tests (Schuirmann 1987; Lakens 2017) of
    H0_lower: delta <= -equiv_bound and H0_upper: delta >= +equiv_bound;
    equivalence is declared when both are rejected (p_tost < 0.05). The
    standard error uses the Nadeau & Bengio (2003) correction for
    overlapping CV training sets (same formula as ``nadeau_bengio_ttest``).

    Parameters
    ----------
    diffs : array_like
        Per-fold differences (leaky arm minus leakage-free arm, same fold).
    delta : float
        Observed mean difference; pass ``np.mean(diffs)``.
    equiv_bound : float, optional
        Equivalence bound (default 0.01).
    n_train, n_test : int
        Per-fold training and test set sizes for the correction.

    Returns
    -------
    dict
        ``delta``, ``se``, ``p_lower``, ``p_upper``, ``p_tost`` (rounded to
        4 decimals) and ``is_equivalent`` (bool).

    Raises
    ------
    ValueError
        If ``n_train`` or ``n_test`` is missing.
    """
    if n_train is None or n_test is None:
        raise ValueError("n_train and n_test are required for the Nadeau-Bengio correction")
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    var_d = np.var(diffs, ddof=1)
    correction = (1 / n) + (n_test / n_train)
    se = float(np.sqrt(correction * var_d))
    t_lower = (delta - (-equiv_bound)) / se
    p_lower = 1 - stats.t.cdf(t_lower, df=n - 1)
    t_upper = (delta - equiv_bound) / se
    p_upper = stats.t.cdf(t_upper, df=n - 1)
    p_tost = max(p_lower, p_upper)
    return {
        "delta":        round(float(delta), 4),
        "se":           round(float(se), 4),
        "p_lower":      round(float(p_lower), 4),
        "p_upper":      round(float(p_upper), 4),
        "p_tost":       round(float(p_tost), 4),
        "is_equivalent": p_tost < 0.05,
    }


def tost_sensitivity_sweep(diffs, delta, bounds=(0.005, 0.01, 0.015), n_train=None, n_test=None):
    """TOST equivalence at several bounds (see ``equivalence_test_tost``).

    The paper's primary bound is 0.01 R^2; the sweep shows how the verdict
    moves at a tighter (0.005) and a looser (0.015) bound.

    Parameters
    ----------
    diffs, delta, n_train, n_test
        As ``equivalence_test_tost``.
    bounds : tuple of float, optional
        Equivalence bounds (default (0.005, 0.01, 0.015)).

    Returns
    -------
    dict
        ``equivalence_test_tost`` result keyed by bound.
    """
    return {
        b: equivalence_test_tost(diffs, delta, equiv_bound=b, n_train=n_train, n_test=n_test)
        for b in bounds
    }


def bootstrap_ratio_test(prep_delta, temp_delta, n_boot=5000):
    """Ratio of temporal to preprocessing leakage magnitude (descriptive, no resampling).

    Parameters
    ----------
    prep_delta : float
        Absolute preprocessing-leakage |Delta R^2|.
    temp_delta : float
        Absolute temporal-leakage |Delta R^2|.
    n_boot : int, optional
        Unused; kept so existing calls keep working.

    Returns
    -------
    dict
        ``prep_delta``, ``temp_delta``, ``ratio`` (inf when ``prep_delta``
        is 0) and ``temporal_greater``.
    """
    return {
        "prep_delta":      round(float(prep_delta), 4),
        "temp_delta":      round(float(temp_delta), 4),
        "ratio":           round(float(temp_delta / prep_delta), 1) if prep_delta > 0 else float('inf'),
        "temporal_greater": temp_delta > prep_delta,
    }


def nb_corrected_summary(diffs, n_train, n_test, bounds=(0.005, 0.01, 0.015)):
    """Corrected t-test, confidence intervals and TOST from one corrected SE.

    One Nadeau & Bengio (2003) standard error, with k - 1 degrees of freedom
    (Bouckaert & Frank 2004), drives the two-sided test, the 90% and 95%
    t intervals and the TOST at each bound (Schuirmann 1987; Lakens 2017), so
    significance and equivalence use one framework. A 90% interval inside
    +/-b is equivalent to TOST equivalence at alpha 0.05.

    Parameters
    ----------
    diffs : array_like
        Per-fold differences (leaky minus leakage-free).
    n_train, n_test : float
        Training and test sizes in the correction ratio n_test / n_train.
        Callers in this package pass different conventions (exactly 1/9, or
        fold sizes); the README lists them.
    bounds : tuple of float, optional
        TOST bounds (default (0.005, 0.01, 0.015)).

    Returns
    -------
    dict
        Unrounded ``delta``, ``se``, ``df``, ``t_nb``, ``p_nb``, ``ci90_lo``,
        ``ci90_hi``, ``ci95_lo``, ``ci95_hi`` and ``tost`` (per bound:
        ``t_lower``, ``t_upper``, ``p_tost``, ``equivalent``). With zero
        variance, t = 0, p = 1 and equivalence is |delta| < bound.
    """
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    df = k - 1
    mean = float(d.mean())
    se = float(np.sqrt(((1 / k) + (n_test / n_train)) * np.var(d, ddof=1)))
    if se <= 0:  # identical fold differences: mirror nadeau_bengio_ttest (t=0, p=1)
        out = {"delta": mean, "se": 0.0, "df": df, "t_nb": 0.0, "p_nb": 1.0,
               "ci90_lo": mean, "ci90_hi": mean, "ci95_lo": mean, "ci95_hi": mean, "tost": {}}
        for b in bounds:
            eq = abs(mean) < b
            out["tost"][b] = {"t_lower": np.inf, "t_upper": -np.inf, "p_tost": 0.0 if eq else 1.0, "equivalent": eq}
        return out
    t = mean / se
    out = {
        "delta": mean, "se": se, "df": df, "t_nb": t,
        "p_nb": float(2 * stats.t.sf(abs(t), df)),
        "ci90_lo": mean - stats.t.ppf(0.95, df) * se,
        "ci90_hi": mean + stats.t.ppf(0.95, df) * se,
        "ci95_lo": mean - stats.t.ppf(0.975, df) * se,
        "ci95_hi": mean + stats.t.ppf(0.975, df) * se,
        "tost": {},
    }
    for b in bounds:
        t_lo, t_up = (mean + b) / se, (mean - b) / se
        p_lo, p_up = float(stats.t.sf(t_lo, df)), float(stats.t.cdf(t_up, df))
        out["tost"][b] = {"t_lower": t_lo, "t_upper": t_up,
                          "p_tost": max(p_lo, p_up),
                          "equivalent": max(p_lo, p_up) < 0.05}
    return out
