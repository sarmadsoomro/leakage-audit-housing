"""Shared helpers: geographic distance, column lookup, power analysis, bootstrap CIs.

Reads nothing; writes nothing.
"""

from math import radians, sin, cos, sqrt, atan2

import numpy as np

from .config import SEED, N_SPLITS


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Coordinates in decimal degrees.

    Returns
    -------
    float
        Distance in kilometres (Earth radius 6371 km).
    """
    R = 6371.0
    la1, lo1, la2, lo2 = map(
        radians, [lat1, lon1, lat2, lon2])
    a = (sin((la2 - la1) / 2) ** 2
         + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2)
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def find_col(df, opts):
    """Return the first candidate column name present in a frame.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to search.
    opts : sequence of str
        Candidate names, in order of preference.

    Returns
    -------
    str or None
        The first name in ``opts`` that is a column of ``df``, else ``None``.
    """
    for o in opts:
        if o in df.columns:
            return o
    return None


def power_analysis():
    """Minimum detectable standardised paired effect for N_SPLITS folds.

    Uses the paired t-test approximation (t_{0.975, k-1} + t_{0.80, k-1}) / sqrt(k)
    for a two-sided alpha of 0.05 and power 0.80.

    Returns
    -------
    float
        Minimum detectable d_z, rounded to 4 decimals.
    """
    from scipy.stats import t as T
    n = N_SPLITS
    df = n - 1
    ta = T.ppf(0.975, df)
    tb = T.ppf(0.80, df)
    return round((ta + tb) / np.sqrt(n), 4)


def bootstrap_ci_indep(a, b, n_boot=2000):
    """95% percentile bootstrap CI on mean(a) - mean(b), resampling each set independently.

    Used for fold scores with no row correspondence (random-CV versus
    expanding-window folds), where a paired bootstrap would be invalid.

    Parameters
    ----------
    a, b : array_like
        The two sets of scores.
    n_boot : int, optional
        Number of bootstrap resamples (default 2000), seeded with ``SEED``.

    Returns
    -------
    tuple of float
        (lower, upper) bounds, each rounded to 4 decimals.
    """
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(a), np.asarray(b)
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
            for _ in range(n_boot)]
    return (round(float(np.percentile(boot, 2.5)), 4),
            round(float(np.percentile(boot, 97.5)), 4))


def bootstrap_ci(diffs, n_boot=2000):
    """95% percentile bootstrap CI on the mean of paired differences.

    Percentile bootstrap (not BCa) over ``n_boot`` resamples of the input,
    seeded with ``SEED`` through NumPy's global generator.

    Parameters
    ----------
    diffs : array_like
        Paired differences.
    n_boot : int, optional
        Number of bootstrap resamples (default 2000).

    Returns
    -------
    tuple of float
        (lower, upper) bounds, each rounded to 4 decimals.
    """
    np.random.seed(SEED)
    boot = [
        np.mean(np.random.choice(
            diffs, size=len(diffs), replace=True))
        for _ in range(n_boot)
    ]
    return (round(float(np.percentile(boot, 2.5)), 4),
            round(float(np.percentile(boot, 97.5)), 4))
