"""Additional leakage mechanisms: derived-variable aggregates and feature selection.

Each arm shares one function with a ``leaky`` flag rather than two near-duplicate
implementations, so the leaky and clean paths stay structurally identical except
for which rows they fit on.

Uses the same N_SPLITS-fold paired CV as the main preprocessing-leakage
experiment: ΔR² is the mean paired fold difference (leaky − clean) and p the
uncorrected paired t-test on the same folds (the corrected test is computed
from the persisted folds by ``secondary_corrected_inference.py``). Each arm is
self-contained: its own "clean" (train-only-fit) variant is the baseline, not
the main experiment's leakage-free baseline, so ΔR² values from these arms
are not directly comparable to the target-encoding/KNN arm's ΔR², nor to each
other. Reads nothing from disk; called by ``run_main_experiment.py`` and
``run_arms_3_4.py``.
"""

import numpy as np
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression

from .config import SEED, N_SPLITS, AGG_COL, K_FEATURES
from .transforms import lf_transforms
from .models import ann_cv_fold


def fit_neighbourhood_aggregate(df, group_col, target_col, train_mask, leaky):
    """Fit a group-level mean of one column (Arm 3: derived-variable leakage).

    Parameters
    ----------
    df : pandas.DataFrame
        Rows to fit on.
    group_col : str
        Grouping column (e.g. suburb).
    target_col : str
        Column averaged within each group.
    train_mask : array_like of bool or None
        Training rows; ignored when ``leaky`` is True.
    leaky : bool
        True fits on every row of ``df``; False on ``train_mask`` rows only.

    Returns
    -------
    mapping : pandas.Series
        Group -> mean of ``target_col``.
    global_mean : float
        Mean of ``target_col`` over the fit rows (fallback for unseen groups).
    """
    fit_rows = df if leaky else df[train_mask]
    mapping = fit_rows.groupby(group_col)[target_col].mean()
    global_mean = float(fit_rows[target_col].mean())
    return mapping, global_mean


def apply_neighbourhood_aggregate(df, group_col, mapping, global_mean):
    """Map each row's group to its fitted aggregate.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows to transform.
    group_col : str
        Grouping column.
    mapping : pandas.Series
        Group -> aggregate, from ``fit_neighbourhood_aggregate``.
    global_mean : float
        Value for groups absent from ``mapping``.

    Returns
    -------
    pandas.Series
        The aggregate feature, aligned with ``df``.
    """
    return df[group_col].map(mapping).fillna(global_mean)


def fit_feature_selector(X, y, k, train_mask, leaky):
    """Fit ``SelectKBest(f_regression)`` (Arm 4: feature-selection leakage).

    Parameters
    ----------
    X : array_like
        Feature matrix.
    y : array_like
        Targets.
    k : int
        Number of features to keep.
    train_mask : array_like of bool
        Training rows; ignored when ``leaky`` is True.
    leaky : bool
        True fits on every row; False on ``train_mask`` rows only.

    Returns
    -------
    numpy.ndarray of bool
        Support mask over the columns of ``X``.
    """
    Xf, yf = (X, y) if leaky else (X[train_mask], y[train_mask])
    selector = SelectKBest(f_regression, k=k)
    selector.fit(Xf, yf)
    return selector.get_support()


def _cv_one_arm(Xf, Xv, yf, yv, build_fn, vl_lim):
    """3-seed ANN + GB + RF on one already fully-transformed fold's
    (Xf, Xv, yf, yv). Shared by both arms of ``_cv_paired`` so the model
    fitting itself is byte-identical between clean and leaky — only the
    ``build_fold`` callback that produced Xf/Xv differs."""
    ann_r2 = ann_cv_fold(Xf, yf, Xv, yv, build_fn, vl_lim)
    gbf = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=5, subsample=0.8, random_state=SEED)
    gbf.fit(Xf, yf)
    gb_r2 = r2_score(yv, gbf.predict(Xv))
    rff = RandomForestRegressor(
        n_estimators=300, min_samples_split=5,
        min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rff.fit(Xf, yf)
    rf_r2 = r2_score(yv, rff.predict(Xv))
    return ann_r2, gb_r2, rf_r2


def _cv_paired(df_nd, build_fold, build_fn, vl_lim):
    """N_SPLITS-fold paired CV, GB/RF/3-seed-ANN per fold.

    ``build_fold`` (arm-specific — see ``_build_fold_arm3``/
    ``_build_fold_arm4``) is called once per fold for each arm and is
    responsible for the whole transform, fit strictly on that fold's own
    train rows for the clean arm.

    Args:
        df_nd: Raw dataframe (post-non-domestic filtering), incl. ``Price``.
        build_fold: ``(Xf_r, Xv_r, yf, yv, leaky) -> (Xf, Xv)`` — arm-
            specific raw-row-in, fully-transformed-matrix-out builder.
        build_fn, vl_lim: ANN builder and convergence threshold.

    Returns:
        ((cv_ann_c, cv_gb_c, cv_rf_c), (cv_ann_k, cv_gb_k, cv_rf_k))
    """
    X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
    y = df_nd["Price"].values.astype(float)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cv_ann_c, cv_gb_c, cv_rf_c = [], [], []
    cv_ann_k, cv_gb_k, cv_rf_k = [], [], []
    for tri, vai in kf.split(X):
        Xf_r, Xv_r = X.iloc[tri].copy(), X.iloc[vai].copy()
        yf, yv = y[tri], y[vai]

        Xf_c, Xv_c = build_fold(Xf_r, Xv_r, yf, yv, leaky=False)
        ann_c, gb_c, rf_c = _cv_one_arm(Xf_c, Xv_c, yf, yv, build_fn, vl_lim)
        cv_ann_c.append(ann_c); cv_gb_c.append(gb_c); cv_rf_c.append(rf_c)

        Xf_k, Xv_k = build_fold(Xf_r, Xv_r, yf, yv, leaky=True)
        ann_k, gb_k, rf_k = _cv_one_arm(Xf_k, Xv_k, yf, yv, build_fn, vl_lim)
        cv_ann_k.append(ann_k); cv_gb_k.append(gb_k); cv_rf_k.append(rf_k)

    return (cv_ann_c, cv_gb_c, cv_rf_c), (cv_ann_k, cv_gb_k, cv_rf_k)


def _build_fold_arm3(group_col, agg_col, enc_cols):
    """Arm 3 ``build_fold`` factory. The leaky mapping is fit once, on the
    whole dataset (unchanged across folds by construction — see note
    below), before any fold loop runs; the clean mapping is fit fresh
    inside every fold, from that fold's train rows only.

    Note: for K-fold CV, a given fold's train ∪ test rows always equal the
    *entire* dataset (KFold partitions all rows into exactly one of the two
    roles per fold) — so "fit on all rows, once" and "fit on this fold's
    train∪test rows, every fold" give the identical leaky mapping. Doing it
    once outside the loop is the same computation, just not repeated
    10 times for no reason.
    """
    def _make(df_nd):
        X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
        leaky_mapping, leaky_gm = fit_neighbourhood_aggregate(
            X, group_col, agg_col, train_mask=None, leaky=True)
        feat_name = f"{group_col}_avg_{agg_col}"

        def build_fold(Xf_r, Xv_r, yf, yv, leaky):
            if leaky:
                mapping, gm = leaky_mapping, leaky_gm
            else:
                # Fit "on all rows of the frame passed in" (leaky=True to
                # the underlying helper) where the frame IS this fold's
                # train-only rows — i.e. the clean, train-only-fit mapping
                # for this fold.
                mapping, gm = fit_neighbourhood_aggregate(
                    Xf_r, group_col, agg_col, train_mask=None, leaky=True)
            Xf_raw = Xf_r.copy()
            Xf_raw[feat_name] = apply_neighbourhood_aggregate(
                Xf_r, group_col, mapping, gm)
            Xv_raw = Xv_r.copy()
            Xv_raw[feat_name] = apply_neighbourhood_aggregate(
                Xv_r, group_col, mapping, gm)
            Xf, Xv, _ = lf_transforms(Xf_raw, Xv_raw, Xv_raw.copy(), yf, enc_cols)
            return Xf, Xv

        return build_fold
    return _make


def _build_fold_arm4(k, enc_cols):
    """Arm 4 ``build_fold`` factory. Target-encoding/impute/scale is fit
    fold-wise, train-only, IDENTICALLY for both arms (this step was never
    the leak under test here, and keeping it shared satisfies the
    structural-parallelism rule). Only
    ``SelectKBest``'s fit set differs: the clean arm fits on the fold's
    train rows only; the leaky arm fits on train ∪ test (which, as in
    ``_build_fold_arm3``, is the entire dataset for that fold's partition
    — this fold's test rows' own encoded values and targets are visible to
    the selector, which is the leak this arm exists to measure)."""
    def _make(df_nd):
        supports = {False: [], True: []}  # per-fold selections, for agreement

        def build_fold(Xf_r, Xv_r, yf, yv, leaky):
            Xf_e, Xv_e, _ = lf_transforms(
                Xf_r.copy(), Xv_r.copy(), Xv_r.copy(), yf, enc_cols)
            k_eff = min(k, Xf_e.shape[1])
            selector = SelectKBest(f_regression, k=k_eff)
            if leaky:
                selector.fit(np.vstack([Xf_e, Xv_e]), np.concatenate([yf, yv]))
            else:
                selector.fit(Xf_e, yf)
            support = selector.get_support()
            supports[leaky].append(support)
            return Xf_e[:, support], Xv_e[:, support]
        build_fold.supports = supports
        return build_fold
    return _make


def paired_stats(clean, leaky):
    """Mean difference and uncorrected paired t-test for leaky minus clean folds.

    Differences below 1e-12 are floating-point noise (Random Forest sums tree
    predictions in thread order, so identical models differ by ~1e-16) and
    are set to zero first; all-zero differences give an undefined test.

    Parameters
    ----------
    clean, leaky : array_like
        Per-fold scores of the two arms, same folds and order.

    Returns
    -------
    tuple
        (mean difference rounded to 4 decimals, t, p); t and p are rounded to
        4 decimals, or NaN when every difference is zero.
    """
    diff = np.asarray(leaky, float) - np.asarray(clean, float)
    diff[np.abs(diff) < 1e-12] = 0.0
    if not diff.any():
        return round(float(diff.mean()), 4), float("nan"), float("nan")
    t, p = stats.ttest_1samp(diff, 0.0)
    return round(float(diff.mean()), 4), round(float(t), 4), round(float(p), 4)


def _evaluate_clean_vs_leaky(df_nd, build_fold, build_fn, vl_lim):
    """GB/RF/ANN N_SPLITS-fold paired CV for a clean (train-only-fit) vs
    leaky (full-data-fit) arm. Used by both Arm 3 and Arm 4 — the only
    difference between the arms is ``build_fold``. ΔR² and p come from the
    same paired folds; the full-precision fold arrays are returned so the
    caller can persist them."""
    (cv_ann_c, cv_gb_c, cv_rf_c), (cv_ann_k, cv_gb_k, cv_rf_k) = _cv_paired(
        df_nd, build_fold, build_fn, vl_lim)

    out = {}
    for nm, clean_cv, leaky_cv in [
        ("ann", cv_ann_c, cv_ann_k),
        ("gb",  cv_gb_c,  cv_gb_k),
        ("rf",  cv_rf_c,  cv_rf_k),
    ]:
        d, t, p = paired_stats(clean_cv, leaky_cv)
        out["d_" + nm], out["t_" + nm], out["p_" + nm] = d, t, p
        out["cv_" + nm + "_clean"] = [float(x) for x in clean_cv]
        out["cv_" + nm + "_leaky"] = [float(x) for x in leaky_cv]
    return out


def run_derived_variable_arm(df_nd, enc_cols, meta, group_col, agg_col=None):
    """Arm 3: derived-variable leakage, paired 10-fold CV with GB, RF and ANN.

    A group-level aggregate feature (default: mean ``Property_Age`` per group)
    is fit on the full dataset (leaky) or on each fold's training rows (clean).

    Parameters
    ----------
    df_nd : pandas.DataFrame
        Loader output without the date column, including ``Price``.
    enc_cols : list of str
        Columns target-encoded inside each fold.
    meta : dict
        Loader metadata (``name``, ``build_fn``, ``vl_limit``).
    group_col : str
        Grouping column for the aggregate.
    agg_col : str, optional
        Column to average (default ``config.AGG_COL``).

    Returns
    -------
    dict
        Per model (``ann``, ``gb``, ``rf``): ``d_*``, ``t_*``, ``p_*`` and the
        full-precision fold arrays ``cv_*_clean``/``cv_*_leaky``; plus
        ``arm``, ``dataset``, ``group_col``, ``agg_col``.
    """
    agg_col = agg_col or AGG_COL
    build_fold = _build_fold_arm3(group_col, agg_col, enc_cols)(df_nd)
    result = _evaluate_clean_vs_leaky(
        df_nd, build_fold, meta["build_fn"], meta["vl_limit"])
    result["arm"] = "derived_variable"
    result["dataset"] = meta["name"]
    result["group_col"] = group_col
    result["agg_col"] = agg_col
    return result


def run_feature_selection_arm(df_nd, enc_cols, meta, k=None):
    """Arm 4: feature-selection leakage, paired 10-fold CV with GB, RF and ANN.

    ``SelectKBest(f_regression)`` is fit on all rows of the fold's partition
    (leaky) or on the fold's training rows (clean). A near-null result is
    expected at this scale (13-20 features, thousands of rows).

    Parameters
    ----------
    df_nd, enc_cols, meta
        As ``run_derived_variable_arm``.
    k : int, optional
        Features to keep (default ``config.K_FEATURES``, capped at the number
        available).

    Returns
    -------
    dict
        As ``run_derived_variable_arm``, plus ``k_features``,
        ``n_features_available`` and ``same_folds`` (folds where both arms
        selected the same features).
    """
    k = k or K_FEATURES
    X = df_nd.drop(columns=["Price"])
    y = df_nd["Price"].values.astype(float)
    n_features = lf_transforms(X.copy(), X.copy(), X.copy(), y, enc_cols)[0].shape[1]
    k_eff = min(k, n_features)

    build_fold = _build_fold_arm4(k_eff, enc_cols)(df_nd)
    result = _evaluate_clean_vs_leaky(
        df_nd, build_fold, meta["build_fn"], meta["vl_limit"])
    result["arm"] = "feature_selection"
    result["dataset"] = meta["name"]
    result["k_features"] = k_eff
    result["n_features_available"] = n_features
    sup = build_fold.supports
    result["same_folds"] = int(sum(np.array_equal(a, b) for a, b in zip(sup[False], sup[True])))
    return result
