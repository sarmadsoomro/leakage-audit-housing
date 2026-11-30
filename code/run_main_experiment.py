"""Main experiment: models, preprocessing leakage, Arms 3-4 and temporal leakage on all three datasets.

For each dataset: a leakage-free 60/20/20 holdout run of Linear Regression,
Ridge, Decision Tree, the 15-seed ANN, Gradient Boosting and Random Forest;
10-fold CV of the leakage-free arm (preprocessing refit inside each fold);
the leaky arm (target encoding, KNN imputation and scaling fit on the full
dataset) on the same folds; Arms 3 and 4 (``leakage_arms.py``); and a
chronological 60/20/20 split for the temporal comparison.

Reads: data/*.csv.
Writes (code/outputs/): checkpoint_results.csv (after every dataset, so a
partial run survives a crash), checkpoint_predictions.npz,
feature_importance_summary.csv, ann_seed_stability.csv; figures 06-08 to
images/ and code/outputs/figures/.

Usage (from the repository root)::

    python -m code.run_main_experiment

Usage (programmatic)::

    from code.run_main_experiment import run_experiment, run_all_datasets
"""

import json
import os
import numpy as np
import pandas as pd
import keras
from scipy import stats
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from .config import BASE_DIR, SEED, SEEDS, N_SPLITS, OUTPUT_DIR, CHECKPOINT_PATH, GROUP_COL
from .utils import find_col, power_analysis, bootstrap_ci
from .transforms import lf_transforms
from .models import (
    ann_cv_fold, ann_standard, ann_small, train_ann,
    train_ann_with_stability,
)
from .data import load_melb, load_ames, load_kc
from .leakage_arms import run_derived_variable_arm, run_feature_selection_arm


FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance_summary.csv"
ANN_SEED_STABILITY_PATH = OUTPUT_DIR / "ann_seed_stability.csv"


def _lf_feature_names(X_raw, enc_cols):
    """Return feature names after leakage-free target encoding."""
    X_named = X_raw.copy()
    for col in enc_cols:
        if col in X_named.columns:
            X_named[col + "_enc"] = 0.0
            X_named.drop(columns=[col], inplace=True)
    return list(X_named.columns)


def _gb_importance_rows(dataset, fold, feature_names, model):
    return [
        {
            "dataset": dataset,
            "fold": fold,
            "feature": feature,
            "importance": float(importance),
        }
        for feature, importance in zip(feature_names, model.feature_importances_)
    ]


# ------------------------------------------------------------------ #
#  Main experiment runner                                             #
# ------------------------------------------------------------------ #

def _run_main_block(df_nd, enc_cols, meta):
    """Leakage-free baseline: Ridge/DT/ANN/GB/RF holdout run plus N_SPLITS-fold CV.

    Runs as its own process-pool work item (see ``run_all_datasets``) and is
    a prerequisite for ``_run_leaky_block`` and ``_run_temporal_block``,
    which need its R²/CV outputs. The CV block refits target encoding,
    imputation and scaling inside each fold (see the loop below).
    """
    name     = meta["name"]
    build_fn = meta["build_fn"]
    vl_lim   = meta["vl_limit"]
    print("\n" + "="*55)
    print("RUNNING:", name)
    print("="*55)

    # Split 60/20/20
    X = df_nd.drop(columns=["Price"])
    y = df_nd["Price"].values.astype(float)
    Xtr_r,Xtmp,ytr,ytmp = train_test_split(
        X, y, test_size=0.40, random_state=SEED)
    Xva_r,Xte_r,yva,yte = train_test_split(
        Xtmp, ytmp, test_size=0.50,
        random_state=SEED)
    print("  Split  Train:{} Val:{} Test:{}".format(
        len(Xtr_r), len(Xva_r), len(Xte_r)))

    # Leakage-free transforms
    feature_names = _lf_feature_names(Xtr_r, enc_cols)
    Xtr,Xva,Xte = lf_transforms(
        Xtr_r.copy(), Xva_r.copy(),
        Xte_r.copy(), ytr, enc_cols)
    dim = Xtr.shape[1]
    print("  Features:", dim)

    # Sanity check
    lr = LinearRegression()
    lr.fit(Xtr, ytr)
    lr_r2 = round(r2_score(yte, lr.predict(Xte)), 4)
    print("  LR R2 (sanity):", lr_r2)
    assert lr_r2 > 0, "Data error — LR R2 negative"

    # Baselines
    rg = Ridge(alpha=1.0)
    rg.fit(Xtr, ytr)
    rg_r2 = round(r2_score(yte, rg.predict(Xte)), 4)
    dt = DecisionTreeRegressor(
        max_depth=10, random_state=SEED)
    dt.fit(Xtr, ytr)
    dt_r2 = round(r2_score(yte, dt.predict(Xte)), 4)
    print("  Ridge:{} DT:{}".format(rg_r2, dt_r2))

    # ANN
    ann_r2,ann_mu,ann_sig,p_ann,n_good,ann_seed_rows,_ = train_ann_with_stability(
        Xtr, ytr, Xva, yva, Xte, yte,
        build_fn, name, vl_lim,
        meta["epochs"], 32, meta["patience"])

    # GB
    gb = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=5, subsample=0.8,
        random_state=SEED)
    gb.fit(Xtr, ytr)
    p_gb  = gb.predict(Xte)
    gb_r2 = round(r2_score(yte, p_gb), 4)
    feature_importance_rows = _gb_importance_rows(
        name, "holdout", feature_names, gb)
    print("  GB R2:", gb_r2)

    # RF
    rf = RandomForestRegressor(
        n_estimators=300, min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    p_rf  = rf.predict(Xte)
    rf_r2 = round(r2_score(yte, p_rf), 4)
    print("  RF R2:", rf_r2)

    # N_SPLITS-Fold CV
    # The encoder/imputer/scaler are fit inside each fold's training rows.
    # Folding over the raw rows and calling lf_transforms per fold (the same
    # function the holdout arm above uses) means no row is scored by a target
    # encoding that saw its own price.
    print("\n  {}-Fold CV...".format(N_SPLITS))
    # Fold over df_nd's own row order — the same order _run_leaky_block's
    # Xlk uses — so fold i holds the same rows in both arms and the paired
    # t-test below pairs like with like.
    Xall_r = X.reset_index(drop=True)
    yall = y
    kf   = KFold(n_splits=N_SPLITS, shuffle=True,
                  random_state=SEED)
    cv_ann, cv_gb, cv_rf = [], [], []

    for fi, (tri, vai) in enumerate(kf.split(Xall_r)):
        Xf_r, Xv_r = Xall_r.iloc[tri], Xall_r.iloc[vai]
        yf,yv = yall[tri], yall[vai]
        # lf_transforms fits only on its first (train) argument; the
        # fold's held-out rows are passed as both the "val" and "test"
        # slots (either output is usable — both receive the identical
        # fitted transform) rather than duplicating the encode/impute/
        # scale logic here.
        Xf, Xv, _ = lf_transforms(
            Xf_r.copy(), Xv_r.copy(), Xv_r.copy(), yf, enc_cols)
        cv_ann.append(ann_cv_fold(Xf, yf, Xv, yv, build_fn, vl_lim))
        # GB fold
        gbf = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=5, subsample=0.8,
            random_state=SEED)
        gbf.fit(Xf, yf)
        feature_importance_rows.extend(_gb_importance_rows(
            name, fi + 1, feature_names, gbf))
        cv_gb.append(r2_score(yv, gbf.predict(Xv)))
        # RF fold
        rff = RandomForestRegressor(
            n_estimators=300, min_samples_split=5,
            min_samples_leaf=2,
            random_state=SEED, n_jobs=-1)
        rff.fit(Xf, yf)
        cv_rf.append(r2_score(yv, rff.predict(Xv)))
        print("  Fold{}  ANN:{} GB:{} RF:{}".format(
            fi+1,
            round(cv_ann[-1], 4),
            round(cv_gb[-1],  4),
            round(cv_rf[-1],  4)))

    print("\n  main block DONE:", name,
          "| GB:", gb_r2, "| RF:", rf_r2, "| ANN:", ann_r2)

    return {
        "lr_r2": lr_r2, "rg_r2": rg_r2, "dt_r2": dt_r2,
        "ann_r2": ann_r2, "ann_mu": ann_mu, "ann_sig": ann_sig,
        "p_ann": p_ann, "n_good": n_good, "ann_seed_rows": ann_seed_rows,
        "gb_r2": gb_r2, "p_gb": p_gb, "rf_r2": rf_r2, "p_rf": p_rf,
        "cv_ann": cv_ann, "cv_gb": cv_gb, "cv_rf": cv_rf,
        "feature_importance_rows": feature_importance_rows,
        "yte": yte,
    }


def _run_leaky_block(df_nd, enc_cols, meta, main):
    """Preprocessing-leakage experiment (target encoding, imputation and scaling fit on the full data).

    Needs ``main``'s R²/CV outputs to compute deltas and paired t-tests
    against the leakage-free baseline, so it runs after ``_run_main_block``
    for the same dataset.
    """
    name     = meta["name"]
    build_fn = meta["build_fn"]
    vl_lim   = meta["vl_limit"]
    ann_r2, gb_r2, rf_r2 = main["ann_r2"], main["gb_r2"], main["rf_r2"]
    cv_ann, cv_gb, cv_rf = main["cv_ann"], main["cv_gb"], main["cv_rf"]
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    print("\n  Leakage Experiment...")
    df_lk = df_nd.copy()
    for col in enc_cols:
        if col in df_lk.columns:
            mp = df_lk.groupby(col)["Price"].mean()
            gm = float(df_lk["Price"].mean())
            df_lk[col+"_enc"] = (df_lk[col]
                                  .map(mp).fillna(gm))
            df_lk.drop(columns=[col], inplace=True)
    Xlk = (df_lk.drop(columns=["Price"])
           .values.astype(float))
    ylk = df_lk["Price"].values.astype(float)
    knn_lk = KNNImputer(n_neighbors=5)
    Xlk    = knn_lk.fit_transform(Xlk)
    sc_lk  = MinMaxScaler()
    Xlk    = sc_lk.fit_transform(Xlk)
    Xlk_tr,Xlk_tmp,ylk_tr,ylk_tmp = train_test_split(
        Xlk, ylk, test_size=0.40,
        random_state=SEED)
    Xlk_va,Xlk_te,ylk_va,ylk_te = train_test_split(
        Xlk_tmp, ylk_tmp, test_size=0.50,
        random_state=SEED)
    ann_lk_r2,_,_,_,_,ann_lk_seed_rows,_ = train_ann_with_stability(
        Xlk_tr, ylk_tr, Xlk_va, ylk_va,
        Xlk_te, ylk_te,
        build_fn, name+"(lk)", vl_lim,
        meta["epochs"], 32, meta["patience"],  # same budget as the clean arm
        condition="leaky-preprocessing")
    gb_lk = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=5, subsample=0.8,
        random_state=SEED)
    gb_lk.fit(Xlk_tr, ylk_tr)
    gb_lk_r2 = round(
        r2_score(ylk_te, gb_lk.predict(Xlk_te)), 4)
    rf_lk = RandomForestRegressor(
        n_estimators=300, min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED, n_jobs=-1)
    rf_lk.fit(Xlk_tr, ylk_tr)
    rf_lk_r2 = round(
        r2_score(ylk_te, rf_lk.predict(Xlk_te)), 4)
    # Leakage CV for paired t-test
    cv_ann_lk, cv_gb_lk, cv_rf_lk = [], [], []
    for tri, vai in kf.split(Xlk):
        Xf2,Xv2 = Xlk[tri], Xlk[vai]
        yf2,yv2 = ylk[tri], ylk[vai]
        cv_ann_lk.append(ann_cv_fold(Xf2, yf2, Xv2, yv2, build_fn, vl_lim))
        gbf2 = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=5, subsample=0.8,
            random_state=SEED)
        gbf2.fit(Xf2, yf2)
        cv_gb_lk.append(
            r2_score(yv2, gbf2.predict(Xv2)))
        rff2 = RandomForestRegressor(
            n_estimators=300, min_samples_split=5,
            min_samples_leaf=2,
            random_state=SEED, n_jobs=-1)
        rff2.fit(Xf2, yf2)
        cv_rf_lk.append(
            r2_score(yv2, rff2.predict(Xv2)))
    # Paired t-tests
    sig_d = {}
    for nm, lf, lk in [
        ("ANN", cv_ann, cv_ann_lk),
        ("GB",  cv_gb,  cv_gb_lk),
        ("RF",  cv_rf,  cv_rf_lk)
    ]:
        t, p = stats.ttest_rel(lk, lf)
        sig_d[nm] = {
            "t": round(float(t), 4),
            "p": round(float(p), 4)
        }
    d_ann = round(float(ann_lk_r2) - ann_r2, 4)
    d_gb  = round(gb_lk_r2 - gb_r2, 4)
    d_rf  = round(rf_lk_r2 - rf_r2, 4)
    min_d = power_analysis()
    print("  Leakage deltas ANN:{} GB:{} RF:{}".format(
        d_ann, d_gb, d_rf))
    print("  p-values ANN:{} GB:{} RF:{}".format(
        sig_d["ANN"]["p"],
        sig_d["GB"]["p"],
        sig_d["RF"]["p"]))
    print("  Min detectable effect (80% pwr):", min_d)

    return {
        "d_ann": d_ann, "d_gb": d_gb, "d_rf": d_rf,
        "p_ann": sig_d["ANN"]["p"], "p_gb": sig_d["GB"]["p"],
        "p_rf": sig_d["RF"]["p"], "min_d": min_d,
        "ann_lk_seed_rows": ann_lk_seed_rows,
    }


def _run_temporal_block(df_nd, enc_cols, meta, dates, main):
    """Temporal-leakage experiment (chronological 60/20/20 split).

    Needs ``main``'s random-split R² baseline for the random-versus-time
    delta, so it runs after ``_run_main_block`` for the same dataset.
    """
    name     = meta["name"]
    build_fn = meta["build_fn"]
    vl_lim   = meta["vl_limit"]
    ann_r2, gb_r2, rf_r2 = main["ann_r2"], main["gb_r2"], main["rf_r2"]

    print("\n  Temporal Leakage (60/20/20 time-based)...")
    temp = {"ann": None, "gb": None, "rf": None}
    if dates is not None:
        try:
            df_t = df_nd.copy()
            df_t["__d__"] = dates.values
            df_t.sort_values("__d__", inplace=True)
            df_t.reset_index(drop=True, inplace=True)
            n  = len(df_t)
            te = int(n * 0.60)
            ve = int(n * 0.80)
            dtr = df_t.iloc[:te].copy()
            dva = df_t.iloc[te:ve].copy()
            dte = df_t.iloc[ve:].copy()
            for d in [dtr, dva, dte]:
                d.drop(columns=["__d__"], inplace=True)
            Xt_tr,Xt_va,Xt_te = lf_transforms(
                dtr.drop(columns=["Price"]).copy(),
                dva.drop(columns=["Price"]).copy(),
                dte.drop(columns=["Price"]).copy(),
                dtr["Price"].values.astype(float),
                enc_cols)
            yt_tr = dtr["Price"].values.astype(float)
            yt_va = dva["Price"].values.astype(float)
            yt_te = dte["Price"].values.astype(float)
            gb_t  = GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.05,
                max_depth=5, subsample=0.8,
                random_state=SEED)
            gb_t.fit(Xt_tr, yt_tr)
            gb_t_r2 = round(
                r2_score(yt_te,
                         gb_t.predict(Xt_te)), 4)
            rf_t = RandomForestRegressor(
                n_estimators=300,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=SEED, n_jobs=-1)
            rf_t.fit(Xt_tr, yt_tr)
            rf_t_r2 = round(
                r2_score(yt_te,
                         rf_t.predict(Xt_te)), 4)
            ann_t_r2,_,_,_,_ = train_ann(
                Xt_tr, yt_tr, Xt_va, yt_va,
                Xt_te, yt_te,
                build_fn, name+"(temp)", vl_lim,
                meta["epochs"], 32, meta["patience"])
            temp = {
                "ann": {
                    "random": ann_r2,
                    "time":   round(ann_t_r2, 4),
                    "delta":  round(
                        ann_r2 - ann_t_r2, 4)},
                "gb": {
                    "random": gb_r2,
                    "time":   gb_t_r2,
                    "delta":  round(
                        gb_r2 - gb_t_r2, 4)},
                "rf": {
                    "random": rf_r2,
                    "time":   rf_t_r2,
                    "delta":  round(
                        rf_r2 - rf_t_r2, 4)},
            }
            print("  Temporal GB:{} RF:{} ANN:{}".format(
                temp["gb"]["delta"],
                temp["rf"]["delta"],
                temp["ann"]["delta"]))
        except Exception as e:
            print("  Temporal error:", e)
            import traceback
            traceback.print_exc()

    return temp


def run_experiment(df_in, date_col, enc_cols, meta):
    """Run the full experiment suite on a single dataset, sequentially.

    For direct calls (e.g. one dataset without the process pool of
    ``run_all_datasets``, which runs the same blocks as separate work items).
    Steps: main block, then leaky preprocessing, Arm 3, Arm 4 and temporal
    (each of these four depends only on ``main``).

    Parameters
    ----------
    df_in : pd.DataFrame
        Cleaned dataframe with a ``Price`` column.
    date_col : str or None
        Name of the date column (for temporal split). ``None`` to skip.
    enc_cols : list[str]
        Columns to target-encode.
    meta : dict
        Dataset metadata — must contain keys ``name``, ``build_fn``,
        ``vl_limit``, ``epochs``, ``patience``, ``country``, ``n``,
        ``n_cat``, ``spc``.

    Returns
    -------
    dict
        All results including R² scores, CV folds, leakage deltas,
        and raw prediction arrays.
    """
    name = meta["name"]
    df = df_in.copy()
    if date_col and date_col in df.columns:
        dates  = df[date_col].copy()
        df_nd  = df.drop(columns=[date_col])
    else:
        dates  = None
        df_nd  = df.copy()

    main = _run_main_block(df_nd, enc_cols, meta)
    leaky = _run_leaky_block(df_nd, enc_cols, meta, main)
    arm3 = run_derived_variable_arm(df_nd, enc_cols, meta, group_col=GROUP_COL[name])
    arm4 = run_feature_selection_arm(df_nd, enc_cols, meta)
    temp = _run_temporal_block(df_nd, enc_cols, meta, dates, main)

    return _assemble_result(meta, enc_cols, main, leaky, arm3, arm4, temp)


def _assemble_result(meta, enc_cols, main, leaky, arm3, arm4, temp):
    """Combine the blocks' outputs into the flat result dict the writers and ``run_diagnostics.py`` expect.

    Pure assembly, no computation.
    """
    res = {
        "name":    meta["name"],
        "country": meta["country"],
        "n":       meta["n"],
        "n_cat":   meta["n_cat"],
        "spc":     meta["spc"],
        "lr_r2":   main["lr_r2"],
        "ridge_r2":main["rg_r2"],
        "dt_r2":   main["dt_r2"],
        "ann_r2":  main["ann_r2"],
        "ann_mu":  main["ann_mu"],
        "ann_sig": main["ann_sig"],
        "ann_good":main["n_good"],
        "gb_r2":   main["gb_r2"],
        "rf_r2":   main["rf_r2"],
        "cv_ann_mu":  round(float(np.mean(main["cv_ann"])),4),
        "cv_ann_sig": round(float(np.std(main["cv_ann"])), 4),
        "cv_gb_mu":   round(float(np.mean(main["cv_gb"])), 4),
        "cv_gb_sig":  round(float(np.std(main["cv_gb"])),  4),
        "cv_rf_mu":   round(float(np.mean(main["cv_rf"])), 4),
        "cv_rf_sig":  round(float(np.std(main["cv_rf"])),  4),
        "d_ann":  leaky["d_ann"],
        "d_gb":   leaky["d_gb"],
        "d_rf":   leaky["d_rf"],
        "p_ann":  leaky["p_ann"],
        "p_gb":   leaky["p_gb"],
        "p_rf":   leaky["p_rf"],
        "min_d":  leaky["min_d"],
        "temp":   temp,
        "arm3":   arm3,
        "arm4":   arm4,
        # Raw arrays for CV and plots
        "yte":        main["yte"],
        "p_ann_pred": main["p_ann"],
        "p_gb_pred":  main["p_gb"],
        "p_rf_pred":  main["p_rf"],
        "cv_ann":     main["cv_ann"],
        "cv_gb":      main["cv_gb"],
        "cv_rf":      main["cv_rf"],
        "feature_importance_rows": main["feature_importance_rows"],
        "ann_seed_rows": main["ann_seed_rows"] + leaky["ann_lk_seed_rows"],
        # Store build config for expanding window CV
        "build_fn":  meta["build_fn"],
        "vl_limit":  meta["vl_limit"],
        "enc_cols":  enc_cols,
    }
    print("\n  DONE:", meta["name"],
          "| GB:", main["gb_r2"],
          "| RF:", main["rf_r2"],
          "| ANN:", main["ann_r2"])
    return res


# ------------------------------------------------------------------ #
#  Checkpoint save                                                    #
# ------------------------------------------------------------------ #


def arm_columns(arm3, arm4):
    """Checkpoint columns for Arms 3 and 4.

    ΔR² and p come from the same paired CV folds, which are persisted in full
    precision (``Arm*_cv_folds``, JSON {model: {"clean": [...], "leaky":
    [...]}}) so every reported arm number can be recomputed. Shared with
    ``run_arms_3_4.py``.

    Parameters
    ----------
    arm3, arm4 : dict
        Outputs of ``leakage_arms.run_derived_variable_arm`` and
        ``run_feature_selection_arm``.

    Returns
    -------
    dict
        Column name -> value for the dataset's checkpoint row.
    """
    cols = {}
    for tag, arm in (("Arm3", arm3), ("Arm4", arm4)):
        for m in ("GB", "RF", "ANN"):
            cols[f"{tag}_Delta_{m}"] = arm["d_" + m.lower()]
        for m in ("GB", "RF", "ANN"):
            cols[f"{tag}_p_{m}"] = arm["p_" + m.lower()]
        cols[f"{tag}_cv_folds"] = json.dumps({
            m: {"clean": arm[f"cv_{m}_clean"], "leaky": arm[f"cv_{m}_leaky"]}
            for m in ("gb", "rf", "ann")})
    cols["Arm3_group_col"] = arm3["group_col"]
    cols["Arm4_k_features"] = arm4["k_features"]
    cols["Arm4_same_folds"] = arm4["same_folds"]   # leaky and clean selectors agree
    cols["N_features"] = arm4["n_features_available"]  # model-matrix width
    return cols

def _save_checkpoint(results):
    """Write *results* to ``checkpoint_results.csv``.

    The file is written to ``OUTPUT_DIR`` (``code/outputs/``).
    Called after each dataset completes so partial runs survive a crash.
    """
    if not results:
        print("No results to save.")
        return

    rows = []
    for r in results:
        t = r["temp"]
        rows.append({
            "Dataset":       r["name"],
            "Country":       r["country"],
            "N":             r["n"],
            "N_Cat":         r["n_cat"],
            "SPC":           r["spc"],
            "LR_R2":         r["lr_r2"],   # baseline models
            "Ridge_R2":      r["ridge_r2"],
            "DT_R2":         r["dt_r2"],
            "GB_R2":         r["gb_r2"],
            "RF_R2":         r["rf_r2"],
            "ANN_R2":        r["ann_r2"],
            "ANN_Std":       r["ann_sig"],
            "ANN_GoodSeeds": r["ann_good"],
            "CV_GB":  str(r["cv_gb_mu"])+"+-"+
                      str(r["cv_gb_sig"]),
            "CV_RF":  str(r["cv_rf_mu"])+"+-"+
                      str(r["cv_rf_sig"]),
            "CV_ANN": str(r["cv_ann_mu"])+"+-"+
                      str(r["cv_ann_sig"]),
            "Delta_GB":  r["d_gb"],
            "Delta_RF":  r["d_rf"],
            "Delta_ANN": r["d_ann"],
            "p_GB":      r["p_gb"],
            "p_RF":      r["p_rf"],
            "p_ANN":     r["p_ann"],
            "Min_Effect":r["min_d"],
            **arm_columns(r["arm3"], r["arm4"]),
            "Temp_GB_delta": t["gb"]["delta"]
                if t["gb"] else "N/A",
            "Temp_RF_delta": t["rf"]["delta"]
                if t["rf"] else "N/A",
            "Temp_ANN_delta":t["ann"]["delta"]
                if t["ann"] else "N/A",
            "cv_gb_folds":  str([round(x,4)
                for x in r["cv_gb"]]),
            "cv_rf_folds":  str([round(x,4)
                for x in r["cv_rf"]]),
            "cv_ann_folds": str([round(x,4)
                for x in r["cv_ann"]]),
            "enc_cols":     str(r["enc_cols"]),
            "vl_limit":     r["vl_limit"],
            "dataset_type": "standard"
                if r["name"] != "Ames"
                else "small",
        })

    pd.DataFrame(rows).to_csv(
        str(CHECKPOINT_PATH), index=False)
    print("  Saved checkpoint_results.csv ({} datasets)".format(
        len(results)))

    # Side-car for raw per-row arrays that don't survive a flat CSV row
    # (needed by fig05's actual-vs-predicted scatter).
    pred_arrays = {}
    for r in results:
        pred_arrays[r["name"] + "_yte"] = r["yte"]
        pred_arrays[r["name"] + "_p_gb_pred"] = r["p_gb_pred"]
    np.savez(
        str(OUTPUT_DIR / "checkpoint_predictions.npz"),
        **pred_arrays)
    print("  Saved checkpoint_predictions.npz")


def _save_evidence_outputs(results):
    """Write feature-importance and ANN seed-level evidence CSVs."""
    feature_rows = []
    ann_rows = []
    for r in results:
        feature_rows.extend(r.get("feature_importance_rows", []))
        ann_rows.extend(r.get("ann_seed_rows", []))

    if feature_rows:
        pd.DataFrame(feature_rows).to_csv(
            str(FEATURE_IMPORTANCE_PATH), index=False)
        print("  Saved feature_importance_summary.csv")
    if ann_rows:
        pd.DataFrame(ann_rows).to_csv(
            str(ANN_SEED_STABILITY_PATH), index=False)
        print("  Saved ann_seed_stability.csv")


def _generate_evidence_figures():
    """Draw the feature-importance, ANN seed-stability and market-regime figures from persisted outputs."""
    from .figures import (
        plot_ann_seed_stability,
        plot_feature_importance,
        plot_market_regime_splits,
    )

    images_dir = BASE_DIR / "images"
    os.makedirs(str(images_dir), exist_ok=True)

    if FEATURE_IMPORTANCE_PATH.exists():
        plot_feature_importance(
            FEATURE_IMPORTANCE_PATH,
            images_dir / "06_feature_importance.png")
    if ANN_SEED_STABILITY_PATH.exists():
        plot_ann_seed_stability(
            ANN_SEED_STABILITY_PATH,
            images_dir / "07_ann_seed_stability.png")

    frames = []
    for loader in [load_melb, load_ames, load_kc]:
        df, date_col, _, meta = loader()
        frames.append({
            "name": meta["name"],
            "frame": df,
            "date_col": date_col,
        })
    plot_market_regime_splits(
        frames, images_dir / "08_market_regime_splits.png")


# ------------------------------------------------------------------ #
#  Run all datasets                                                   #
# ------------------------------------------------------------------ #

def _run_dataset_stage1(loader):
    """Top-level (picklable) worker: load one dataset, run its main block.

    Stage 1 of the two-stage dispatch in ``run_all_datasets``. Returns
    everything Stage 2's four independent blocks (leaky, arm3, arm4,
    temporal) need, so they can each be submitted as *separate* process-pool
    work items instead of running sequentially inside this one worker —
    that's what lets the pool use more than 3 cores at once.
    """
    df, dc, ec, meta = loader()
    df = df.copy()
    if dc and dc in df.columns:
        dates = df[dc].copy()
        df_nd = df.drop(columns=[dc])
    else:
        dates = None
        df_nd = df.copy()
    main = _run_main_block(df_nd, ec, meta)
    return meta["name"], df_nd, ec, meta, dates, main


def _run_dataset_leaky(df_nd, enc_cols, meta, main):
    return meta["name"], "leaky", _run_leaky_block(df_nd, enc_cols, meta, main)


def _run_dataset_arm3(df_nd, enc_cols, meta):
    arm3 = run_derived_variable_arm(
        df_nd, enc_cols, meta, group_col=GROUP_COL[meta["name"]])
    return meta["name"], "arm3", arm3


def _run_dataset_arm4(df_nd, enc_cols, meta):
    return meta["name"], "arm4", run_feature_selection_arm(df_nd, enc_cols, meta)


def _run_dataset_temporal(df_nd, enc_cols, meta, dates, main):
    temp = _run_temporal_block(df_nd, enc_cols, meta, dates, main)
    return meta["name"], "temp", temp


def run_all_datasets():
    """Run the experiment on Melbourne, Ames, and King County datasets.

    Two-stage, name-keyed process-pool dispatch sized to the machine's core
    count (not just 3-way by dataset). Stage 1 runs each dataset's main
    block (3 items). As soon as a dataset's Stage 1 finishes, its four
    independent downstream blocks — leaky-preprocessing, Arm 3, Arm 4,
    temporal — are submitted immediately as separate work items (12 more),
    so datasets pipeline instead of each other waiting on a single
    3-way-wide pool. Every result is assembled by dataset NAME, never by
    list position.
    Saves ``checkpoint_results.csv`` after each dataset completes so a
    partial run can be resumed. Returns the list of result dicts, sorted
    into the canonical Melbourne/Ames/King County order.

    Returns
    -------
    list of dict
        One result dict per dataset.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

    loaders = [load_melb, load_ames, load_kc]
    ctx = multiprocessing.get_context("spawn")
    n_workers = max(1, (os.cpu_count() or 4) - 1)
    _canonical_order = {"Melbourne": 0, "Ames": 1, "King County": 2}

    stage1_data = {}   # name -> (df_nd, enc_cols, meta, dates, main)
    parts = {}         # name -> {"leaky": ..., "arm3": ..., "arm4": ..., "temp": ...}
    results = []

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
        kind_of = {}   # future -> (kind, dataset_name)
        pending = set()
        for loader in loaders:
            fut = executor.submit(_run_dataset_stage1, loader)
            kind_of[fut] = ("stage1", None)
            pending.add(fut)

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, name = kind_of.pop(fut)
                try:
                    result = fut.result()
                except Exception as e:
                    print("FAILED:", kind, name, str(e))
                    import traceback
                    traceback.print_exc()
                    continue

                if kind == "stage1":
                    ds_name, df_nd, enc_cols, meta, dates, main = result
                    stage1_data[ds_name] = (df_nd, enc_cols, meta, dates, main)
                    parts[ds_name] = {}
                    print("Stage 1 done:", ds_name)
                    for fn, fn_args in [
                        (_run_dataset_leaky, (df_nd, enc_cols, meta, main)),
                        (_run_dataset_arm3, (df_nd, enc_cols, meta)),
                        (_run_dataset_arm4, (df_nd, enc_cols, meta)),
                        (_run_dataset_temporal, (df_nd, enc_cols, meta, dates, main)),
                    ]:
                        f2 = executor.submit(fn, *fn_args)
                        kind_of[f2] = ("stage2", ds_name)
                        pending.add(f2)
                else:
                    ds_name, part_key, part_val = result
                    parts[ds_name][part_key] = part_val
                    print("Stage 2 done:", ds_name, part_key)
                    if len(parts[ds_name]) == 4:
                        df_nd, enc_cols, meta, dates, main = stage1_data[ds_name]
                        res = _assemble_result(
                            meta, enc_cols, main,
                            parts[ds_name]["leaky"], parts[ds_name]["arm3"],
                            parts[ds_name]["arm4"], parts[ds_name]["temp"],
                        )
                        results.append(res)
                        print("Completed:", ds_name)
                        try:
                            ordered = sorted(
                                results, key=lambda r: _canonical_order[r["name"]])
                            _save_checkpoint(ordered)
                            _save_evidence_outputs(results)
                        except Exception as save_err:
                            print("  Auto-save failed:", save_err)

    results.sort(key=lambda r: _canonical_order[r["name"]])
    print("\nCompleted:", len(results), "datasets")
    for r in results:
        print(" ", r["name"],
              "GB:", r["gb_r2"],
              "RF:", r["rf_r2"],
              "ANN:", r["ann_r2"])

    if results:
        try:
            _generate_evidence_figures()
        except Exception as fig_err:
            print("  Evidence figure generation failed:", fig_err)
            import traceback
            traceback.print_exc()

    return results


# ------------------------------------------------------------------ #
#  Standalone entry point                                             #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    os.makedirs(str(OUTPUT_DIR / "figures"), exist_ok=True)
    all_results = run_all_datasets()
    if all_results:
        _save_checkpoint(all_results)
        print("="*55)
        print("MAIN EXPERIMENT COMPLETE")
        print("="*55)
        print("Datasets completed:", len(all_results))
        for r in all_results:
            print(" ", r["name"],
                  "GB:", r["gb_r2"],
                  "RF:", r["rf_r2"],
                  "ANN:", r["ann_r2"])
        print("")
        print("checkpoint_results.csv saved.")
        print("Then run the diagnostics stage: python -m code.run_experiment --stage diagnostics")
        print("="*55)
    else:
        print("No results to save.")
