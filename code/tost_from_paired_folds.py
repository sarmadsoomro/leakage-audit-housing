#!/usr/bin/env python3
"""Paired 10-fold CV of both arms (GB, RF) and the TOST equivalence sweep.

Recomputes the leakage-free arm (encoder, imputer and scaler fit inside each
fold's training rows via ``lf_transforms``) and the leaky arm (all three fit
on the full dataset before splitting) on the same folds, checks the
leakage-free folds against the checkpoint written by
``run_main_experiment``, and runs the TOST (Schuirmann 1987; Lakens 2017) with
the Nadeau & Bengio (2003) corrected standard error at three bounds. The NB
ratio uses the last fold's sizes (n_train, n_test of the final KFold split).

GB/RF only: the ANN effect is a 15-seed holdout difference, not a CV
difference, and is not bit-reproducible under fixed seeds.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: the cv_gb_folds, cv_rf_folds, cv_gb_lk_folds, cv_rf_lk_folds columns
of code/outputs/checkpoint_results.csv, and code/outputs/tost_sweep.csv.

Usage (from the repository root):  python -m code.tost_from_paired_folds
"""

import ast
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

# This script trains no ANN, but data.py imports code.models (TensorFlow) to
# put the ANN builders in each loader's meta dict. Replace code.models with a
# stub so the loaders import without TensorFlow. Scripts that import this
# module inherit the stub; ann_scaling_only.py, which needs the real
# models, removes it before importing.
_fake_models = types.ModuleType("code.models")
_fake_models.ann_standard = lambda *a, **k: None
_fake_models.ann_small = lambda *a, **k: None
sys.modules["code.models"] = _fake_models

from code.config import CHECKPOINT_PATH, N_SPLITS, SEED  # noqa: E402
from code.data import load_ames, load_kc, load_melb  # noqa: E402
from code.statistics import tost_sensitivity_sweep  # noqa: E402
from code.transforms import lf_transforms  # noqa: E402

LOADERS = [load_melb, load_ames, load_kc]


def _gb():
    return GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=SEED)


def _rf():
    return RandomForestRegressor(
        n_estimators=300, min_samples_split=5, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1)


def _leakage_free_folds_foldwise(df_nd, enc_cols):
    """Leakage-free arm: per-fold R^2 of GB and RF.

    Each fold's target encoder, imputer and scaler are fit on that fold's
    training rows only (``lf_transforms``), and only that fold's held-out
    rows are scored, so no row is scored by a transform that saw its own
    target. Returns (cv_gb, cv_rf, n_train, n_test) with the sizes of the
    last fold."""
    X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
    y = df_nd["Price"].values.astype(float)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cv_gb, cv_rf, n_train, n_test = [], [], None, None
    for tri, vai in kf.split(X):
        Xf_r = X.iloc[tri].copy()
        Xv_r = X.iloc[vai].copy()
        yf, yv = y[tri], y[vai]
        n_train, n_test = len(tri), len(vai)
        # lf_transforms fits only on its first (train) argument; the fold's
        # held-out rows are passed as both the "val" and "test" slots and
        # either output is usable — both receive the identical fitted
        # transform, so this reuses the existing function rather than
        # duplicating its encode/impute/scale logic.
        Xf, Xv, _ = lf_transforms(Xf_r, Xv_r, Xv_r.copy(), yf, enc_cols)
        cv_gb.append(r2_score(yv, _gb().fit(Xf, yf).predict(Xv)))
        cv_rf.append(r2_score(yv, _rf().fit(Xf, yf).predict(Xv)))
    return np.array(cv_gb), np.array(cv_rf), n_train, n_test


def _leaky_folds(df_nd, enc_cols):
    """Leaky arm: encoder, imputer and scaler fit on all rows, then per-fold R^2 of GB and RF.

    Same operations as ``run_main_experiment._run_leaky_block`` (GB/RF only)."""
    df_lk = df_nd.copy()
    for col in enc_cols:
        if col in df_lk.columns:
            mp = df_lk.groupby(col)["Price"].mean()
            gm = float(df_lk["Price"].mean())
            df_lk[col + "_enc"] = df_lk[col].map(mp).fillna(gm)
            df_lk.drop(columns=[col], inplace=True)
    Xlk = df_lk.drop(columns=["Price"]).values.astype(float)
    ylk = df_lk["Price"].values.astype(float)
    knn_lk = KNNImputer(n_neighbors=5)
    Xlk = knn_lk.fit_transform(Xlk)
    sc_lk = MinMaxScaler()
    Xlk = sc_lk.fit_transform(Xlk)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cv_gb_lk, cv_rf_lk = [], []
    for tri, vai in kf.split(Xlk):
        Xf2, Xv2 = Xlk[tri], Xlk[vai]
        yf2, yv2 = ylk[tri], ylk[vai]
        cv_gb_lk.append(r2_score(yv2, _gb().fit(Xf2, yf2).predict(Xv2)))
        cv_rf_lk.append(r2_score(yv2, _rf().fit(Xf2, yf2).predict(Xv2)))
    return np.array(cv_gb_lk), np.array(cv_rf_lk)


# Tolerance for the check of recomputed leakage-free folds against the
# checkpoint. A recomputation with pinned library versions and single-threaded
# BLAS still differed by up to 1.18e-3 (GB) and 2.1e-4 (RF) on Melbourne and
# 4.3e-3 (GB) on Ames, with no outliers or sign flips: floating-point
# differences between platforms and BLAS back ends in the 300-tree GB fit,
# larger on small folds. 6e-3 is above every observed difference, while a
# logic error (misaligned folds or encodings) gives differences an order of
# magnitude larger.
FOLD_ATOL = 6e-3


def _process_dataset(loader, ckpt_path):
    """Worker: full pipeline for one dataset. Runs in its own process so
    the 3 datasets' single-threaded GB fits overlap across cores instead of
    running one after another."""
    log = []
    df, dc, ec, meta = loader()
    name = meta["name"]
    df_nd = df.drop(columns=[dc]) if dc and dc in df.columns else df.copy()
    log.append(f"\n=== {name} ===")

    cv_gb_fw, cv_rf_fw, n_train, n_test = _leakage_free_folds_foldwise(df_nd, ec)
    cv_gb_lk, cv_rf_lk = _leaky_folds(df_nd, ec)

    # Check: run_main_experiment.py's main block folds the same rows the same
    # way (fold-wise refit, df_nd row order), so this recomputation must match
    # the checkpoint it wrote. A mismatch means the two scripts disagree; stop
    # rather than persist either.
    ckpt = pd.read_csv(ckpt_path)
    row = ckpt.loc[ckpt["Dataset"] == name].iloc[0]
    persisted_gb = np.array(ast.literal_eval(row["cv_gb_folds"]))
    persisted_rf = np.array(ast.literal_eval(row["cv_rf_folds"]))
    gb_diff = float(np.max(np.abs(cv_gb_fw - persisted_gb)))
    rf_diff = float(np.max(np.abs(cv_rf_fw - persisted_rf)))
    log.append(f"  [check] fold-wise GB/RF vs run_main_experiment checkpoint: "
               f"max|diff| GB={gb_diff:.5f} RF={rf_diff:.5f}")
    if gb_diff > FOLD_ATOL or rf_diff > FOLD_ATOL:
        log.append("  MISMATCH — run_main_experiment and this script disagree. Stopping.")
        return {"name": name, "ok": False, "log": log}

    t_gb, p_gb = stats.ttest_rel(cv_gb_lk, cv_gb_fw)
    t_rf, p_rf = stats.ttest_rel(cv_rf_lk, cv_rf_fw)
    p_gb, p_rf = round(float(p_gb), 4), round(float(p_rf), 4)
    for label, p in [("p_GB", p_gb), ("p_RF", p_rf)]:
        if not (0.0 <= p <= 1.0):
            log.append(f"  IMPLAUSIBLE {label}={p} — outside [0, 1]. Stopping.")
            return {"name": name, "ok": False, "log": log}
    log.append(f"  p_GB (uncorrected paired t-test)={p_gb}")
    log.append(f"  p_RF (uncorrected paired t-test)={p_rf}")
    log.append(f"  n_train={n_train} n_test={n_test} (per-fold sizes, NB correction)")

    sweeps = {}
    for model, lf, lk in [("GB", cv_gb_fw, cv_gb_lk), ("RF", cv_rf_fw, cv_rf_lk)]:
        diffs = lk - lf
        sweep = tost_sensitivity_sweep(
            diffs, float(np.mean(diffs)), n_train=n_train, n_test=n_test)
        sweeps[model] = sweep
        for bound, res in sweep.items():
            log.append(f"  {model} bound=±{bound}: delta={res['delta']:+.4f} "
                       f"se={res['se']:.4f} p_tost={res['p_tost']:.4f} "
                       f"{'EQUIVALENT' if res['is_equivalent'] else 'not confirmed'}")

    return {
        "name": name,
        "ok": True,
        "log": log,
        "sweeps": sweeps,
        "p_gb": p_gb,
        "p_rf": p_rf,
        "d_gb": round(float(np.mean(cv_gb_lk) - np.mean(cv_gb_fw)), 4),
        "d_rf": round(float(np.mean(cv_rf_lk) - np.mean(cv_rf_fw)), 4),
        "cv_gb_folds": cv_gb_fw.tolist(),  # full precision: 4-dp rounding moves p at dR2 ~ 1e-3
        "cv_rf_folds": cv_rf_fw.tolist(),
        "cv_gb_lk_folds": cv_gb_lk.tolist(),
        "cv_rf_lk_folds": cv_rf_lk.tolist(),
    }


def main():
    """Recompute both arms for all datasets, check, and persist the fold arrays and sweep."""
    with ProcessPoolExecutor(max_workers=len(LOADERS)) as pool:
        results = list(pool.map(_process_dataset, LOADERS, [CHECKPOINT_PATH] * len(LOADERS)))

    for r in results:
        print("\n".join(r["log"]))

    if not all(r["ok"] for r in results):
        print("\nOne or more datasets failed the verification gate. Not persisting. Stopping.")
        sys.exit(1)

    ckpt = pd.read_csv(CHECKPOINT_PATH)
    for r in results:
        mask = ckpt["Dataset"] == r["name"]
        # cv_gb_folds/cv_rf_folds hold the leakage-free arm; the inference
        # scripts and figures downstream read these same columns.
        ckpt.loc[mask, "cv_gb_folds"] = str(r["cv_gb_folds"])
        ckpt.loc[mask, "cv_rf_folds"] = str(r["cv_rf_folds"])
        ckpt.loc[mask, "cv_gb_lk_folds"] = str(r["cv_gb_lk_folds"])
        ckpt.loc[mask, "cv_rf_lk_folds"] = str(r["cv_rf_lk_folds"])
    ckpt.to_csv(CHECKPOINT_PATH, index=False)
    print(f"\nPersisted cv_gb_folds / cv_rf_folds (fold-wise-refit clean arm) and "
          f"cv_gb_lk_folds / cv_rf_lk_folds -> {CHECKPOINT_PATH}")

    # Persist the full bound sweep (±0.005/±0.01/±0.015 × 3 datasets ×
    # 2 models) to a CSV for the manuscript's bound-sensitivity paragraph.
    # Sweeps are already computed above per-dataset; this just flattens
    # and writes them.
    sweep_rows = []
    for r in results:
        for model, sweep in r["sweeps"].items():
            for bound, res in sweep.items():
                sweep_rows.append({
                    "dataset": r["name"], "model": model, "bound": bound,
                    "delta": res["delta"], "se": res["se"],
                    "p_lower": res["p_lower"], "p_upper": res["p_upper"],
                    "p_tost": res["p_tost"], "is_equivalent": res["is_equivalent"],
                })
    sweep_path = CHECKPOINT_PATH.parent / "tost_sweep.csv"
    pd.DataFrame(sweep_rows).to_csv(sweep_path, index=False)
    print(f"Persisted full bound sweep -> {sweep_path}")

    print("\n=== Summary: recomputed paired-CV TOST @ ±0.01 (primary bound) ===")
    for r in results:
        for model, sweep in r["sweeps"].items():
            res = sweep[0.01]
            print(f"  {r['name']:<13} {model}: delta={res['delta']:+.4f} p_tost={res['p_tost']:.4f} "
                  f"{'EQUIVALENT' if res['is_equivalent'] else 'not confirmed'}")


if __name__ == "__main__":
    main()
