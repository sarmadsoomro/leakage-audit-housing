"""Samples-per-category (SPC) sweep by category splitting, GB and RF.

Lowers the number of rows per category of the primary location column by
splitting each category into m balanced random sub-categories (row
permutation from a seeded RNG, round-robin labels), for target mean SPC of
50, 20, 10, 5 and 2 plus the native level, with 5 random splits per level.
Rows, other features, folds, models and seeds are unchanged; the split never
uses the target. Arms: LF, Bundle, and LF-OOF (training rows target-encoded
out of fold, inner 5-fold). Per level and model, the per-fold Bundle-minus-LF
differences are averaged over the 5 splits and summarised with the corrected
SE (Nadeau & Bengio 2003; ratio 1/(k-1)) and TOST (Schuirmann 1987;
Lakens 2017). Each cell is classed at the 0.01 bound as Equivalent (TOST),
Leakage matters (90% CI above the bound) or Inconclusive. Every level is
reported.

The native level reproduces the main experiment and is checked against the
checkpoint (tolerance FOLD_ATOL); a failure writes
category_sparsity_sweep_STOP.txt, writes no further output and exits with
status 2. Each finished (dataset, level, split) unit is saved under
category_sparsity_units/ and reused on a re-run from the same clean git commit.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: code/outputs/category_sparsity_folds.csv, category_sparsity_summary.csv,
category_sparsity_levels.csv, category_sparsity_preds.npz, category_sparsity_meta.json.

Usage (from the repository root):
    python -m code.category_sparsity_sweep [--out DIR] [--datasets Ames] [--reps 5] [--n-splits 10]
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.stepwise_ablation import (BOUNDS, FOLD_ATOL, LOADERS, N_SPLITS, NB_TEST, OUT_DIR, AnalysisStop,  # noqa: E402
                              cv_arms, guard_identical, halt, load_unit, prep, refuse_if_stopped, run_meta,
                              save_unit)
from code.config import CHECKPOINT_PATH  # noqa: E402
from code.statistics import nb_corrected_summary  # noqa: E402
from code.transforms import STEPS  # noqa: E402

PRIMARY = {"Melbourne": "Suburb", "Ames": "Neighborhood_enc", "King County": "zipcode"}
TARGET_SPC = ("native", 50, 20, 10, 5, 2)          # target mean rows per category
REP_SEEDS = (0, 1, 2, 3, 4)                        # one random split per seed
ARMS = {"LF": (), "Bundle": STEPS, "LF-OOF": ()}   # LF-OOF: train-only TE encoded out of fold
CONTRASTS = (("Bundle-LF", "LF"), ("Bundle-LFOOF", "LF-OOF"))
MATTERS_BOUND = 0.01


def split_factor(col, s):
    """Number of sub-categories per category for a target SPC.

    Parameters
    ----------
    col : pandas.Series
        Location column.
    s : int or "native"
        Target mean rows per category.

    Returns
    -------
    int
        m = max(1, round(native mean SPC / s)), where native mean SPC is
        non-null rows / categories; 1 for "native".
    """
    if s == "native":
        return 1
    nat = col.notna().sum() / col.nunique(dropna=True)
    return max(1, int(round(nat / s)))


def split_categories(col, m, seed):
    """Split every category into m balanced random sub-categories.

    Parameters
    ----------
    col : pandas.Series
        Location column.
    m : int
        Sub-categories per category.
    seed : int or None
        RNG seed (unused when m == 1).

    Returns
    -------
    pandas.Series
        Labels "<category>|<j>" for j in 0..m-1; NaN stays NaN. The target is
        never used.
    """
    if m == 1:
        return col.copy()
    rng = np.random.default_rng(seed)
    out = pd.Series(np.full(len(col), None, dtype=object), index=col.index)
    vals = col.to_numpy(dtype=object)
    for c in sorted(col.dropna().unique(), key=str):
        pos = np.flatnonzero(col.notna().to_numpy() & (vals == c))
        pos = rng.permutation(pos)
        out.iloc[pos] = [f"{c}|{j % m}" for j in range(len(pos))]
    out[col.isna()] = np.nan
    return out


def spc_stats(col):
    """Number of categories and mean, median and minimum rows per category.

    Parameters
    ----------
    col : pandas.Series
        Location column.

    Returns
    -------
    dict
        k_categories, spc_mean, spc_median, spc_min.
    """
    vc = col.value_counts(dropna=True)
    return {"k_categories": len(vc), "spc_mean": float(vc.mean()), "spc_median": float(vc.median()),
            "spc_min": int(vc.min())}


def classify(s):
    """Class of one cell at the 0.01 bound.

    Parameters
    ----------
    s : dict
        Summary with ``tost``, ``ci90_lo`` and ``identical_arms``.

    Returns
    -------
    str
        "Equivalent" (TOST at 0.01), "Leakage matters" (90% CI lower bound
        above 0.01), "Inconclusive", or "identical_arms" (no test defined).
    """
    if s.get("identical_arms"):
        return "identical_arms"
    if s["tost"][MATTERS_BOUND]["equivalent"]:
        return "Equivalent"
    if s["ci90_lo"] > MATTERS_BOUND:
        return "Leakage matters"
    return "Inconclusive"


def summarize_level(fold_df, n_splits):
    """Summary rows per model and contrast for one SPC level.

    Per fold, the delta is averaged over the random splits, then summarised
    with the corrected SE (ratio 1/(k-1)).

    Parameters
    ----------
    fold_df : pandas.DataFrame
        Per-fold metrics of all splits at this level.
    n_splits : int
        Number of CV folds k.

    Returns
    -------
    list of dict
        Estimates, CIs, TOST results and classes per model and contrast.
    """
    out = []
    for m, f in fold_df.groupby("model"):
        piv = f.pivot_table(index=["rep_seed", "fold"], columns="arm", values="r2")
        for cname, ref in CONTRASTS:
            d = (piv["Bundle"] - piv[ref]).unstack("fold")          # rows: rep, cols: fold
            dm = d.mean(axis=0).values
            s = guard_identical(nb_corrected_summary(dm, n_splits - 1, NB_TEST, BOUNDS), dm)
            r = {"model": m, "contrast": cname, "n_reps": len(d), "delta_r2": s["delta"], "se_nb": s["se"],
                 "p_nb": s["p_nb"], "ci90_lo": s["ci90_lo"], "ci90_hi": s["ci90_hi"],
                 "across_rep_sd": float(d.mean(axis=1).std(ddof=1)) if len(d) > 1 else np.nan,
                 "class_0.01": classify(s), "identical_arms": s["identical_arms"]}
            for b in BOUNDS:
                r[f"p_tost_{b}"] = s["tost"][b]["p_tost"]
                r[f"equiv_{b}"] = s["tost"][b]["equivalent"]
                r[f"matters_{b}"] = np.nan if s["identical_arms"] else bool(s["ci90_lo"] > b)
            out.append(r)
    return out


def main(argv=None):
    """Run the sweep for the selected datasets and write the outputs."""
    ap = argparse.ArgumentParser(description="Samples-per-category sweep (GB, RF)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=len(REP_SEEDS))
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    a = ap.parse_args(argv)
    if a.n_splits != N_SPLITS:
        print(f"n_splits={a.n_splits} differs from the main experiment; checkpoint check skipped")
    a.out.mkdir(parents=True, exist_ok=True)
    refuse_if_stopped(a.out, "category_sparsity_sweep")
    try:
        folds_all, summ, levels, preds_all = _run(a)
    except AnalysisStop as e:
        halt(a.out, "category_sparsity_sweep", e)
    _write(a, folds_all, summ, levels, preds_all)


def _run(a):
    """Compute every level and split; returns folds, summary rows, level stats and predictions."""
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    udir = a.out / ("category_sparsity_units" if a.n_splits == N_SPLITS else f"category_sparsity_units_k{a.n_splits}")
    folds_all, summ, levels, preds_all = [], [], [], {}
    for loader in LOADERS:
        name, X, y, ec = prep(loader)
        if a.datasets and name not in a.datasets:
            continue
        pc = PRIMARY[name]
        if pc not in ec:
            raise ValueError(f"{name}: primary column {pc} is not target-encoded ({ec})")
        for s_target in TARGET_SPC:
            m = split_factor(X[pc], s_target)
            seeds = (None,) if m == 1 else REP_SEEDS[:a.reps]
            lvl = []
            for rs in seeds:
                Xs = X.copy()
                Xs[pc] = split_categories(X[pc], m, rs)
                levels.append({"dataset": name, "target_spc": s_target, "m": m, "rep_seed": rs, **spc_stats(Xs[pc])})
                key = f"{name.replace(' ', '')}_{s_target}_{-1 if rs is None else rs}"
                unit = load_unit(udir, key)
                if unit is None:
                    f, p = cv_arms(Xs, y, ec, ARMS, a.n_splits, oof=("LF-OOF",))
                    f.insert(0, "rep_seed", -1 if rs is None else rs)
                    f.insert(0, "m", m)
                    f.insert(0, "target_spc", str(s_target))
                    f.insert(0, "dataset", name)
                    save_unit(udir, key, f, p)
                else:
                    f, p = unit
                    f["target_spc"] = f["target_spc"].astype(str)
                    print(f"reusing finished unit {key}")
                lvl.append(f)
                preds_all.update({f"{name}|{s_target}|{rs}|{k}": v for k, v in p.items()})
            lf = pd.concat(lvl)
            if m == 1 and a.n_splits == N_SPLITS:  # native level reproduces the main experiment: check (raises)
                row = ckpt.loc[ckpt["Dataset"] == name].iloc[0]
                for mod in ("GB", "RF"):
                    for arm, col in (("LF", f"cv_{mod.lower()}_folds"), ("Bundle", f"cv_{mod.lower()}_lk_folds")):
                        run = lf.query("model == @mod and arm == @arm").sort_values("fold")["r2"].values
                        g = float(np.max(np.abs(run - np.array(ast.literal_eval(row[col])))))
                        if g > FOLD_ATOL:
                            raise AnalysisStop(f"{name} {mod} {arm} native: run disagrees with checkpoint ({g:.5f})")
            for r in summarize_level(lf, a.n_splits):
                summ.append({"dataset": name, "target_spc": str(s_target), "m": m, **r})
            folds_all.append(lf)
    return folds_all, summ, levels, preds_all


def _write(a, folds_all, summ, levels, preds_all):
    """Write the four outputs and the metadata file."""
    pd.concat(folds_all).to_csv(a.out / "category_sparsity_folds.csv", index=False)
    pd.DataFrame(summ).to_csv(a.out / "category_sparsity_summary.csv", index=False)
    pd.DataFrame(levels).to_csv(a.out / "category_sparsity_levels.csv", index=False)
    np.savez_compressed(a.out / "category_sparsity_preds.npz", **preds_all)
    (a.out / "category_sparsity_meta.json").write_text(json.dumps(run_meta(
        {"script": "category_sparsity_sweep", "target_spc": [str(t) for t in TARGET_SPC], "rep_seeds": REP_SEEDS[:a.reps],
         "n_splits_run": a.n_splits, "oof_k": 5, "datasets": a.datasets or "all"}), indent=2))
    print(pd.DataFrame(summ)[["dataset", "target_spc", "m", "model", "contrast", "delta_r2", "ci90_lo", "ci90_hi",
                              "class_0.01"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
