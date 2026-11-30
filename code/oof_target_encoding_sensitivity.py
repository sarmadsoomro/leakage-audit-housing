"""Sensitivity of the leakage contrast to out-of-fold target encoding (GB, RF).

In the main leakage-free arm each training row's own price enters its own
target encoding. This script re-encodes the training rows out of fold (inner
5-fold; ``transforms.oof_target_encode``) and reports, per dataset and model,
with the Nadeau & Bengio (2003) corrected SE (ratio from the first fold's
sizes) and TOST (Schuirmann 1987; Lakens 2017):
  (a) in-sample minus out-of-fold leakage-free R^2 (the self-inclusion effect);
  (b) leaky minus out-of-fold leakage-free R^2, with corrected p and CIs;
  (c) the TOST verdicts for (b) at three bounds.
Both arms are recomputed in this run, so every contrast is run against run;
the persisted fold arrays are used only as a check (tolerance FOLD_ATOL) and
to report drift. The ANN is excluded.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: code/outputs/oof_te_sensitivity_folds.csv,
oof_te_sensitivity_summary.csv, oof_te_sensitivity_meta.json.

Usage (from the repository root):  python -m code.oof_target_encoding_sensitivity
"""
import ast
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.tost_from_paired_folds import FOLD_ATOL, LOADERS, _gb, _leaky_folds, _rf  # noqa: E402  (stubs tensorflow import)
from code.config import CHECKPOINT_PATH, N_SPLITS, SEED  # noqa: E402
from code.statistics import nb_corrected_summary  # noqa: E402
from code.transforms import lf_transforms, oof_target_encode  # noqa: E402

OOF_K = 5
BOUNDS = (0.005, 0.01, 0.015)
OUT_DIR = CHECKPOINT_PATH.parent


def lf_folds(df_nd, enc_cols, oof_k):
    """Per-fold R^2 of GB and RF for the leakage-free arm.

    Parameters
    ----------
    df_nd : pandas.DataFrame
        Loader output without the date column.
    enc_cols : list of str
        Columns to target-encode.
    oof_k : int or None
        None reproduces the main leakage-free arm; an integer encodes the
        training rows out of fold with that many inner folds.

    Returns
    -------
    tuple
        (GB R^2 array, RF R^2 array, list of (n_train, n_test) per fold).
    """
    X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
    y = df_nd["Price"].values.astype(float)
    gb, rf, sizes = [], [], []
    for tri, vai in KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X):
        Xf, Xv, _ = lf_transforms(X.iloc[tri].copy(), X.iloc[vai].copy(), X.iloc[vai].copy(),
                                  y[tri], enc_cols, oof_k=oof_k, oof_seed=SEED)
        sizes.append((len(tri), len(vai)))
        gb.append(r2_score(y[vai], _gb().fit(Xf, y[tri]).predict(Xv)))
        rf.append(r2_score(y[vai], _rf().fit(Xf, y[tri]).predict(Xv)))
    return np.array(gb), np.array(rf), sizes


def cell_stats(ins, oof, lk, pers, pers_lk, n_train, n_test):
    """Quantities (a), (b) and (c) for one dataset and model.

    Parameters
    ----------
    ins, oof, lk : numpy.ndarray
        Per-fold R^2 of the in-sample-encoded leakage-free arm, the
        out-of-fold-encoded leakage-free arm and the leaky arm (this run).
    pers, pers_lk : numpy.ndarray
        Persisted per-fold R^2 of the leakage-free and leaky arms.
    n_train, n_test : int
        Sizes for the corrected SE.

    Returns
    -------
    dict
        Estimates, CIs, p-values and TOST verdicts; ``verdict_changed`` is
        True if any TOST verdict differs between the out-of-fold contrast, the
        in-run main contrast and the persisted main contrast.

    Raises
    ------
    ValueError
        If the identity (b) - main = (a) does not hold to 1e-12.
    """
    a = nb_corrected_summary(ins - oof, n_train, n_test, BOUNDS)    # (a) OOF-TE sensitivity: in-sample - OOF
    b = nb_corrected_summary(lk - oof, n_train, n_test, BOUNDS)     # (b),(c) contrast with OOF LF arm
    h = nb_corrected_summary(lk - ins, n_train, n_test, BOUNDS)     # in-run headline contrast
    sv = nb_corrected_summary(pers_lk - pers, n_train, n_test, BOUNDS)  # paper's saved headline contrast
    if abs((b["delta"] - h["delta"]) - a["delta"]) > 1e-12:
        raise ValueError("identity b - h = a violated")
    r = {"n_train": n_train, "n_test": n_test,
         "meandrift_lf": float(np.mean(ins - pers)), "meandrift_leaky": float(np.mean(lk - pers_lk)),
         "a_oof_te_sensitivity": a["delta"], "a_ci90_lo": a["ci90_lo"], "a_ci90_hi": a["ci90_hi"],
         "b_delta_oof": b["delta"], "b_se": b["se"], "b_p_nb": b["p_nb"], "b_t_nb": b["t_nb"],
         "b_ci90_lo": b["ci90_lo"], "b_ci90_hi": b["ci90_hi"], "b_ci95_lo": b["ci95_lo"], "b_ci95_hi": b["ci95_hi"],
         "headline_inrun_delta": h["delta"], "headline_saved_delta": sv["delta"]}
    flags = []
    for bd in BOUNDS:
        r[f"c_p_tost_{bd}"] = b["tost"][bd]["p_tost"]
        r[f"c_equiv_{bd}"] = b["tost"][bd]["equivalent"]
        r[f"headline_inrun_equiv_{bd}"] = h["tost"][bd]["equivalent"]
        r[f"headline_saved_equiv_{bd}"] = sv["tost"][bd]["equivalent"]
        flags += [b["tost"][bd]["equivalent"] != h["tost"][bd]["equivalent"],
                  b["tost"][bd]["equivalent"] != sv["tost"][bd]["equivalent"],
                  h["tost"][bd]["equivalent"] != sv["tost"][bd]["equivalent"]]
    r["verdict_changed"] = any(flags)  # OOF vs in-run, OOF vs saved, or in-run vs saved
    return r


def fallback_rate(df_nd, enc_cols):
    """Fraction of training rows, over all outer folds, encoded by the out-of-fold fallback.

    Parameters
    ----------
    df_nd : pandas.DataFrame
        Loader output without the date column.
    enc_cols : list of str
        Columns to target-encode.

    Returns
    -------
    float
        Fallback rate (categories unseen in the inner training part).
    """
    X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
    y = df_nd["Price"].values.astype(float)
    n_fb = n = 0
    for tri, _ in KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X):
        for c in enc_cols:
            _, fb = oof_target_encode(X.iloc[tri][c], y[tri], OOF_K, SEED, return_fallback=True)
            n_fb += fb * len(tri)
            n += len(tri)
    return n_fb / n


def main():
    """Run all datasets, check against the checkpoint and write the outputs."""
    # The leaky arm is recomputed in this run so every contrast is run against
    # run; the persisted arms only serve as a check and report drift.
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    fold_rows, summ = [], []
    for loader in LOADERS:
        df, dc, ec, meta = loader()
        name = meta["name"]
        df_nd = df.drop(columns=[dc]) if dc and dc in df.columns else df.copy()
        if not ec or any(c not in df_nd.columns for c in ec):
            raise ValueError(f"{name}: encoder columns missing ({ec}); OOF would change nothing")
        row = ckpt.loc[ckpt["Dataset"] == name].iloc[0]
        ins_gb, ins_rf, sizes = lf_folds(df_nd, ec, None)
        oof_gb, oof_rf, _ = lf_folds(df_nd, ec, OOF_K)
        lk_gb, lk_rf = _leaky_folds(df_nd, ec)
        n_train, n_test = sizes[0]
        fb = fallback_rate(df_nd, ec)
        for m, ins, oof, lk in (("GB", ins_gb, oof_gb, lk_gb), ("RF", ins_rf, oof_rf, lk_rf)):
            pers = np.array(ast.literal_eval(row[f"cv_{m.lower()}_folds"]))
            pers_lk = np.array(ast.literal_eval(row[f"cv_{m.lower()}_lk_folds"]))
            g_lf, g_lk = float(np.max(np.abs(ins - pers))), float(np.max(np.abs(lk - pers_lk)))
            if max(g_lf, g_lk) > FOLD_ATOL:
                raise ValueError(f"{name} {m}: run disagrees with checkpoint (LF {g_lf:.5f}, leaky {g_lk:.5f})")
            for i in range(len(lk)):
                fold_rows.append({"dataset": name, "model": m, "fold": i, "r2_lf_insample": ins[i],
                                  "r2_lf_oof": oof[i], "r2_leaky_run": lk[i],
                                  "r2_lf_insample_saved": pers[i], "r2_leaky_saved": pers_lk[i]})
            r = {"dataset": name, "model": m, "fallback_rate": fb}
            r.update(cell_stats(ins, oof, lk, pers, pers_lk, n_train, n_test))
            summ.append(r)
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "oof_te_sensitivity_folds.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT_DIR / "oof_te_sensitivity_summary.csv", index=False)
    import sklearn, scipy
    meta_out = {"git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__, "scipy": scipy.__version__, "oof_k": OOF_K, "seed": SEED,
                "n_splits": N_SPLITS, "fold_atol": FOLD_ATOL}
    (OUT_DIR / "oof_te_sensitivity_meta.json").write_text(json.dumps(meta_out, indent=2))
    print(s.round(4).T.to_string())
    if s["verdict_changed"].any():
        print("\n*** EQUIVALENCE VERDICT CHANGED in:", s.loc[s.verdict_changed, ["dataset", "model"]].values.tolist(),
              "- report this before interpreting the results")


if __name__ == "__main__":
    main()
