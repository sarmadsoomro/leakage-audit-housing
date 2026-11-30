"""Scaling-only leakage for the ANN, Melbourne and King County.

Same ANN holdout design as the main experiment: 60/20/20 split (seed 42), the 15 config.SEEDS, the dataset's build_fn,
epochs, patience, batch 32 and convergence rule (best val loss < vl_limit), via models.train_ann_with_stability.
Arms: LF (TE/KNN/scaler fit on the 60% training rows) and Scaling-only (scaler fit on all rows), paired by seed.
Estimand: R2 of the converged-seed ensemble, Scaling-only - LF, single holdout, descriptive: no p-value, no CI
(as the paper reports ANN deltas). Seed-level dispersion reported. Ames is not included.
The difference from the stored per-seed LF R2 (ann_seed_stability.csv) is recorded (max and mean |difference|) but not
checked against a tolerance, since ANN training is not bit-reproducible; the file must exist before training starts.

Reads: data/*.csv, code/outputs/ann_seed_stability.csv.
Writes: code/outputs/ann_scaling_only_seeds.csv, ann_scaling_only_summary.csv, ann_scaling_only_preds.npz,
ann_scaling_only_meta.json.

Usage (from the repository root):  python -m code.ann_scaling_only [--out DIR] [--datasets Melbourne "King County"]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Import order matters: the real code.models (tensorflow) and code.data must load BEFORE code.stepwise_ablation, whose
# import of tost_from_paired_folds replaces sys.modules["code.models"] with a stub. The names bound here stay real.
if not hasattr(sys.modules.get("code.models"), "train_ann_with_stability"):
    sys.modules.pop("code.models", None)  # stub left by an earlier import (e.g. in a test session)
from code.models import train_ann_with_stability  # noqa: E402
from code.data import load_kc, load_melb  # noqa: E402
from code.config import SEED, SEEDS  # noqa: E402
from code.stepwise_ablation import OUT_DIR, fold_metrics, prep, run_meta  # noqa: E402
from code.transforms import step_transforms  # noqa: E402

ARMS = {"LF": (), "Scaling-only": ("scale",)}
LOADERS = {"Melbourne": load_melb, "King County": load_kc}
SAVED = OUT_DIR / "ann_seed_stability.csv"


def holdout_parts(n):
    """Positional indices of the 60/20/20 holdout split used by the main experiment.

    Parameters
    ----------
    n : int
        Number of rows.

    Returns
    -------
    list of numpy.ndarray
        [train, validation, test] positions; depends on n and the seed only.
    """
    tr, tmp = train_test_split(np.arange(n), test_size=0.40, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
    return [tr, va, te]


def holdout_features(X, y, ec, leak):
    """Preprocessed holdout matrices for one arm.

    Parameters
    ----------
    X : pandas.DataFrame
        Raw features.
    y : numpy.ndarray
        Log prices.
    ec : list of str
        Columns to target-encode.
    leak : tuple of str
        Steps fit on all rows (see ``transforms.step_transforms``).

    Returns
    -------
    tuple
        ([X_train, X_val, X_test], [train, val, test] positions).
    """
    parts = holdout_parts(len(X))
    return step_transforms(X, y, parts, ec, leak), parts


def _ens_r2(yte, preds):
    return float(r2_score(yte, np.mean(preds, axis=0))) if preds else np.nan


def run_dataset(loader):
    """Train both arms for one dataset.

    Parameters
    ----------
    loader : callable
        ``data.load_melb`` or ``data.load_kc``.

    Returns
    -------
    tuple
        (per-seed rows, summary dict, test predictions keyed "name|arm|seed").

    Raises
    ------
    RuntimeError
        If ``code.models`` has been replaced by the TensorFlow-free stub.
    """
    df, dc, ec, meta = loader()
    if getattr(meta["build_fn"], "__module__", None) != "code.models":
        raise RuntimeError("build_fn is the tensorflow stub, not code.models; run this script on its own")
    name, X, y, _ = prep(lambda: (df, dc, ec, meta))
    rows, preds_out, by_arm = [], {}, {}
    for arm, leak in ARMS.items():
        (Xtr, Xva, Xte), (tr, va, te) = holdout_features(X, y, ec, leak)
        _, _, _, _, _, seed_rows, preds = train_ann_with_stability(
            Xtr, y[tr], Xva, y[va], Xte, y[te], meta["build_fn"], f"{name}({arm})", meta["vl_limit"],
            meta["epochs"], 32, meta["patience"], condition=arm)
        by_arm[arm] = {r["seed"]: r for r in seed_rows}
        for r in seed_rows:
            r.update(fold_metrics(y[te], preds[r["seed"]]))
            rows.append({"arm": arm, **r})
            preds_out[f"{name}|{arm}|{r['seed']}"] = preds[r["seed"]]
        conv = [preds[s] for s in preds if by_arm[arm][s]["converged"]]
        by_arm[arm]["_ens"] = (_ens_r2(y[te], conv), fold_metrics(y[te], np.mean(conv, axis=0)) if conv else {})
    seeds_run = [s for s in by_arm["LF"] if not str(s).startswith("_")]
    s = {"dataset": name, "n_test": len(te), "vl_limit": meta["vl_limit"]}
    for arm in ARMS:
        r2s = np.array([by_arm[arm][k]["test_r2"] for k in seeds_run])
        cv = np.array([by_arm[arm][k]["converged"] for k in seeds_run])
        ens_r2, ens_m = by_arm[arm]["_ens"]
        s.update({f"{arm}_n_conv": int(cv.sum()), f"{arm}_n_seeds": len(seeds_run),
                  f"{arm}_conv_mean_r2": float(r2s[cv].mean()) if cv.any() else np.nan,
                  f"{arm}_conv_sd_r2": float(r2s[cv].std()) if cv.any() else np.nan,  # ddof=0, as models.py
                  f"{arm}_all_mean_r2": float(r2s.mean()), f"{arm}_ens_r2": ens_r2,
                  **{f"{arm}_ens_{k}": ens_m.get(k, np.nan) for k in ("rmse_log", "mae_log", "rmse_price", "mae_price")}})
    s["delta_ens_r2"] = s["Scaling-only_ens_r2"] - s["LF_ens_r2"]
    for k in ("rmse_log", "mae_log", "rmse_price", "mae_price"):
        s[f"delta_ens_{k}"] = s[f"Scaling-only_ens_{k}"] - s[f"LF_ens_{k}"]
    for tag, keep in (("both_conv", lambda k: by_arm["LF"][k]["converged"] and by_arm["Scaling-only"][k]["converged"]),
                      ("all", lambda k: True)):
        d = np.array([by_arm["Scaling-only"][k]["test_r2"] - by_arm["LF"][k]["test_r2"] for k in seeds_run if keep(k)])
        s.update({f"paired_{tag}_n": len(d), f"paired_{tag}_mean": float(d.mean()) if len(d) else np.nan,
                  f"paired_{tag}_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                  f"paired_{tag}_min": float(d.min()) if len(d) else np.nan,
                  f"paired_{tag}_max": float(d.max()) if len(d) else np.nan})
    # difference from the stored LF per-seed R2 (recorded, not checked: max and mean |difference|)
    sv = pd.read_csv(SAVED).query("dataset == @name and condition == 'leakage-free'").set_index("seed")["test_r2"]
    dd = np.array([by_arm["LF"][k]["test_r2"] - sv[k] for k in seeds_run if k in sv.index])
    s.update({"lf_drift_vs_saved_n": len(dd),
              "lf_drift_vs_saved_max_abs": float(np.abs(dd).max()) if len(dd) else np.nan,
              "lf_drift_vs_saved_mean_abs": float(np.abs(dd).mean()) if len(dd) else np.nan})
    return rows, s, preds_out


def main(argv=None):
    """Train both arms for the selected datasets and write the outputs."""
    ap = argparse.ArgumentParser(description="Scaling-only leakage for the ANN")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--datasets", nargs="*", default=list(LOADERS), choices=list(LOADERS))
    a = ap.parse_args(argv)
    if not SAVED.exists():
        raise FileNotFoundError(f"{SAVED} is required: it holds the stored per-seed R2 this run is compared with")
    a.out.mkdir(parents=True, exist_ok=True)
    rows, summ, preds = [], [], {}
    for name in a.datasets:
        r, s, p = run_dataset(LOADERS[name])
        rows += [{**x, "dataset": name} for x in r]  # trainer's "dataset" is the "Name(arm)" label; arm has its own column
        summ.append(s)
        preds.update(p)
    pd.DataFrame(rows).to_csv(a.out / "ann_scaling_only_seeds.csv", index=False)
    pd.DataFrame(summ).to_csv(a.out / "ann_scaling_only_summary.csv", index=False)
    np.savez_compressed(a.out / "ann_scaling_only_preds.npz", **preds)
    import tensorflow as tf
    (a.out / "ann_scaling_only_meta.json").write_text(json.dumps(run_meta(
        {"script": "ann_scaling_only", "seeds": list(SEEDS), "tensorflow": tf.__version__,
         "datasets": a.datasets}), indent=2))
    print(pd.DataFrame(summ).T.to_string())


if __name__ == "__main__":
    main()
