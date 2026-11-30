"""Step-wise preprocessing-leakage ablation for GB and RF.

Arms, by which preprocessing steps are fit on all rows (the leaky timing):
LF (none; leakage-free), Bundle (target encoding + KNN imputation + scaling;
the main leaky arm), TE-only, KNN-only, Scaling-only. Same folds, models and
seed as the main experiment. LF and Bundle are recomputed in this run and
checked against the checkpoint (tolerance FOLD_ATOL); every contrast is run
against run. Each contrast (arm minus LF) gets the corrected resampled t-test
(Nadeau & Bengio 2003; ratio 1/9 exactly; df 9, Bouckaert & Frank 2004), 90%
and 95% CIs and TOST (Schuirmann 1987; Lakens 2017) on R^2, and corrected CIs
for the error-scale differences (RMSE and MAE on log and price scale). The
"Interaction" row is Bundle minus the sum of the three single-step effects
(descriptive, no test).

Contrasts whose arms are numerically identical (max |per-fold delta| < 1e-12)
are flagged "identical_arms" and get NaN t, p, CI and TOST, since no test is
defined. The run stops (exit status 2, file stepwise_ablation_STOP.txt, no
further output) if the check against the checkpoint fails, if KNN-only
differs from LF on data without missing values (where it must be exactly
zero), or if the Bundle verdict differs from the persisted main contrast.
Rows flagged INVESTIGATE (Scaling-only or TE-only versus Bundle differing by
more than 1e-3 in a fold) do not stop the run.

Each finished dataset is saved under stepwise_ablation_units/ and reused on a
re-run from the same clean git commit.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: code/outputs/stepwise_ablation_folds.csv, stepwise_ablation_summary.csv,
stepwise_ablation_preds.npz, stepwise_ablation_meta.json.

Usage (from the repository root):
    python -m code.stepwise_ablation [--out DIR] [--datasets Ames ...]
"""
import argparse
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
from code.tost_from_paired_folds import FOLD_ATOL, LOADERS, _gb, _rf  # noqa: E402  (stubs tensorflow import)
from code.config import CHECKPOINT_PATH, N_SPLITS, SEED  # noqa: E402
from code.statistics import nb_corrected_summary  # noqa: E402
from code.transforms import STEPS, step_transforms  # noqa: E402

BOUNDS = (0.005, 0.01, 0.015)
NB_TRAIN, NB_TEST = N_SPLITS - 1, 1  # NB ratio exactly 1/9, as corrected_inference.py
ARMS = {"LF": (), "Bundle": STEPS, "TE-only": ("te",), "KNN-only": ("knn",), "Scaling-only": ("scale",)}
METRICS = ("r2", "rmse_log", "mae_log", "rmse_price", "mae_price")
KNN_EXACT_TOL = 1e-12   # KNN-only on data without missing values must be exactly 0
IDENTICAL_TOL = 1e-12   # below this max |per-fold delta| the arms are the same model: no inference
SCALE_TOL = 1e-3        # flag for investigation above this per-fold |Δ|
OUT_DIR = CHECKPOINT_PATH.parent


def fold_metrics(y_log, pred_log):
    """Error metrics for one held-out fold.

    Price-scale metrics use the plain exponential back-transform (no smearing
    correction).

    Parameters
    ----------
    y_log, pred_log : array_like
        Observed and predicted log prices.

    Returns
    -------
    dict
        r2, rmse_log, mae_log, rmse_price, mae_price, var_log (the R^2
        denominator divided by n), median_price, n_test.
    """
    y_log, pred_log = np.asarray(y_log, float), np.asarray(pred_log, float)
    yp, pp = np.exp(y_log), np.exp(pred_log)
    return {"r2": r2_score(y_log, pred_log),
            "rmse_log": float(np.sqrt(np.mean((y_log - pred_log) ** 2))),
            "mae_log": float(np.mean(np.abs(y_log - pred_log))),
            "rmse_price": float(np.sqrt(np.mean((yp - pp) ** 2))),
            "mae_price": float(np.mean(np.abs(yp - pp))),
            "var_log": float(np.var(y_log)),  # r2_score denominator / n
            "median_price": float(np.median(yp)), "n_test": len(y_log)}


def run_meta(extra=None):
    """Run metadata saved next to each output: git commit, library versions, seed.

    Parameters
    ----------
    extra : dict, optional
        Script-specific fields to add.

    Returns
    -------
    dict
        git_sha and git_dirty (empty/False outside a git checkout), Python
        and library versions, seed, n_splits, fold_atol, plus ``extra``.
    """
    import scipy
    import sklearn
    m = {"git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).parent),
                                           f":(exclude){Path(__file__).parent / 'outputs'}"],
                                          capture_output=True, text=True).stdout.strip()),
         "python": platform.python_version(), "numpy": np.__version__,
         "pandas": pd.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
         "seed": SEED, "n_splits": N_SPLITS, "fold_atol": FOLD_ATOL}
    m.update(extra or {})
    return m


class AnalysisStop(RuntimeError):
    """A stop condition; ``main()`` turns it into a STOP marker file and exit status 2."""


def halt(out_dir, script, err):
    """Write ``<script>_STOP.txt`` with the reason and exit with status 2.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Output directory.
    script : str
        Script name used in the file name.
    err : Exception or str
        Reason for the stop.

    Raises
    ------
    SystemExit
        Always, with status 2.
    """
    (Path(out_dir) / f"{script}_STOP.txt").write_text(f"{script} STOP\n\n{err}\n")
    print(f"\n*** STOP: {err}\n*** wrote {Path(out_dir) / f'{script}_STOP.txt'}; no further outputs", file=sys.stderr)
    raise SystemExit(2)


def refuse_if_stopped(out_dir, script):
    """Refuse to run while a STOP marker from an earlier run is present.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Output directory.
    script : str
        Script name used in the marker file name.

    Raises
    ------
    SystemExit
        If ``<script>_STOP.txt`` exists in ``out_dir``.
    """
    if (Path(out_dir) / f"{script}_STOP.txt").exists():
        raise SystemExit(f"{script}_STOP.txt exists in {out_dir}: read the reason it gives, then remove it to run again")


def guard_identical(s, diffs, force=False):
    """Blank the inference for numerically identical arms.

    When max |per-fold delta| < IDENTICAL_TOL (or ``force``), t, p, CIs and
    TOST become NaN and ``identical_arms`` is True; the mean delta is kept.

    Parameters
    ----------
    s : dict
        Output of ``statistics.nb_corrected_summary``; modified in place.
    diffs : array_like
        Per-fold differences.
    force : bool, optional
        Treat the arms as identical regardless of ``diffs``.

    Returns
    -------
    dict
        ``s`` with ``identical_arms`` set.
    """
    s["identical_arms"] = bool(force or np.max(np.abs(np.asarray(diffs, float))) < IDENTICAL_TOL)
    if s["identical_arms"]:
        nan = float("nan")
        s.update(se=nan, t_nb=nan, p_nb=nan, ci90_lo=nan, ci90_hi=nan, ci95_lo=nan, ci95_hi=nan)
        s["tost"] = {b: {"t_lower": nan, "t_upper": nan, "p_tost": nan, "equivalent": nan} for b in s["tost"]}
    return s


def summarize(diffs, force_identical=False):
    """Corrected summary (ratio 1/9) of per-fold differences with the identical-arms guard.

    Parameters
    ----------
    diffs : array_like
        Per-fold differences.
    force_identical : bool, optional
        The arm pair was judged identical from R^2, so the error-scale metrics
        also get NaN inference (a price-scale residue of ~1e-10 would
        otherwise get a p-value).

    Returns
    -------
    dict
        As ``statistics.nb_corrected_summary`` plus ``identical_arms``.
    """
    return guard_identical(nb_corrected_summary(diffs, NB_TRAIN, NB_TEST, BOUNDS), diffs, force_identical)


def _clean_sha():
    """Current git commit if the code tree is clean, else None."""
    m = run_meta()
    return None if m["git_dirty"] else m["git_sha"]


def load_unit(udir, key):
    """Load a finished unit saved by ``save_unit``.

    Parameters
    ----------
    udir : str or pathlib.Path
        Units directory.
    key : str
        Unit name.

    Returns
    -------
    tuple or None
        (folds DataFrame, predictions dict), or None if the unit is absent.

    Raises
    ------
    SystemExit
        If the unit was saved from a different or unclean commit.
    """
    f = Path(udir) / f"{key}.csv"
    if not f.exists():
        return None
    saved, now = json.loads((Path(udir) / f"{key}.json").read_text()).get("clean_sha"), _clean_sha()
    if saved is None or saved != now:
        raise SystemExit(f"unit {key} in {udir} was saved at {saved}, tree is now {now or 'dirty'}: "
                         "move the units directory aside to recompute")
    with np.load(Path(udir) / f"{key}.npz") as z:
        preds = {k: z[k] for k in z.files}
    return pd.read_csv(f, float_precision="round_trip"), preds


def save_unit(udir, key, folds, preds):
    """Save one finished unit; the CSV is written last (atomic rename) and marks the unit complete.

    Parameters
    ----------
    udir : str or pathlib.Path
        Units directory (created if needed).
    key : str
        Unit name.
    folds : pandas.DataFrame
        Per-fold metrics.
    preds : dict
        Held-out predictions.
    """
    udir = Path(udir)
    udir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(udir / f"{key}.npz", **preds)
    (udir / f"{key}.json").write_text(json.dumps({"clean_sha": _clean_sha()}))
    tmp = udir / f"{key}.csv.tmp"
    folds.to_csv(tmp, index=False)
    tmp.replace(udir / f"{key}.csv")


def prep(loader):
    """Load one dataset and split it into features and log-price target.

    Parameters
    ----------
    loader : callable
        One of the ``data.load_*`` functions.

    Returns
    -------
    tuple
        (name, X with the date column removed, y, enc_cols).

    Raises
    ------
    ValueError
        If an encoder column is missing.
    """
    df, dc, ec, meta = loader()
    df_nd = df.drop(columns=[dc]) if dc and dc in df.columns else df.copy()
    if not ec or any(c not in df_nd.columns for c in ec):
        raise ValueError(f"{meta['name']}: encoder columns missing ({ec})")
    X = df_nd.drop(columns=["Price"]).reset_index(drop=True)
    y = df_nd["Price"].values.astype(float)
    return meta["name"], X, y, ec


def cv_arms(X, y, ec, arms, n_splits=N_SPLITS, oof=()):
    """GB and RF metrics and held-out predictions per fold and arm.

    Parameters
    ----------
    X : pandas.DataFrame
        Raw features.
    y : numpy.ndarray
        Log prices.
    ec : list of str
        Columns to target-encode.
    arms : dict
        Arm name -> steps fit on all rows (see ``transforms.step_transforms``).
    n_splits : int, optional
        Number of folds.
    oof : tuple of str, optional
        Arm names whose training rows are target-encoded out of fold.

    Returns
    -------
    tuple
        (per-fold metrics DataFrame, predictions keyed "model|arm|fold").
    """
    rows, preds = [], {}
    for fi, (tri, vai) in enumerate(KFold(n_splits, shuffle=True, random_state=SEED).split(X)):
        for arm, leak in arms.items():
            Xf, Xv = step_transforms(X, y, [tri, vai], ec, leak, oof_k=5 if arm in oof else None, oof_seed=SEED)
            for m, make in (("GB", _gb), ("RF", _rf)):
                p = make().fit(Xf, y[tri]).predict(Xv)
                preds[f"{m}|{arm}|{fi}"] = p
                rows.append({"model": m, "arm": arm, "fold": fi, "n_train": len(tri), **fold_metrics(y[vai], p)})
    return pd.DataFrame(rows), preds


def gate(folds, ck_row, name):
    """Check this run's LF and Bundle folds against the checkpoint.

    Parameters
    ----------
    folds : pandas.DataFrame
        Output of ``cv_arms`` for one dataset.
    ck_row : pandas.Series
        The dataset's checkpoint row.
    name : str
        Dataset name.

    Returns
    -------
    dict
        (model, arm) -> (max |diff|, mean diff, persisted fold array).

    Raises
    ------
    AnalysisStop
        If any fold differs by more than FOLD_ATOL.
    """
    drift = {}
    for m in ("GB", "RF"):
        for arm, col in (("LF", f"cv_{m.lower()}_folds"), ("Bundle", f"cv_{m.lower()}_lk_folds")):
            run = folds.query("model == @m and arm == @arm").sort_values("fold")["r2"].values
            saved = np.array(ast.literal_eval(ck_row[col]))
            g = float(np.max(np.abs(run - saved)))
            if g > FOLD_ATOL:
                raise AnalysisStop(f"{name} {m} {arm}: run disagrees with checkpoint (max |diff| {g:.5f})")
            drift[(m, arm)] = (g, float(np.mean(run - saved)), saved)
    return drift


def cell_summary(folds, name, has_nan, drift):
    """Summary rows for each model and non-LF arm, with flags.

    Parameters
    ----------
    folds : pandas.DataFrame
        Output of ``cv_arms`` for one dataset.
    name : str
        Dataset name.
    has_nan : bool
        Whether the raw features contain missing values.
    drift : dict
        Output of ``gate``.

    Returns
    -------
    list of dict
        One row per (model, arm) plus one "Interaction" row per model.
    """
    out = []
    for m in ("GB", "RF"):
        f = folds[folds.model == m]
        piv = {k: f.pivot(index="fold", columns="arm", values=k) for k in METRICS}
        dlt = {arm: piv["r2"][arm] - piv["r2"]["LF"] for arm in ARMS if arm != "LF"}
        saved_lf, saved_lk = drift[(m, "LF")][2], drift[(m, "Bundle")][2]
        sv = summarize(saved_lk - saved_lf)
        for arm in dlt:
            s = summarize(dlt[arm].values)
            r = {"dataset": name, "model": m, "arm": arm, "delta_r2": s["delta"], "se_nb": s["se"], "df": s["df"],
                 "t_nb": s["t_nb"], "p_nb": s["p_nb"], "ci90_lo": s["ci90_lo"], "ci90_hi": s["ci90_hi"],
                 "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"], "max_abs_fold_delta": float(dlt[arm].abs().max()),
                 "identical_arms": s["identical_arms"]}
            for b in BOUNDS:
                r[f"p_tost_{b}"] = s["tost"][b]["p_tost"]
                r[f"equiv_{b}"] = s["tost"][b]["equivalent"]
            for k in METRICS[1:]:  # observed error differences (leaky - LF); no TOST
                e = summarize((piv[k][arm] - piv[k]["LF"]).values, s["identical_arms"])
                r.update({f"d_{k}": e["delta"], f"d_{k}_ci90_lo": e["ci90_lo"],
                          f"d_{k}_ci90_hi": e["ci90_hi"], f"d_{k}_p_nb": e["p_nb"]})
            flags = ["identical_arms"] if s["identical_arms"] else []
            if arm == "KNN-only" and not has_nan and r["max_abs_fold_delta"] > KNN_EXACT_TOL:
                flags.append("STOP: KNN-only nonzero on data without missing values")
            if arm == "Scaling-only" and r["max_abs_fold_delta"] > SCALE_TOL:
                flags.append("INVESTIGATE: scaling-only fold |delta| > 1e-3")
            if arm == "TE-only" and not has_nan and float((dlt["TE-only"] - dlt["Bundle"]).abs().max()) > SCALE_TOL:
                flags.append("INVESTIGATE: TE-only differs from Bundle on data without missing values")
            if arm == "Bundle" and any(s["tost"][b]["equivalent"] != sv["tost"][b]["equivalent"] for b in BOUNDS):
                flags.append("STOP: Bundle verdict differs from the persisted main contrast")
            r.update({"gate_max_abs_diff_lf": drift[(m, "LF")][0], "gate_max_abs_diff_bundle": drift[(m, "Bundle")][0],
                      "meandrift_lf": drift[(m, "LF")][1], "meandrift_bundle": drift[(m, "Bundle")][1],
                      "flags": "; ".join(flags)})
            out.append(r)
        ints = (dlt["Bundle"] - dlt["TE-only"] - dlt["KNN-only"] - dlt["Scaling-only"]).values
        out.append({"dataset": name, "model": m, "arm": "Interaction", "delta_r2": float(ints.mean()),
                    "max_abs_fold_delta": float(np.abs(ints).max()), "flags": ""})  # descriptive, no test
    return out


def stop_on_flags(rows):
    """Raise ``AnalysisStop`` if any summary row carries a STOP flag; INVESTIGATE flags do not stop.

    Parameters
    ----------
    rows : list of dict
        Output of ``cell_summary``.

    Raises
    ------
    AnalysisStop
        Listing the flagged rows.
    """
    hit = [r for r in rows if "STOP" in (r.get("flags") or "")]
    if hit:
        cols = ["dataset", "model", "arm", "delta_r2", "max_abs_fold_delta", "flags"]
        raise AnalysisStop(pd.DataFrame(hit)[cols].to_string(index=False))


def main(argv=None):
    """Run the ablation for the selected datasets and write the outputs."""
    ap = argparse.ArgumentParser(description="Step-wise preprocessing-leakage ablation (GB, RF)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--datasets", nargs="*", default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    refuse_if_stopped(a.out, "stepwise_ablation")
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    udir = a.out / "stepwise_ablation_units"
    fold_all, summ, preds_all = [], [], {}
    try:
        for loader in LOADERS:
            name, X, y, ec = prep(loader)
            if a.datasets and name not in a.datasets:
                continue
            has_nan = bool(X.isna().any().any())
            key = name.replace(" ", "")
            unit = load_unit(udir, key)
            if unit is None:
                folds, preds = cv_arms(X, y, ec, ARMS)
                folds.insert(0, "dataset", name)
                save_unit(udir, key, folds, preds)
            else:
                folds, preds = unit
                print(f"{name}: reusing finished unit {udir / key}.csv")
            drift = gate(folds, ckpt.loc[ckpt["Dataset"] == name].iloc[0], name)
            rows = cell_summary(folds, name, has_nan, drift)
            stop_on_flags(rows)
            summ += rows
            fold_all.append(folds)
            preds_all.update({f"{name}|{k}": v for k, v in preds.items()})
    except AnalysisStop as e:
        halt(a.out, "stepwise_ablation", e)
    pd.concat(fold_all).to_csv(a.out / "stepwise_ablation_folds.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(a.out / "stepwise_ablation_summary.csv", index=False)
    np.savez_compressed(a.out / "stepwise_ablation_preds.npz", **preds_all)
    (a.out / "stepwise_ablation_meta.json").write_text(json.dumps(run_meta({"script": "stepwise_ablation", "bounds": BOUNDS,
                                                                  "datasets": a.datasets or "all"}), indent=2))
    print(s[["dataset", "model", "arm", "delta_r2", "ci90_lo", "ci90_hi", "max_abs_fold_delta", "flags"]]
          .to_string(index=False))
    if s["flags"].fillna("").str.contains("INVESTIGATE").any():
        print("\n*** INVESTIGATE flags raised - examine these rows before interpreting the results")


if __name__ == "__main__":
    main()
