"""Translate the R^2 equivalence bounds into valuation-error units.

Reads the stored ablation outputs (stepwise_ablation_folds.csv and
stepwise_ablation_summary.csv) and the raw data (median price and SD of log
price); trains nothing.
Per fold k, R2 = 1 - MSE_k / V_k (V_k = held-out log-price variance, same in both arms), so a +b change in R2 is exactly
a drop of b*V_k in log-scale MSE:  dRMSE_bound,k = RMSE_LF,k - sqrt(RMSE_LF,k^2 - b*V_k).
Dollars per property at the median price = median price * dRMSE (the dollar_shift.py formula). MAE: approximation
dMAE_bound ~= dRMSE_bound * MAE_LF/RMSE_LF (labelled). The bound is a chosen criterion, not an assessment standard.

Sign convention (one for every column): difference = leaky arm - LF. An R2 gain of +b at the bound is therefore a
NEGATIVE error difference (bound*_d_* < 0), and an observed leaky arm with lower error has obs_*_d_* < 0.
Observed columns carry the NB-corrected 90% CI as separate _ci90_lo/_ci90_hi columns (no tuples). Inputs differ by
design: the bound uses per-fold V_k (held-out variance); dollar_shift_cv_inputs_d uses the full-data SD(log p).

Reads: data/*.csv, code/outputs/stepwise_ablation_folds.csv, stepwise_ablation_summary.csv.
Writes: code/outputs/margin_translation.csv, margin_translation_meta.json.

Usage (from the repository root):  python -m code.margin_translation [--src DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.stepwise_ablation import BOUNDS, LOADERS, OUT_DIR, prep, run_meta  # noqa: E402


def bound_rmse(rmse, var, b):
    """Exact log-RMSE change equivalent to an R^2 gain of b, per fold.

    Parameters
    ----------
    rmse : array_like
        Leakage-free log-scale RMSE per fold.
    var : array_like
        Held-out log-price variance per fold.
    b : float
        R^2 bound.

    Returns
    -------
    numpy.ndarray
        RMSE - sqrt(RMSE^2 - b * var), positive.
    """
    return rmse - np.sqrt(rmse ** 2 - b * var)


def margin_rows(folds, summ, medians):
    """One row per dataset and model with bound translations and observed differences.

    Parameters
    ----------
    folds : pandas.DataFrame
        ``stepwise_ablation_folds.csv``.
    summ : pandas.DataFrame
        ``stepwise_ablation_summary.csv``.
    medians : dict
        Dataset -> median price, and "<dataset>|sd" -> SD of log price.

    Returns
    -------
    pandas.DataFrame
        Bound translations (log RMSE, percent, dollars, approximate MAE) and,
        per ablation arm, the observed differences with 90% CIs.
    """
    rows = []
    for (ds, m), f in folds[folds.arm == "LF"].groupby(["dataset", "model"]):
        med = medians[ds]
        r = {"dataset": ds, "model": m, "median_price": med, "lf_r2_cv_mean": f.r2.mean(),
             "lf_rmse_log_mean": f.rmse_log.mean(), "lf_mae_log_mean": f.mae_log.mean(),
             "lf_mae_price_mean": f.mae_price.mean()}
        for b in BOUNDS:
            d = -bound_rmse(f.rmse_log.values, f.var_log.values, b)  # leaky - LF at the bound (< 0)
            r.update({f"bound{b}_d_rmse_log": d.mean(), f"bound{b}_d_rmse_log_min": d.min(),
                      f"bound{b}_d_rmse_log_max": d.max(), f"bound{b}_pct": 100 * d.mean(),
                      f"bound{b}_dollars": med * d.mean(),
                      f"bound{b}_d_mae_log_approx": float(np.mean(d * f.mae_log.values / f.rmse_log.values))})
        for _, s in summ[(summ.dataset == ds) & (summ.model == m) & (summ.arm != "Interaction")].iterrows():
            a = s.arm
            r[f"obs_{a}_d_r2"] = s.delta_r2
            r[f"obs_{a}_identical_arms"] = s.identical_arms
            for k in ("rmse_log", "mae_log", "rmse_price", "mae_price"):
                r.update({f"obs_{a}_d_{k}": s[f"d_{k}"], f"obs_{a}_d_{k}_ci90_lo": s[f"d_{k}_ci90_lo"],
                          f"obs_{a}_d_{k}_ci90_hi": s[f"d_{k}_ci90_hi"]})
            r.update({f"obs_{a}_dollars_rmse": med * s.d_rmse_log,  # median price x log dRMSE (linear, so CI x med)
                      f"obs_{a}_dollars_rmse_ci90_lo": med * s.d_rmse_log_ci90_lo,
                      f"obs_{a}_dollars_rmse_ci90_hi": med * s.d_rmse_log_ci90_hi})
        # dollar_shift.py formula with CV inputs (replaces holdout GB R2): med*SD*(sqrt(1-R2)-sqrt(1-R2-dR2)).
        # dollar_shift.py reports that magnitude as positive; here it is negated to the leaky - LF convention.
        r2, dlt = r["lf_r2_cv_mean"], r.get("obs_Bundle_d_r2", np.nan)
        r["dollar_shift_cv_inputs_d"] = -med * medians[ds + "|sd"] * (np.sqrt(1 - r2) - np.sqrt(1 - r2 - dlt))
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    """Compute the translation table and write it with its metadata."""
    ap = argparse.ArgumentParser(description="Translate the R^2 bounds into valuation-error units")
    ap.add_argument("--src", type=Path, default=OUT_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    folds = pd.read_csv(a.src / "stepwise_ablation_folds.csv")
    summ = pd.read_csv(a.src / "stepwise_ablation_summary.csv")
    medians = {}
    for loader in LOADERS:  # median price and SD(log p) over the full data, as dollar_shift.py
        name, _, y, _ = prep(loader)
        if name in set(folds.dataset):
            medians[name], medians[name + "|sd"] = float(np.exp(np.median(y))), float(pd.Series(y).std())
    out = margin_rows(folds, summ, medians)
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out / "margin_translation.csv", index=False)
    (a.out / "margin_translation_meta.json").write_text(json.dumps(run_meta({"script": "margin_translation"}), indent=2))
    print(out.filter(regex="dataset|model|bound0.01|obs_Bundle_d_r2|dollar_shift").round(5).T.to_string())


if __name__ == "__main__":
    main()
