"""Calibration figure: mean GB residual (predicted − actual log-price) by
actual-price quartile on the holdout test set of the main experiment.

Refits the main experiment's leakage-free holdout GB (same split, transforms
and hyperparameters) and asserts its R² equals the checkpoint's GB_R2, so the
figure cannot drift from the pipeline.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: code/outputs/figures/12_calibration.png.

Usage (from the repository root):  python -m code.calibration_figure
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from .config import CHECKPOINT_PATH, SEED
from .data import load_melb, load_ames, load_kc
from .transforms import lf_transforms
from .figures import FIGURES_DIR


def holdout_residuals(loader):
    """Refit the leakage-free holdout GB for one dataset.

    Parameters
    ----------
    loader : callable
        One of the ``data.load_*`` functions.

    Returns
    -------
    tuple
        (dataset name, test log prices, test predictions).
    """
    df, dc, ec, meta = loader()
    df_nd = df.drop(columns=[dc]) if dc and dc in df.columns else df
    X, y = df_nd.drop(columns=["Price"]), df_nd["Price"].values.astype(float)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=SEED)
    Xtr, Xva, Xte = lf_transforms(Xtr.copy(), Xva.copy(), Xte.copy(), ytr, ec)
    gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                   max_depth=5, subsample=0.8, random_state=SEED)
    pred = gb.fit(Xtr, ytr).predict(Xte)
    return meta["name"], yte, pred


def main():
    """Draw the three-panel calibration figure."""
    ckpt = pd.read_csv(CHECKPOINT_PATH).set_index("Dataset")["GB_R2"]
    runs = sorted((holdout_residuals(ld) for ld in (load_melb, load_ames, load_kc)),
                  key=lambda r: r[0])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (name, yte, pred), col in zip(axes, runs, ("#d62728", "#ff7f0e", "#2ca02c")):
        r2 = round(r2_score(yte, pred), 4)
        assert abs(r2 - ckpt[name]) < 1e-4, f"{name}: R2 {r2} != checkpoint {ckpt[name]}"
        q = pd.qcut(yte, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        g = pd.Series(pred - yte).groupby(q, observed=True)
        ax.bar(g.mean().index, g.mean(), yerr=g.std(), capsize=4,
               color=col, alpha=0.85, edgecolor="black")
        ax.axhline(0, color="grey", ls="--", lw=1)
        ax.set_title(f"{name}\n$R^2$ = {r2:.3f}", fontweight="bold")
        ax.set_xlabel("Price Quartile")
        ax.grid(axis="y", ls=":", alpha=0.5)
        print(name, r2, g.mean().round(3).to_dict())
    axes[0].set_ylabel("Mean Residual (log-price)")
    fig.suptitle("Model Calibration: Mean GB Residual by Actual Price Quartile",
                 fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "12_calibration.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved:", out)


if __name__ == "__main__":
    main()
