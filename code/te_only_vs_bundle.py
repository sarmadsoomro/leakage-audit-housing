"""Largest per-fold gap between the TE-only and Bundle ablation arms, per dataset and model.

max over folds of |R^2(TE-only) - R^2(Bundle)|, which equals
max |dR^2(TE-only) - dR^2(Bundle)| since the LF arm cancels. Shows how much of
the bundle effect target encoding alone accounts for. Trains nothing.

Reads: code/outputs/stepwise_ablation_folds.csv.
Writes: code/outputs/te_only_vs_bundle.csv.

Usage (from the repository root):  python -m code.te_only_vs_bundle
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "outputs"


def main():
    """Compute the per-cell maximum and write the CSV."""
    f = pd.read_csv(OUT / "stepwise_ablation_folds.csv")
    p = f.pivot_table(index=["dataset", "model", "fold"], columns="arm", values="r2")
    d = (p["TE-only"] - p["Bundle"]).abs().groupby(["dataset", "model"]).max().rename("max_abs_te_minus_bundle")
    d.to_csv(OUT / "te_only_vs_bundle.csv")
    print(d.to_string())


if __name__ == "__main__":
    main()
