"""Rescaling control: how much R^2 moves when leakage-free features are affinely rescaled.

Leakage-free arm only, six GB/RF cells, headline folds. Per fold the LF features (train and held-out) are mapped
x'_j = a_j x_j + b_j, a_j ~ U(0.5, 2.0), b_j ~ U(-0.5, 0.5), independent per feature from default_rng(map seed),
map seeds {0, 1, 2}, same map in every fold. dR2 = R2(rescaled) - R2(LF): the numerical-noise reference for the
ablation results (GB is not affine-invariant in practice). Diagnostic only: no TOST, no p-value.

Reads: data/*.csv.
Writes: code/outputs/rescale_control.csv, rescale_control_meta.json.

Usage (from the repository root):  python -m code.rescale_control [--out DIR] [--datasets Ames ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.stepwise_ablation import LOADERS, N_SPLITS, OUT_DIR, SEED, _gb, _rf, prep, run_meta  # noqa: E402
from code.transforms import step_transforms  # noqa: E402

MAP_SEEDS = (0, 1, 2)
A_RANGE, B_RANGE = (0.5, 2.0), (-0.5, 0.5)


def affine_map(p, seed):
    """Random per-feature affine map for one seed.

    Parameters
    ----------
    p : int
        Number of features.
    seed : int
        Seed for ``numpy.random.default_rng``.

    Returns
    -------
    tuple of numpy.ndarray
        (a ~ U(0.5, 2.0), b ~ U(-0.5, 0.5)), each of length p.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(*A_RANGE, p), rng.uniform(*B_RANGE, p)


def control_folds(X, y, ec, maps, n_splits=N_SPLITS):
    """R^2 of the leakage-free arm and of its rescaled copies, per fold.

    Parameters
    ----------
    X : pandas.DataFrame
        Raw features.
    y : numpy.ndarray
        Log prices.
    ec : list of str
        Columns to target-encode.
    maps : dict
        Label -> (a, b) from ``affine_map``; the same map is used in every fold.
    n_splits : int, optional
        Number of folds.

    Returns
    -------
    pandas.DataFrame
        One row per model, map and fold: r2_lf, r2_rescaled, delta_r2.
    """
    rows = []
    for fi, (tri, vai) in enumerate(KFold(n_splits, shuffle=True, random_state=SEED).split(X)):
        Xf, Xv = step_transforms(X, y, [tri, vai], ec, ())
        for m, make in (("GB", _gb), ("RF", _rf)):
            r2_lf = r2_score(y[vai], make().fit(Xf, y[tri]).predict(Xv))
            for lab, (a, b) in maps.items():
                r2_rs = r2_score(y[vai], make().fit(Xf * a + b, y[tri]).predict(Xv * a + b))
                rows.append({"model": m, "map_seed": lab, "fold": fi, "r2_lf": r2_lf, "r2_rescaled": r2_rs,
                             "delta_r2": r2_rs - r2_lf})
    return pd.DataFrame(rows)


def main(argv=None):
    """Run the control for the selected datasets and write the outputs."""
    ap = argparse.ArgumentParser(description="Affine rescaling control (GB, RF)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--datasets", nargs="*", default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    out = []
    for loader in LOADERS:
        name, X, y, ec = prep(loader)
        if a.datasets and name not in a.datasets:
            continue
        p = X.shape[1]  # target encoding replaces each encoded column with one column
        f = control_folds(X, y, ec, {s: affine_map(p, s) for s in MAP_SEEDS})
        f.insert(0, "dataset", name)
        out.append(f)
    df = pd.concat(out)
    df.to_csv(a.out / "rescale_control.csv", index=False)
    (a.out / "rescale_control_meta.json").write_text(json.dumps(run_meta(
        {"script": "rescale_control", "map_seeds": MAP_SEEDS, "a_range": A_RANGE, "b_range": B_RANGE,
         "datasets": a.datasets or "all"}), indent=2))
    print(df.groupby(["dataset", "model"])["delta_r2"].agg(["mean", lambda s: s.abs().max()]).to_string())


if __name__ == "__main__":
    main()
