#!/usr/bin/env python3
"""Protocol robustness for the target-encoding leakage result (GB/RF).

Re-runs the paired 10-fold leaky-vs-clean comparison under two protocols that
remove shortcuts of the main pipeline, then applies the TOST (Schuirmann 1987;
Lakens 2017) with the Nadeau & Bengio (2003) corrected SE at +-0.01 R^2:

  train_trim  The 1st/99th-percentile price trim is computed on each training
              fold only (main pipeline: once on the full dataset, before any
              split). Training rows outside the fold's bounds are dropped; every
              held-out row is scored.
  grouped     Folds are grouped by property (GroupKFold), so a house sold twice
              never sits on both sides of a split. Ames has no repeat sales, so
              this protocol equals the main one there and is skipped.
  kfold       The main protocol itself under other KFold seeds, to show
              how much the delta moves with the partition alone.

Leaky arm, both protocols: encoder/imputer/scaler fit on every row the fold
can see (its training rows plus its held-out rows) -- the same definition as
the main leaky arm, where that set is the whole dataset. The NB ratio uses
the mean actual fold sizes, because trimming makes training folds unequal.

Reads: data/*.csv.  Writes: code/outputs/robustness_protocols.csv.

Usage (from the repository root):  python -m code.robustness
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import MinMaxScaler

from .config import N_SPLITS, OUTPUT_DIR, SEED
from .data import load_ames, load_kc, load_melb
from .statistics import tost_sensitivity_sweep
from .tost_from_paired_folds import _gb, _rf
from .transforms import lf_transforms

LOADERS = {"Melbourne": load_melb, "Ames": load_ames, "King County": load_kc}
KFOLD_SEEDS = (1, 2, 3, 4)  # headline uses SEED (42)


def leaky_transforms(Xf_r, Xv_r, yf, yv, enc_cols):
    """Leaky preprocessing within one fold: encode, impute and scale fit on training plus held-out rows.

    Parameters
    ----------
    Xf_r, Xv_r : pandas.DataFrame
        Raw training and held-out features.
    yf, yv : array_like
        Training and held-out targets (both used by the target encoding).
    enc_cols : list of str
        Columns to target-encode.

    Returns
    -------
    tuple of numpy.ndarray
        Transformed training and held-out matrices.
    """
    Xall = pd.concat([Xf_r, Xv_r])
    yall = np.concatenate([yf, yv])
    tmp = Xall.copy()
    tmp["__y__"] = yall
    gm = float(yall.mean())
    Xf_r, Xv_r = Xf_r.copy(), Xv_r.copy()
    for col in enc_cols:
        mp = tmp.groupby(col)["__y__"].mean()
        for d in (Xf_r, Xv_r):
            d[col + "_enc"] = d[col].map(mp).fillna(gm)
            d.drop(columns=[col], inplace=True)
    Af, Av = Xf_r.values.astype(float), Xv_r.values.astype(float)
    knn = KNNImputer(n_neighbors=5).fit(np.vstack([Af, Av]))
    Af, Av = knn.transform(Af), knn.transform(Av)
    sc = MinMaxScaler().fit(np.vstack([Af, Av]))
    return sc.transform(Af), sc.transform(Av)


def run(job):
    """Run one (dataset, protocol, seed) job.

    Parameters
    ----------
    job : tuple
        (dataset name, protocol in {"train_trim", "grouped", "kfold"}, seed).

    Returns
    -------
    list of dict
        One row per model (GB, RF) with clean and leaky mean R^2, delta, SE,
        TOST p and verdict at 0.01, and the uncorrected paired p.
    """
    name, protocol, seed = job
    df, dc, enc_cols, meta = LOADERS[name](trim=(protocol != "train_trim"))
    groups = pd.Series(meta["groups"])
    repeat_rows = int((groups.map(groups.value_counts()) > 1).sum())
    df = df.drop(columns=[dc])
    X = df.drop(columns=["Price"]).reset_index(drop=True)
    y = df["Price"].values.astype(float)

    if protocol == "grouped":
        splits = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed).split(
            X, groups=meta["groups"])
    else:
        splits = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed).split(X)

    scores = {m: {"clean": [], "leaky": []} for m in ("GB", "RF")}
    n_tr, n_te = [], []
    for tri, vai in splits:
        if protocol == "train_trim":
            lo, hi = np.quantile(y[tri], [0.01, 0.99])
            tri = tri[(y[tri] >= lo) & (y[tri] <= hi)]
        Xf_r, Xv_r, yf, yv = X.iloc[tri], X.iloc[vai], y[tri], y[vai]
        n_tr.append(len(tri)); n_te.append(len(vai))
        Xf_c, Xv_c, _ = lf_transforms(Xf_r.copy(), Xv_r.copy(), Xv_r.copy(), yf, enc_cols)
        Xf_k, Xv_k = leaky_transforms(Xf_r, Xv_r, yf, yv, enc_cols)
        for m, make in (("GB", _gb), ("RF", _rf)):
            scores[m]["clean"].append(r2_score(yv, make().fit(Xf_c, yf).predict(Xv_c)))
            scores[m]["leaky"].append(r2_score(yv, make().fit(Xf_k, yf).predict(Xv_k)))

    rows = []
    for m, s in scores.items():
        c, k = np.array(s["clean"]), np.array(s["leaky"])
        d = k - c
        res = tost_sensitivity_sweep(d, float(d.mean()), bounds=(0.01,),
                                     n_train=int(np.mean(n_tr)), n_test=int(np.mean(n_te)))[0.01]
        rows.append({
            "dataset": name, "protocol": protocol, "seed": seed, "model": m, "n": len(X),
            "repeat_sale_rows": repeat_rows,
            "clean_r2": round(float(c.mean()), 4), "leaky_r2": round(float(k.mean()), 4),
            "delta": res["delta"], "se": res["se"], "p_tost": res["p_tost"],
            "equivalent": res["is_equivalent"],
            "p_paired": round(float(stats.ttest_rel(k, c).pvalue), 4),
        })
    return rows


def main():
    """Run every protocol for every dataset in parallel and write the CSV."""
    jobs = [(n, p, SEED) for n in LOADERS for p in ("train_trim", "grouped")
            if not (n == "Ames" and p == "grouped")]
    jobs += [(n, "kfold", s) for n in LOADERS for s in KFOLD_SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "robustness_protocols.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
