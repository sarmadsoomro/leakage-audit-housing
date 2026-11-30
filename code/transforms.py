"""Preprocessing transforms: target encoding, KNN imputation and min-max scaling.

Target encoding replaces a category with the mean target of its training rows
(Micci-Barreca 2001, without smoothing). ``lf_transforms`` fits every step on
the training rows only (the leakage-free arm). ``step_transforms`` lets any
subset of the three steps be fit on all rows instead (the leaky timing), for
the per-step ablation. Reads nothing; writes nothing.
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler


def oof_target_encode(col, y, k=5, seed=42, return_fallback=False):
    """Out-of-fold target encoding of one column.

    Each row is encoded from the other k-1 inner folds only, so its own
    target never enters its own encoding. Categories absent from the
    inner-training part (and NaN) fall back to that part's mean of y.
    No smoothing.

    Parameters
    ----------
    col : pandas.Series
        Categorical column.
    y : array_like
        Targets aligned with ``col``.
    k : int, optional
        Number of inner folds (default 5).
    seed : int, optional
        ``KFold`` shuffle seed (default 42).
    return_fallback : bool, optional
        Also return the fraction of rows encoded by the fallback.

    Returns
    -------
    pandas.Series or (pandas.Series, float)
        Encoded values with ``col``'s index, and optionally the fallback rate.
    """
    vals = np.asarray(col.values, dtype=object)
    y = np.asarray(y, dtype=float)
    enc = np.empty(len(vals))
    n_fb = 0
    for tr, ho in KFold(k, shuffle=True, random_state=seed).split(vals):
        mp = pd.Series(y[tr]).groupby(vals[tr]).mean()
        mapped = pd.Series(vals[ho]).map(mp)
        n_fb += int(mapped.isna().sum())
        enc[ho] = mapped.fillna(y[tr].mean()).values
    out = pd.Series(enc, index=col.index)
    return (out, n_fb / len(vals)) if return_fallback else out


def lf_transforms(Xtr_r, Xva_r, Xte_r,
                   ytr, enc_cols, knn_k=5, oof_k=None, oof_seed=42):
    """Leakage-free preprocessing: every step is fit on the training rows only.

    Steps, in order: target-encode ``enc_cols`` (unseen categories get the
    training mean), KNN-impute (``knn_k`` neighbours), min-max scale.

    Parameters
    ----------
    Xtr_r, Xva_r, Xte_r : pandas.DataFrame
        Raw training, validation and test features. Modified in place
        (encoded columns replace the originals); pass copies.
    ytr : array_like
        Training targets.
    enc_cols : list of str
        Columns to target-encode.
    knn_k : int, optional
        Neighbours for ``KNNImputer`` (default 5).
    oof_k : int or None, optional
        None (default, the main pipeline): training rows are encoded with the
        training-fold mapping, so each training row's own target is in its
        own encoding. An integer k: training rows are encoded out of fold
        (``oof_target_encode``); validation and test rows still use the
        full training mapping.
    oof_seed : int, optional
        Seed for the out-of-fold split.

    Returns
    -------
    tuple of numpy.ndarray
        Transformed training, validation and test matrices.
    """
    tmp = Xtr_r.copy()
    tmp["__y__"] = ytr
    gm = float(ytr.mean())
    for col in enc_cols:
        if col in Xtr_r.columns:
            mp = tmp.groupby(col)["__y__"].mean()
            nc = col + "_enc"
            if oof_k is None:
                Xtr_r[nc] = Xtr_r[col].map(mp).fillna(gm)
            else:
                Xtr_r[nc] = oof_target_encode(Xtr_r[col], ytr, oof_k, oof_seed)
            Xva_r[nc] = Xva_r[col].map(mp).fillna(gm)
            Xte_r[nc] = Xte_r[col].map(mp).fillna(gm)
            for d in [Xtr_r, Xva_r, Xte_r]:
                d.drop(columns=[col], inplace=True)
    Atr = Xtr_r.values.astype(float)
    Ava = Xva_r.values.astype(float)
    Ate = Xte_r.values.astype(float)
    knn = KNNImputer(n_neighbors=knn_k)
    Atr = knn.fit_transform(Atr)
    Ava = knn.transform(Ava)
    Ate = knn.transform(Ate)
    sc = MinMaxScaler()
    Atr = sc.fit_transform(Atr)
    Ava = sc.transform(Ava)
    Ate = sc.transform(Ate)
    return Atr, Ava, Ate


STEPS = ("te", "knn", "scale")


def step_transforms(X, y, parts, enc_cols, leak=(), knn_k=5, oof_k=None,
                    oof_seed=42):
    """Preprocessing with a per-step choice of fit rows (for the step-wise ablation).

    Steps, in order: target encoding, KNN imputation, min-max scaling, as in
    ``lf_transforms``. A step named in ``leak`` is fit on all n rows in their
    original order with ``fit_transform`` and the result is sliced per part
    (the operations of ``tost_from_paired_folds._leaky_folds``). Any other
    step is fit on ``parts[0]`` and applied to each part separately (the
    operations of ``lf_transforms``). So ``leak=()`` reproduces
    ``lf_transforms`` and ``leak=STEPS`` reproduces the leaky arm, bit for
    bit (checked in ``code/tests``).

    Parameters
    ----------
    X : pandas.DataFrame
        Raw features for all n rows in their original order.
    y : array_like
        Targets for those rows.
    parts : list of numpy.ndarray
        Positional index arrays that partition range(n); ``parts[0]`` holds
        the training rows.
    enc_cols : list of str
        Columns to target-encode.
    leak : iterable of str, optional
        Steps fit on all rows: any of ``"te"``, ``"knn"``, ``"scale"``.
    knn_k : int, optional
        Neighbours for ``KNNImputer`` (default 5).
    oof_k : int or None, optional
        Out-of-fold encoding of the training rows, as in ``lf_transforms``;
        only allowed when ``"te"`` is not in ``leak``.
    oof_seed : int, optional
        Seed for the out-of-fold split.

    Returns
    -------
    list of numpy.ndarray
        One float matrix per part, in the order of ``parts``.

    Raises
    ------
    ValueError
        If ``leak`` names an unknown step, ``oof_k`` is combined with a leaky
        target encoding, or ``parts`` does not partition range(n).
    """
    leak = set(leak)
    if not leak <= set(STEPS):
        raise ValueError(f"unknown step(s) {leak - set(STEPS)}")
    if oof_k is not None and "te" in leak:
        raise ValueError("oof_k applies to train-only target encoding only")
    n = len(X)
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(n)):
        raise ValueError("parts must partition range(n)")
    y = np.asarray(y, dtype=float)

    # 1. target encoding
    if "te" in leak:
        df = X.copy()
        df["Price"] = y
        for col in enc_cols:
            if col in df.columns:
                mp = df.groupby(col)["Price"].mean()
                gm = float(df["Price"].mean())
                df[col + "_enc"] = df[col].map(mp).fillna(gm)
                df.drop(columns=[col], inplace=True)
        full, blocks = df.drop(columns=["Price"]).values.astype(float), None
    else:
        full = None
        ytr = y[parts[0]]
        frames = [X.iloc[p].copy() for p in parts]
        tmp = frames[0].copy()
        tmp["__y__"] = ytr
        gm = float(ytr.mean())
        for col in enc_cols:
            if col in frames[0].columns:
                mp = tmp.groupby(col)["__y__"].mean()
                nc = col + "_enc"
                if oof_k is None:
                    frames[0][nc] = frames[0][col].map(mp).fillna(gm)
                else:
                    frames[0][nc] = oof_target_encode(frames[0][col], ytr, oof_k, oof_seed)
                for d in frames[1:]:
                    d[nc] = d[col].map(mp).fillna(gm)
                for d in frames:
                    d.drop(columns=[col], inplace=True)
        blocks = [d.values.astype(float) for d in frames]

    # 2. KNN imputation, 3. MinMax scaling. ``full`` = all n rows in original order
    # while consecutive steps are leaky, passed on unchanged (no slice/reassemble):
    # KNNImputer's neighbour choice can flip on distance near-ties with the array's
    # memory layout (C vs F), so bitwise identity with the references needs the
    # same arrays. A reassembled array keeps the layout of its blocks, and a sliced
    # block keeps the layout of the array it is sliced from (fancy indexing alone
    # returns C order; the frame path of lf_transforms gives F order).
    for step, make in (("knn", lambda: KNNImputer(n_neighbors=knn_k)),
                       ("scale", MinMaxScaler)):
        if step in leak:
            if full is None:
                full = np.empty((n, blocks[0].shape[1]),
                                order="F" if blocks[0].flags.f_contiguous else "C")
                for p, b in zip(parts, blocks):
                    full[p] = b
            full, blocks = make().fit_transform(full), None
        else:
            if blocks is None:
                blocks = [np.asfortranarray(full[p]) if full.flags.f_contiguous else full[p]
                          for p in parts]
            t = make()
            blocks = [t.fit_transform(blocks[0])] + [t.transform(b) for b in blocks[1:]]
            full = None
    return blocks if blocks is not None else [full[p] for p in parts]
