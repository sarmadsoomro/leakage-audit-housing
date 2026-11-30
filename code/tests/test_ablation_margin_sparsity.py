"""Tests for step_transforms, the step-wise ablation, the margin translation, the sparsity sweep and the ANN scaling-only features.

Tests marked with ``skipif`` need the raw Melbourne file in data/.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

import code.tost_from_paired_folds as tpf
from code.config import SEED
from code.stepwise_ablation import fold_metrics
from code.margin_translation import bound_rmse
from code.category_sparsity_sweep import split_categories, split_factor
from code.transforms import STEPS, lf_transforms, step_transforms

EC = ["cat"]


def _data(n=240, nan=True, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "cat": rng.choice([f"c{i}" for i in range(12)], n),
                       "b": rng.normal(size=n) * 50, "Price": rng.normal(12, 0.4, n)})
    if nan:
        df.loc[rng.random(n) < 0.2, "a"] = np.nan
        df.loc[rng.random(n) < 0.1, "b"] = np.nan
    X = df.drop(columns=["Price"]).reset_index(drop=True)
    return df, X, df["Price"].values.astype(float)


def _cv_parts(n):
    return list(KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)))


def _holdout_parts(n):
    tr, tmp = train_test_split(np.arange(n), test_size=0.40, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
    return [tr, va, te]


def test_no_leak_flags_reproduce_lf_transforms_bitwise():
    _, X, y = _data()
    for tri, vai in _cv_parts(len(X)):
        ref = lf_transforms(X.iloc[tri].copy(), X.iloc[vai].copy(), X.iloc[vai].copy(), y[tri], EC)
        got = step_transforms(X, y, [tri, vai], EC, ())
        assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


def test_oof_flag_reproduces_lf_transforms_oof_bitwise():
    _, X, y = _data()
    for tri, vai in _cv_parts(len(X)):
        ref = lf_transforms(X.iloc[tri].copy(), X.iloc[vai].copy(), X.iloc[vai].copy(), y[tri], EC, oof_k=5, oof_seed=SEED)
        got = step_transforms(X, y, [tri, vai], EC, (), oof_k=5, oof_seed=SEED)
        assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


class _Capture:
    seen = []

    def fit(self, X, y):
        _Capture.seen.append(np.array(X))
        return self

    def predict(self, X):
        _Capture.seen.append(np.array(X))
        return np.zeros(len(X))


def test_all_leak_flags_reproduce_leaky_folds_bitwise(monkeypatch):
    df, X, y = _data()
    monkeypatch.setattr(tpf, "_gb", _Capture)
    monkeypatch.setattr(tpf, "_rf", _Capture)
    monkeypatch.setattr(tpf, "N_SPLITS", 5)
    _Capture.seen = []
    tpf._leaky_folds(df, EC)
    seen = _Capture.seen  # per fold: GB fit, GB predict, RF fit, RF predict
    for i, (tri, vai) in enumerate(_cv_parts(len(X))):
        got = step_transforms(X, y, [tri, vai], EC, STEPS)
        assert np.array_equal(got[0], seen[4 * i]) and np.array_equal(got[1], seen[4 * i + 1])


def test_knn_only_equals_lf_on_nan_free_data():
    _, X, y = _data(nan=False)
    for parts in [list(p) for p in _cv_parts(len(X))] + [_holdout_parts(len(X))]:
        lf = step_transforms(X, y, parts, EC, ())
        kn = step_transforms(X, y, parts, EC, ("knn",))
        assert all(np.array_equal(a, b) for a, b in zip(lf, kn))


def test_category_split_keeps_n_balanced_seeded_and_nan():
    col = pd.Series(["x"] * 23 + ["y"] * 10 + [None] * 3 + ["z"] * 4)
    out = split_categories(col, 4, seed=7)
    assert len(out) == len(col) and out.isna().sum() == 3 and out[col.isna()].isna().all()
    for c in ("x", "y", "z"):
        sizes = out[col == c].value_counts()
        assert sizes.index.str.startswith(c + "|").all() and len(sizes) == min(4, (col == c).sum())
        assert sizes.max() - sizes.min() <= 1          # balanced
    assert out.equals(split_categories(col, 4, seed=7))  # function of seed and rows only (no y argument)
    assert not out.equals(split_categories(col, 4, seed=8))
    assert split_categories(col, 1, seed=7).equals(col)  # native level untouched


def test_split_factor_matches_planned_grid():
    melb = pd.Series(np.resize(np.arange(345), 26711))   # 345 categories, n = 26711 (mean 77.4)
    assert [split_factor(melb, s) for s in ("native", 50, 20, 10, 5, 2)] == [1, 2, 4, 8, 15, 39]
    ames = pd.Series(np.resize(np.arange(28), 2868))     # mean 102.4
    assert [split_factor(ames, s) for s in ("native", 50, 20, 10, 5, 2)] == [1, 2, 5, 10, 20, 51]
    kc = pd.Series(np.resize(np.arange(70), 21179))      # mean 302.6
    assert [split_factor(kc, s) for s in ("native", 50, 20, 10, 5, 2)] == [1, 6, 15, 30, 61, 151]


def test_margin_identity_r2_change_equals_mse_drop_of_b_var():
    rng = np.random.default_rng(1)
    y = rng.normal(12, 0.4, 500)
    pred = y + rng.normal(0, 0.2, 500)
    m = fold_metrics(y, pred)
    b = 0.01
    d = bound_rmse(m["rmse_log"], m["var_log"], b)
    c = (m["rmse_log"] - d) / m["rmse_log"]             # shrink residuals to the bound's RMSE
    pred2 = y + (pred - y) * c
    assert abs((r2_score(y, pred2) - r2_score(y, pred)) - b) < 1e-12


def test_fold_metrics_back_transform():
    y = np.log(np.array([100.0, 200.0, 400.0]))
    p = np.log(np.array([110.0, 180.0, 400.0]))
    m = fold_metrics(y, p)
    assert np.isclose(m["mae_price"], 10.0) and np.isclose(m["rmse_price"], np.sqrt(500 / 3))
    assert np.isclose(m["median_price"], 200.0) and np.isclose(m["var_log"], np.var(y)) and m["n_test"] == 3


def test_ann_holdout_lf_features_match_headline_route_bitwise():
    from code.ann_scaling_only import holdout_features
    _, X, y = _data()
    Xtr_r, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, random_state=SEED)
    Xva_r, Xte_r, _, _ = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=SEED)
    ref = lf_transforms(Xtr_r.copy(), Xva_r.copy(), Xte_r.copy(), ytr, EC)   # run_main_experiment._run_main_block route
    got, _ = holdout_features(X, y, EC, ())
    assert all(np.array_equal(a, b) for a, b in zip(got, ref))
    sc, _ = holdout_features(X, y, EC, ("scale",))
    assert not np.array_equal(sc[2], ref[2])              # scaling-only arm differs (scaler sees all rows)


def test_rescale_control_identity_map_reproduces_lf_arm():
    from code.stepwise_ablation import cv_arms
    from code.rescale_control import affine_map, control_folds
    _, X, y = _data()
    p = X.shape[1]
    a, b = affine_map(p, 0)
    assert a.shape == (p,) and (a >= 0.5).all() and (a <= 2.0).all() and (np.abs(b) <= 0.5).all()
    f = control_folds(X, y, EC, {"identity": (np.ones(p), np.zeros(p))}, n_splits=5)
    lf, _ = cv_arms(X, y, EC, {"LF": ()}, n_splits=5)
    gb, rf = f[f.model == "GB"], f[f.model == "RF"]
    assert (gb.delta_r2 == 0).all()                       # GB is bit-reproducible: exact
    assert (rf.delta_r2.abs() <= 1e-12).all()             # RF with n_jobs=-1 is not bit-reproducible
    assert np.array_equal(gb.r2_lf.values, lf[lf.model == "GB"].sort_values("fold").r2.values)


# --- Memory layout, end-to-end summaries, stop conditions and unit files ---

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from sklearn.impute import KNNImputer  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

DATA_MELB = Path(__file__).resolve().parents[2] / "data" / "Melbourne_housing_FULL.csv"


def _full_te(X, y, ec):
    """Full-data target encoding, the TE block of tost_from_paired_folds._leaky_folds."""
    df = X.copy()
    df["Price"] = y
    for col in ec:
        mp = df.groupby(col)["Price"].mean()
        df[col + "_enc"] = df[col].map(mp).fillna(float(df["Price"].mean()))
        df.drop(columns=[col], inplace=True)
    return df.drop(columns=["Price"])


def _train_te(X, y, parts, ec):
    """Training-fold target encoding per part (the TE block of lf_transforms), as DataFrames."""
    frames = [X.iloc[p].copy() for p in parts]
    tmp = frames[0].copy()
    tmp["__y__"] = y[parts[0]]
    gm = float(y[parts[0]].mean())
    for col in ec:
        mp = tmp.groupby(col)["__y__"].mean()
        for d in frames:
            d[col + "_enc"] = d[col].map(mp).fillna(gm)
            d.drop(columns=[col], inplace=True)
    return frames


def _fit_train_apply(blocks, make):
    t = make()
    return [t.fit_transform(blocks[0])] + [t.transform(b) for b in blocks[1:]]


@pytest.mark.skipif(not DATA_MELB.exists(), reason="Melbourne data not present")
def test_te_only_knn_input_layout_matches_lf_on_melbourne_slice():
    """With y constant, full-data and training-fold encodings are equal exactly, so TE-only must equal LF bit
    for bit. This fails if TE-only feeds KNN a C-ordered block while LF feeds it an F-ordered one."""
    from code.data import load_melb
    from code.stepwise_ablation import prep
    _, X, _, ec = prep(load_melb)
    Xs = X.iloc[:1000].reset_index(drop=True)
    assert Xs.isna().any().any()                              # KNN must actually impute
    yc = np.full(len(Xs), 12.0)
    tri, vai = next(KFold(10, shuffle=True, random_state=SEED).split(Xs))
    lf = step_transforms(Xs, yc, [tri, vai], ec, ())
    te = step_transforms(Xs, yc, [tri, vai], ec, ("te",))
    assert all(np.array_equal(a, b) for a, b in zip(lf, te))


def test_heldout_target_enters_only_the_intended_arms():
    """Per-arm step placement: perturbing held-out y changes only arms with a leaky TE step."""
    _, X, y = _data()
    tri, vai = _cv_parts(len(X))[0]
    y2 = y.copy()
    y2[vai] += 5.0
    arms = {"LF": ((), None), "TE-only": (("te",), None), "KNN-only": (("knn",), None),
            "Scaling-only": (("scale",), None), "Bundle": (STEPS, None), "LF-OOF": ((), 5)}
    for arm, (leak, oof) in arms.items():
        a = step_transforms(X, y, [tri, vai], EC, leak, oof_k=oof, oof_seed=SEED)
        b = step_transforms(X, y2, [tri, vai], EC, leak, oof_k=oof, oof_seed=SEED)
        same = all(np.array_equal(u, v) for u, v in zip(a, b))
        assert same == (arm not in ("TE-only", "Bundle")), arm


def test_te_only_matches_manual_construction():
    """TE-only = full-data TE, then KNN and MinMax fit on the training rows (frame route, as lf_transforms)."""
    _, X, y = _data()
    for tri, vai in _cv_parts(len(X)):
        enc = _full_te(X, y, EC)
        blocks = [enc.iloc[p].values.astype(float) for p in (tri, vai)]
        ref = _fit_train_apply(_fit_train_apply(blocks, lambda: KNNImputer(n_neighbors=5)), MinMaxScaler)
        got = step_transforms(X, y, [tri, vai], EC, ("te",))
        assert all(np.array_equal(a, b) for a, b in zip(got, ref))


def test_knn_only_with_nan_matches_manual_construction():
    """KNN-only = training-fold TE, KNN fit on all n rows (original order), MinMax fit on training rows."""
    _, X, y = _data()
    for tri, vai in _cv_parts(len(X)):
        frames = _train_te(X, y, [tri, vai], EC)
        full = pd.concat(frames).sort_index().values.astype(float)
        full = KNNImputer(n_neighbors=5).fit_transform(full)
        ref = _fit_train_apply([full[tri], full[vai]], MinMaxScaler)
        got = step_transforms(X, y, [tri, vai], EC, ("knn",))
        assert all(np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(got, ref))


def test_scaling_only_cv_matches_manual_construction():
    """Scaling-only (CV) = training-fold TE and KNN, then MinMax fit on all n rows."""
    _, X, y = _data()
    differs = []
    for tri, vai in _cv_parts(len(X)):
        frames = _train_te(X, y, [tri, vai], EC)
        b = _fit_train_apply([d.values.astype(float) for d in frames], lambda: KNNImputer(n_neighbors=5))
        full = np.empty((len(X), b[0].shape[1]))
        full[tri], full[vai] = b
        sc = MinMaxScaler().fit(full)
        got = step_transforms(X, y, [tri, vai], EC, ("scale",))
        assert np.array_equal(got[0], sc.transform(b[0])) and np.array_equal(got[1], sc.transform(b[1]))
        differs.append(not np.array_equal(got[1], step_transforms(X, y, [tri, vai], EC, ())[1]))
    assert any(differs)              # the scaler saw the held-out rows (equal to LF only if they lie in the train range)


def test_identical_arms_flag_for_gb_exact_and_rf_residue():
    from code.stepwise_ablation import summarize
    for d in (np.zeros(10), np.r_[4.4e-16, np.zeros(9)], np.random.default_rng(0).normal(0, 2e-16, 10)):
        s = summarize(d)
        assert s["identical_arms"]
        assert all(np.isnan(s[k]) for k in ("se", "t_nb", "p_nb", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi"))
        assert all(np.isnan(v["p_tost"]) and np.isnan(v["equivalent"]) for v in s["tost"].values())
    s = summarize(np.linspace(-1e-3, 2e-3, 10))               # a real difference keeps its inference
    assert not s["identical_arms"] and np.isfinite(s["p_nb"]) and s["tost"][0.01]["equivalent"] in (True, False)


def test_cell_summary_flags_identical_arms_with_nan_p():
    from code.stepwise_ablation import ARMS, cell_summary
    rng = np.random.default_rng(3)
    rows = []
    for m in ("GB", "RF"):
        base = rng.normal(0.85, 0.01, 10)
        for arm in ARMS:
            if arm in ("LF", "KNN-only"):
                r2 = base + (4e-16 if (m == "RF" and arm == "KNN-only") else 0.0) * (np.arange(10) == 0)
            else:
                r2 = base + rng.normal(0.001, 0.002, 10)
            for fi in range(10):
                rows.append({"model": m, "arm": arm, "fold": fi, "r2": r2[fi],
                             **{k: 0.2 + 0.01 * rng.random() for k in ("rmse_log", "mae_log", "rmse_price", "mae_price")}})
    folds = pd.DataFrame(rows)
    knn_rows = folds.arm == "KNN-only"
    for k in ("rmse_log", "mae_log", "rmse_price", "mae_price"):  # KNN-only errors identical to LF
        folds.loc[knn_rows, k] = folds.loc[folds.arm == "LF", k].values
    drift = {(m, a): (0.0, 0.0, folds.query("model == @m and arm == @a").sort_values("fold").r2.values)
             for m in ("GB", "RF") for a in ("LF", "Bundle")}
    out = pd.DataFrame(cell_summary(folds, "Toy", True, drift))
    knn = out[out.arm == "KNN-only"]
    assert knn.identical_arms.all() and knn["flags"].str.contains("identical_arms").all()
    assert knn.p_nb.isna().all() and knn["p_tost_0.01"].isna().all() and knn["d_rmse_log_p_nb"].isna().all()
    other = out[out.arm.isin(["TE-only", "Bundle"])]
    assert (~other.identical_arms.astype(bool)).all() and other.p_nb.notna().all()


def test_summarize_level_averages_reps_before_inference():
    from scipy import stats
    from code.category_sparsity_sweep import summarize_level
    d = {0: np.array([0.010, 0.020, 0.000]), 1: np.array([0.030, 0.000, 0.010])}   # Bundle - LF per rep x fold
    rows = []
    for rep, dd in d.items():
        for fi in range(3):
            for arm, v in (("LF", 0.80), ("LF-OOF", 0.80), ("Bundle", 0.80 + dd[fi])):
                rows.append({"model": "GB", "rep_seed": rep, "fold": fi, "arm": arm, "r2": v})
    r = [x for x in summarize_level(pd.DataFrame(rows), 3) if x["contrast"] == "Bundle-LF"][0]
    dm = np.array([0.020, 0.010, 0.005])                       # per-fold mean over reps, by hand
    se = np.sqrt((1 / 3 + 1 / 2) * np.var(dm, ddof=1))         # NB ratio 1/(k-1) with k = 3
    assert np.isclose(r["delta_r2"], dm.mean()) and np.isclose(r["se_nb"], se)
    assert np.isclose(r["ci90_lo"], dm.mean() - stats.t.ppf(0.95, 2) * se)
    assert np.isclose(r["across_rep_sd"], np.std([0.010, 0.040 / 3], ddof=1))
    assert r["n_reps"] == 2 and r["class_0.01"] == "Inconclusive" and not r["identical_arms"]


def test_classify_three_classes_and_identical():
    from code.category_sparsity_sweep import classify
    eq = {"tost": {0.01: {"equivalent": True}}, "ci90_lo": -0.002}
    matters = {"tost": {0.01: {"equivalent": False}}, "ci90_lo": 0.012}
    inconc = {"tost": {0.01: {"equivalent": False}}, "ci90_lo": 0.004}
    ident = {"tost": {0.01: {"equivalent": float("nan")}}, "ci90_lo": float("nan"), "identical_arms": True}
    assert [classify(s) for s in (eq, matters, inconc, ident)] == \
        ["Equivalent", "Leakage matters", "Inconclusive", "identical_arms"]


def test_gate_raises_on_checkpoint_disagreement():
    from code.stepwise_ablation import FOLD_ATOL, AnalysisStop, gate
    base = np.linspace(0.80, 0.85, 10)
    rows = [{"model": m, "arm": a, "fold": i, "r2": base[i]} for m in ("GB", "RF") for a in ("LF", "Bundle")
            for i in range(10)]
    ck = {f"cv_{m}_{s}folds": str(base.tolist()) for m in ("gb", "rf") for s in ("", "lk_")}
    gate(pd.DataFrame(rows), ck, "Toy")                         # agrees: no raise
    ck["cv_rf_lk_folds"] = str((base + 2 * FOLD_ATOL).tolist())
    with pytest.raises(AnalysisStop):
        gate(pd.DataFrame(rows), ck, "Toy")


def test_stop_flag_raises_and_halt_writes_marker_and_exits_2(tmp_path):
    from code.stepwise_ablation import AnalysisStop, halt, refuse_if_stopped, stop_on_flags
    ok = [{"dataset": "T", "model": "GB", "arm": "Scaling-only", "delta_r2": 0.0, "max_abs_fold_delta": 0.004,
           "flags": "INVESTIGATE: scaling-only fold |delta| > 1e-3"}]
    stop_on_flags(ok)                                           # INVESTIGATE does not stop
    bad = ok + [{**ok[0], "arm": "KNN-only", "flags": "STOP: KNN-only nonzero on data without missing values"}]
    with pytest.raises(AnalysisStop) as e:
        stop_on_flags(bad)
    with pytest.raises(SystemExit) as ex:
        halt(tmp_path, "stepwise_ablation", e.value)
    assert ex.value.code == 2 and "KNN-only" in (tmp_path / "stepwise_ablation_STOP.txt").read_text()
    assert [p.name for p in tmp_path.iterdir()] == ["stepwise_ablation_STOP.txt"]
    with pytest.raises(SystemExit):
        refuse_if_stopped(tmp_path, "stepwise_ablation")


def test_units_roundtrip_exact_and_refuse_other_sha(tmp_path, monkeypatch):
    import code.stepwise_ablation as ab
    monkeypatch.setattr(ab, "_clean_sha", lambda: "abc1234")
    folds = pd.DataFrame({"model": ["GB"] * 3, "fold": [0, 1, 2], "r2": [0.1 + 1e-17, 1 / 3, np.pi]})
    preds = {"GB|LF|0": np.array([1 / 7, 2 / 7])}
    assert ab.load_unit(tmp_path, "u") is None
    ab.save_unit(tmp_path, "u", folds, preds)
    f, p = ab.load_unit(tmp_path, "u")
    assert np.array_equal(f.r2.values, folds.r2.values) and np.array_equal(p["GB|LF|0"], preds["GB|LF|0"])
    monkeypatch.setattr(ab, "_clean_sha", lambda: None)         # dirty tree: never reuse
    with pytest.raises(SystemExit):
        ab.load_unit(tmp_path, "u")


def test_rescale_control_nonidentity_map_applied_to_train_and_heldout():
    """The same affine map is applied to training and held-out features. GB is deterministic, so a hand-built
    a*X+b fit must reproduce r2_rescaled exactly; mapping one side only gives a different R2."""
    from code.rescale_control import affine_map, control_folds
    _, X, y = _data()
    a, b = affine_map(X.shape[1], 1)
    f = control_folds(X, y, EC, {1: (a, b)}, n_splits=5)
    gb = f[f.model == "GB"].sort_values("fold")
    for fi, (tri, vai) in enumerate(_cv_parts(len(X))):
        Xf, Xv = step_transforms(X, y, [tri, vai], EC, ())
        both = r2_score(y[vai], tpf._gb().fit(Xf * a + b, y[tri]).predict(Xv * a + b))
        one = r2_score(y[vai], tpf._gb().fit(Xf * a + b, y[tri]).predict(Xv))
        assert gb.r2_rescaled.values[fi] == both and both != one


def test_margin_one_sign_convention_and_no_tuples():
    from code.margin_translation import margin_rows
    folds = pd.DataFrame({"dataset": "T", "model": "GB", "arm": "LF", "fold": range(3), "r2": [0.8, 0.82, 0.81],
                          "rmse_log": [0.2, 0.21, 0.19], "mae_log": [0.15, 0.16, 0.14], "mae_price": [1e5] * 3,
                          "var_log": [0.2, 0.22, 0.18]})
    s = {"dataset": "T", "model": "GB", "arm": "Bundle", "delta_r2": 0.004, "identical_arms": False}
    for k in ("rmse_log", "mae_log", "rmse_price", "mae_price"):
        s.update({f"d_{k}": -0.002, f"d_{k}_ci90_lo": -0.004, f"d_{k}_ci90_hi": 0.0})
    out = margin_rows(folds, pd.DataFrame([s]), {"T": 5e5, "T|sd": 0.5})
    assert not any(isinstance(v, tuple) for v in out.iloc[0].values)
    assert (out.filter(regex=r"^bound.*_d_rmse_log$").values < 0).all() and out["bound0.01_dollars"].iloc[0] < 0
    assert out["dollar_shift_cv_inputs_d"].iloc[0] < 0         # leaky better (dR2 > 0) -> negative error difference
    for col in ("obs_Bundle_d_rmse_price_ci90_lo", "obs_Bundle_d_mae_log_ci90_hi", "obs_Bundle_dollars_rmse_ci90_lo"):
        assert col in out.columns
    assert np.isclose(out["obs_Bundle_dollars_rmse_ci90_lo"].iloc[0], 5e5 * -0.004)


def test_ann_scaling_requires_saved_seed_file(tmp_path, monkeypatch):
    import code.ann_scaling_only as ann
    monkeypatch.setattr(ann, "SAVED", tmp_path / "missing.csv")

    def _no_training(*_a, **_k):
        raise AssertionError("training started before the drift-file check")
    monkeypatch.setattr(ann, "run_dataset", _no_training)
    with pytest.raises(FileNotFoundError):
        ann.main(["--out", str(tmp_path)])


def test_force_identical_gives_nan_inference_on_every_metric():
    """A price-scale RF residue (~1e-10) must not get a p-value when R^2 says the arms are identical."""
    from code.stepwise_ablation import summarize
    resid = np.random.default_rng(1).normal(0, 4e-11, 10)
    assert np.isfinite(summarize(resid)["p_nb"])               # alone, above the 1e-12 tolerance: finite
    s = summarize(resid, True)
    assert s["identical_arms"] and np.isnan(s["p_nb"]) and np.isnan(s["ci90_lo"])


def test_untracked_output_file_does_not_make_tree_dirty():
    """run_meta's dirty-tree check ignores files in code/outputs."""
    from pathlib import Path
    import code.stepwise_ablation as ra
    probe = Path(ra.__file__).parent / "outputs" / "zz_dirty_probe.csv"
    before = ra.run_meta()["git_dirty"]
    probe.write_text("x")
    try:
        assert ra.run_meta()["git_dirty"] == before
    finally:
        probe.unlink()
