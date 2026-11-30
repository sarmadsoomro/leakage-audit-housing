"""Tests for nb_corrected_summary, out-of-fold target encoding and the out-of-fold sensitivity statistics."""
import numpy as np
import pandas as pd

from code.statistics import equivalence_test_tost, nb_corrected_summary, nadeau_bengio_ttest
from code.transforms import lf_transforms, oof_target_encode


def test_nb_summary_matches_existing_tost_and_nb_test():
    d = np.array([0.001, 0.003, -0.001, 0.002, 0.004, -0.002, 0.001, 0.003, -0.001, 0.002])
    s = nb_corrected_summary(d, 9, 1)
    ref = equivalence_test_tost(d, d.mean(), 0.01, n_train=9, n_test=1)
    assert abs(s["se"] - ref["se"]) < 1e-4 and abs(s["tost"][0.01]["p_tost"] - ref["p_tost"]) < 1e-4
    _, p = nadeau_bengio_ttest(d, np.zeros(10), 9, 1)
    assert abs(s["p_nb"] - p) < 1e-4
    assert s["ci90_lo"] < s["delta"] < s["ci90_hi"] and s["df"] == 9


def test_oof_encoding_excludes_own_target():
    rng = np.random.default_rng(0)
    cat = pd.Series(rng.choice(list("abc"), 300))
    y = rng.normal(size=300)
    enc = oof_target_encode(cat, y, k=5, seed=1)
    in_sample = pd.Series(y).groupby(cat).transform("mean")
    # singleton-ish check: perturbing one row's y must not move its own OOF encoding
    y2 = y.copy(); y2[0] += 100
    assert oof_target_encode(cat, y2, 5, 1)[0] == enc[0]
    assert abs(in_sample[0] - pd.Series(y2).groupby(cat).transform("mean")[0]) > 0.5


def test_lf_transforms_default_unchanged_and_oof_only_changes_train_rows():
    rng = np.random.default_rng(1)
    def mk(n):
        return pd.DataFrame({"nb": rng.choice(list("abcd"), n), "x": rng.normal(size=n)})
    Xtr, Xva = mk(200), mk(50)
    ytr = rng.normal(size=200)
    a = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"])
    b = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"], oof_k=None)
    c = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"], oof_k=5)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    assert not np.allclose(a[0], c[0])  # training encoding differs


TOY = np.array([0.004, 0.006, 0.002, 0.008, 0.005, 0.007, 0.003, 0.009, 0.004, 0.006])


def test_nb_summary_hand_computed_toy():
    s = nb_corrected_summary(TOY, 9, 1, bounds=(0.005, 0.01))
    assert abs(s["delta"] - 0.0054) < 1e-12 and abs(s["se"] - 0.00102053000028) < 1e-11
    assert abs(s["t_nb"] - 5.29136820916) < 1e-8 and abs(s["p_nb"] - 0.000499527575) < 1e-10
    assert abs(s["ci90_lo"] - 0.00352925325836) < 1e-10 and abs(s["ci90_hi"] - 0.00727074674164) < 1e-10
    assert abs(s["tost"][0.005]["p_tost"] - 0.64789385892) < 1e-9 and not s["tost"][0.005]["equivalent"]
    assert abs(s["tost"][0.01]["p_tost"] - 0.00073653493) < 1e-10 and s["tost"][0.01]["equivalent"]
    assert abs(s["tost"][0.01]["t_upper"] + 4.50746180) < 1e-7


def test_nb_summary_zero_variance_does_not_crash():
    s = nb_corrected_summary(np.zeros(10), 9, 1)
    assert s["p_nb"] == 1.0 and s["tost"][0.005]["equivalent"]


def _toy_frames(seed=3):
    rng = np.random.default_rng(seed)
    mk = lambda n: pd.DataFrame({"nb": rng.choice(list("abcd"), n), "x": rng.normal(size=n)})
    return mk(200), mk(50), rng.normal(size=200)


def test_oof_changes_train_encoding_heldout_uses_full_training_mapping():
    Xtr, Xva, ytr = _toy_frames()
    Xtr.index = np.arange(1000, 1200)  # non-default index
    Xva.loc[3, "nb"] = "unseen"
    Xva.loc[4, "nb"] = np.nan
    a = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"])
    c = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"], oof_k=5)
    assert np.array_equal(a[1][:, 0], c[1][:, 0])  # untouched feature identical
    assert not np.allclose(a[0], c[0])  # training encoding differs
    assert np.isfinite(c[0]).all() and np.isfinite(c[1]).all()
    # held-out encoding is still a monotone map of the FULL training mapping (the scaler is affine)
    gm = Xtr.assign(y=ytr).groupby("nb")["y"].mean()
    full = Xva["nb"].map(gm).fillna(ytr.mean()).values
    assert np.array_equal(np.argsort(full, kind="stable"), np.argsort(c[1][:, 1], kind="stable")) or \
        np.corrcoef(full, c[1][:, 1])[0, 1] > 0.999


def _expected_fallback(n_cat, pos):
    # independent: inner-training mean of y for the fold that holds out row `pos`
    from sklearn.model_selection import KFold
    y = np.arange(n_cat, dtype=float)
    for tr, ho in KFold(3, shuffle=True, random_state=0).split(y):
        if pos in ho:
            return y[tr].mean()


def test_oof_fallback_singleton_category():
    cat = pd.Series(["a"] * 20 + ["solo"])
    y = np.arange(21, dtype=float)
    enc, fb = oof_target_encode(cat, y, k=3, seed=0, return_fallback=True)
    assert enc.iloc[-1] == 9.5 == _expected_fallback(21, 20)  # exact inner-training mean of y
    assert fb == 1 / 21 and np.isfinite(enc).all()


def test_oof_fallback_nan_category():
    cat = pd.Series([np.nan] + ["a"] * 20, dtype=object)
    y = np.arange(21, dtype=float)
    enc, fb = oof_target_encode(cat, y, k=3, seed=0, return_fallback=True)
    assert enc.iloc[0] == _expected_fallback(21, 0)  # exact inner-training mean of y
    assert fb > 0 and np.isfinite(enc).all()


def test_default_path_fixed_output():
    # reference values produced by the pre-change transforms.py (8250976~1) on the same seeded input
    Xtr, Xva, ytr = _toy_frames(seed=7)
    a = lf_transforms(Xtr.copy(), Xva.copy(), Xva.copy(), ytr, ["nb"])
    assert abs(a[0][0, 0] - 0.22126388551850423) < 1e-14
    assert abs(a[1][0, 1] - 0.8191005242529765) < 1e-14
    assert abs(a[0].sum() - 226.2526040620885) < 1e-9


def test_cell_stats_identity_and_verdict_flags():
    from code.oof_target_encoding_sensitivity import cell_stats
    rng = np.random.default_rng(0)
    ins = 0.85 + rng.normal(0, 0.01, 10)
    oof = ins - 0.002 + rng.normal(0, 0.0005, 10)
    lk = ins + 0.001 + rng.normal(0, 0.0005, 10)
    r = cell_stats(ins, oof, lk, ins, lk, 9, 1)
    assert abs(r["a_oof_te_sensitivity"] - (ins - oof).mean()) < 1e-12
    assert abs(r["b_delta_oof"] - (lk - oof).mean()) < 1e-12
    assert abs(r["b_delta_oof"] - r["headline_inrun_delta"] - r["a_oof_te_sensitivity"]) < 1e-12
    assert r["verdict_changed"] is False
    big = cell_stats(ins, oof - 0.05, lk, ins, lk, 9, 1)  # OOF arm 0.05 worse -> verdict flips vs headline
    assert big["verdict_changed"] is True
    drift = cell_stats(ins + 0.004, oof + 0.004, lk, ins, lk, 9, 1)  # run drifts from the saved arms
    assert drift["meandrift_lf"] > 0.003
