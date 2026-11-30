"""Tests that the clean variants of Arms 3 and 4 ignore held-out rows."""
import numpy as np
import pandas as pd

from code.leakage_arms import fit_feature_selector, fit_neighbourhood_aggregate


def test_clean_neighbourhood_aggregate_ignores_held_out_rows():
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B"],
        "Price": [100.0, 100.0, 100.0, 200.0, 200.0],
    })
    train_mask = pd.Series([True, True, False, True, False])

    mapping_before, gm_before = fit_neighbourhood_aggregate(
        df, "group", "Price", train_mask, leaky=False)

    corrupted = df.copy()
    corrupted.loc[~train_mask, "Price"] = 999999.0

    mapping_after, gm_after = fit_neighbourhood_aggregate(
        corrupted, "group", "Price", train_mask, leaky=False)

    pd.testing.assert_series_equal(mapping_before, mapping_after)
    assert gm_before == gm_after

    # Sanity check the mutation was meaningful: the leaky fit on the same
    # corrupted frame must differ, otherwise this test would pass vacuously.
    leaky_mapping_after, leaky_gm_after = fit_neighbourhood_aggregate(
        corrupted, "group", "Price", train_mask, leaky=True)
    assert not leaky_mapping_after.equals(mapping_after)
    assert leaky_gm_after != gm_after


def test_clean_feature_selector_ignores_held_out_rows():
    # col0 correlates perfectly with y on the train rows; col2 is constant
    # on train (no signal) but tracks y's held-out jump when leaked in.
    X = np.array([
        [0.0, 3.0, 5.0],
        [1.0, 1.0, 5.0],
        [2.0, 4.0, 5.0],
        [3.0, 1.0, 5.0],
        [5.0, 0.0, 100.0],
        [6.0, 0.0, 200.0],
    ])
    y = np.array([0.0, 1.0, 2.0, 3.0, 100.0, 200.0])
    train_mask = np.array([True, True, True, True, False, False])

    support_before = fit_feature_selector(X, y, k=1, train_mask=train_mask, leaky=False)

    corrupted_X = X.copy()
    corrupted_X[~train_mask] = corrupted_X[~train_mask] * 3

    support_after = fit_feature_selector(
        corrupted_X, y, k=1, train_mask=train_mask, leaky=False)

    np.testing.assert_array_equal(support_before, support_after)
    assert list(support_before) == [True, False, False]

    # Sanity check the mutation was meaningful: the leaky fit on the same
    # corrupted data picks a different feature (col2 tracks the held-out jump).
    leaky_support_after = fit_feature_selector(
        corrupted_X, y, k=1, train_mask=train_mask, leaky=True)
    assert not np.array_equal(leaky_support_after, support_after)
