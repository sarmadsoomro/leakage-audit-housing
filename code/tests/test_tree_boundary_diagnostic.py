"""Tests for the tree-boundary crossing metrics in run_diagnostics.py."""
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from code.run_diagnostics import _tree_boundary_metrics_for_model


def test_tree_boundary_metrics_detect_threshold_and_leaf_changes():
    model = RandomForestRegressor(
        n_estimators=1,
        max_depth=1,
        random_state=42,
        bootstrap=False,
    )
    X_train = np.array([[0.1], [0.2], [0.8], [0.9]])
    y_train = np.array([0.0, 0.0, 1.0, 1.0])
    model.fit(X_train, y_train)

    X_original = np.array([[0.2], [0.8]])
    X_counterfactual = np.array([[0.7], [0.6]])
    y_test = np.array([0.0, 1.0])

    metrics = _tree_boundary_metrics_for_model(
        dataset="Synthetic",
        model_name="RF",
        encoded_feature="loc_enc",
        feature_index=0,
        model=model,
        X_original=X_original,
        X_counterfactual=X_counterfactual,
        y_test=y_test,
        original_encoding_values=np.array([0.2, 0.8]),
        counterfactual_encoding_values=np.array([0.7, 0.6]),
    )

    assert metrics["dataset"] == "Synthetic"
    assert metrics["model"] == "RF"
    assert metrics["encoded_feature"] == "loc_enc"
    assert metrics["threshold_crossing_rate"] == pytest.approx(0.5)
    assert metrics["leaf_change_rate"] == pytest.approx(0.5)
    assert metrics["mean_abs_encoding_shift"] == pytest.approx(0.35)
    assert metrics["p95_abs_encoding_shift"] == pytest.approx(0.485)
    assert metrics["delta_r2_counterfactual"] < 0
