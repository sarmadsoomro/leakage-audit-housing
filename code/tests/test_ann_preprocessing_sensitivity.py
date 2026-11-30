"""Tests for the ANN target-encoding sensitivity summary in run_diagnostics.py."""
import numpy as np
import pytest

from code.run_diagnostics import _ann_preprocessing_sensitivity_metrics


def test_ann_preprocessing_sensitivity_metrics_summarise_converged_seeds():
    y_test = np.array([1.0, 2.0, 3.0])
    original_preds = {
        42: np.array([1.0, 2.0, 3.0]),
        123: np.array([1.0, 2.0, 2.0]),
        456: np.array([9.0, 9.0, 9.0]),
    }
    counterfactual_preds = {
        42: np.array([1.1, 1.8, 3.3]),
        123: np.array([0.9, 2.2, 2.4]),
        456: np.array([8.0, 8.0, 8.0]),
    }
    converged_seeds = [42, 123]

    metrics = _ann_preprocessing_sensitivity_metrics(
        dataset="Synthetic",
        encoded_feature="loc_enc",
        n_seeds_run=3,
        converged_seeds=converged_seeds,
        y_test=y_test,
        original_pred_by_seed=original_preds,
        counterfactual_pred_by_seed=counterfactual_preds,
        original_encoding_values=np.array([0.2, 0.4, 0.6]),
        counterfactual_encoding_values=np.array([0.3, 0.1, 1.0]),
    )

    original_ensemble = np.mean(
        [original_preds[42], original_preds[123]], axis=0)
    counterfactual_ensemble = np.mean(
        [counterfactual_preds[42], counterfactual_preds[123]], axis=0)
    pred_shift = np.abs(counterfactual_ensemble - original_ensemble)

    assert metrics["dataset"] == "Synthetic"
    assert metrics["encoded_feature"] == "loc_enc"
    assert metrics["n_seeds_run"] == 3
    assert metrics["n_converged"] == 2
    assert metrics["mean_abs_encoding_shift"] == pytest.approx(0.266667)
    assert metrics["p95_abs_encoding_shift"] == pytest.approx(0.39)
    assert metrics["mean_abs_pred_shift"] == pytest.approx(
        round(float(np.mean(pred_shift)), 6))
    assert metrics["p95_abs_pred_shift"] == pytest.approx(
        round(float(np.percentile(pred_shift, 95)), 6))
    assert metrics["r2_original"] == pytest.approx(
        round(float(1 - np.sum((y_test - original_ensemble) ** 2)
                    / np.sum((y_test - np.mean(y_test)) ** 2)), 6))
    assert metrics["r2_counterfactual"] == pytest.approx(
        round(float(1 - np.sum((y_test - counterfactual_ensemble) ** 2)
                    / np.sum((y_test - np.mean(y_test)) ** 2)), 6))
    assert metrics["delta_r2_counterfactual"] == pytest.approx(
        round(metrics["r2_counterfactual"] - metrics["r2_original"], 6))
