"""Tests for the Stage D customer-level prediction artifact contract."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase4.economic_optimizer import EconomicOptimizationError
from ecomopti.phase4.prediction_artifact import (
    create_prediction_artifact,
    load_prediction_artifact,
    validate_prediction_artifact,
    write_prediction_artifact,
)

MODEL_COMMIT = "4932d98c5e893278212055bcb767ad8bc4e893ad"
DGP_COMMIT = MODEL_COMMIT


def _frames():
    train = pd.DataFrame({
        "customerID": ["TR-1", "TR-2", "TR-3", "TR-4"],
        "MonthlyCharges": [80.0, 90.0, 100.0, 110.0],
        "tenure": [2, 12, 24, 36],
        "feature_x": [0.1, 0.2, 0.3, 0.4],
    })
    source = pd.DataFrame({
        "customerID": ["EV-1", "EV-2", "EV-3"],
        "MonthlyCharges": [50.0, 75.0, 100.0],
        "tenure": [4, 18, 30],
        "feature_x": [0.5, 0.6, 0.7],
        "A": [0, 1, 0],
        "Y": [0, 1, 0],
        "true_propensity": [0.2, 0.4, 0.3],
        "true_p0": [0.2, 0.25, 0.3],
        "true_delta_p": [0.01, -0.01, 0.02],
    })
    return train, source


def _artifact(source=None, train=None, model_kind="hgb_s"):
    default_train, default_source = _frames()
    train = default_train if train is None else train
    source = default_source if source is None else source
    mu0 = np.array([0.20, 0.25, 0.30])
    mu1 = np.array([0.18, 0.27, 0.27])
    value = source["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * 0.30
    predictions, manifest = create_prediction_artifact(
        source,
        train,
        mu0,
        mu1,
        value,
        0.50,
        split_role="validation",
        model_kind=model_kind,
        scenario="low_cost_sensitivity",
        scenario_margin_rate=0.30,
        feature_names=["MonthlyCharges", "tenure", "feature_x"],
        model_source_commit=MODEL_COMMIT,
        dgp_source_commit=DGP_COMMIT,
    )
    return train, source, predictions, manifest


def test_prediction_artifact_round_trip_checks_lineage_and_returns_source_order(tmp_path):
    train, source, predictions, manifest = _artifact()
    predictions = predictions.iloc[::-1].reset_index(drop=True)
    csv_path = tmp_path / "validation.csv"
    manifest_path = tmp_path / "validation.json"
    write_prediction_artifact(predictions, manifest, csv_path, manifest_path)

    aligned, loaded_manifest = load_prediction_artifact(
        csv_path,
        manifest_path,
        source,
        train,
        expected_split_role="validation",
        expected_model_source_commit=MODEL_COMMIT,
        expected_dgp_source_commit=DGP_COMMIT,
    )
    assert aligned["customerID"].tolist() == source["customerID"].tolist()
    np.testing.assert_allclose(
        aligned["contribution_at_risk"],
        source["MonthlyCharges"].to_numpy() * 6.0 * 0.30,
    )
    assert loaded_manifest["simulator_truth_in_prediction_file"] is False


def test_prediction_artifact_rejects_truth_and_outcome_leakage_columns():
    train, source, predictions, manifest = _artifact()
    predictions["true_delta_p"] = [0.01, -0.01, 0.02]
    with pytest.raises(EconomicOptimizationError, match="forbidden"):
        validate_prediction_artifact(
            predictions, manifest, source, train,
            expected_split_role="validation",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )


def test_prediction_artifact_rejects_missing_or_extra_customer_ids():
    train, source, predictions, manifest = _artifact()
    incomplete = predictions.iloc[:-1].copy()
    with pytest.raises(EconomicOptimizationError, match="row count"):
        validate_prediction_artifact(
            incomplete, manifest, source, train,
            expected_split_role="validation",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )
    extra = predictions.copy()
    extra.loc[0, "customerID"] = "UNSEEN"
    with pytest.raises(EconomicOptimizationError, match="customer IDs"):
        validate_prediction_artifact(
            extra, manifest, source, train,
            expected_split_role="validation",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )


def test_prediction_artifact_rejects_source_and_training_hash_mismatch():
    train, source, predictions, manifest = _artifact()
    changed_source = source.copy()
    changed_source.loc[0, "MonthlyCharges"] += 1.0
    with pytest.raises(EconomicOptimizationError, match="source split hash"):
        validate_prediction_artifact(
            predictions, manifest, changed_source, train,
            expected_split_role="validation",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )
    changed_train = train.copy()
    changed_train.loc[0, "feature_x"] += 1.0
    with pytest.raises(EconomicOptimizationError, match="training split hash"):
        validate_prediction_artifact(
            predictions, manifest, source, changed_train,
            expected_split_role="validation",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )


def test_prediction_artifact_rejects_test_data_used_for_selection():
    train, source, predictions, manifest = _artifact()
    manifest = dict(manifest)
    manifest["split_role"] = "test"
    manifest["locked_test_used_for_selection"] = True
    with pytest.raises(EconomicOptimizationError, match="validation only"):
        validate_prediction_artifact(
            predictions, manifest, source, train,
            expected_split_role="test",
            expected_model_source_commit=MODEL_COMMIT,
            expected_dgp_source_commit=DGP_COMMIT,
        )


def test_prediction_artifact_rejects_train_evaluation_customer_overlap():
    train, source = _frames()
    overlapping = source.copy()
    overlapping.loc[0, "customerID"] = train.loc[0, "customerID"]
    with pytest.raises(EconomicOptimizationError, match="overlap"):
        _artifact(source=overlapping, train=train)


def test_control_risk_artifact_is_not_labelled_as_validation_selected():
    train, source = _frames()
    value = source["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * 0.30
    predictions, manifest = create_prediction_artifact(
        source,
        train,
        np.array([0.2, 0.25, 0.3]),
        np.array([0.2, 0.25, 0.3]),
        value,
        0.50,
        split_role="test",
        model_kind="control_logistic_risk",
        scenario="low_cost_sensitivity",
        scenario_margin_rate=0.30,
        feature_names=["MonthlyCharges", "tenure", "feature_x"],
        model_source_commit=MODEL_COMMIT,
        dgp_source_commit=DGP_COMMIT,
        selection_outcome="risk_comparator",
    )
    assert manifest["selection_split"] == "not_applicable"
    aligned = validate_prediction_artifact(
        predictions, manifest, source, train,
        expected_split_role="test",
        expected_model_source_commit=MODEL_COMMIT,
        expected_dgp_source_commit=DGP_COMMIT,
    )
    assert np.allclose(aligned["estimated_absolute_churn_reduction"], 0.0)
