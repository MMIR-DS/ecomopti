"""Validated Stage D customer-level prediction artifact contract.

Prediction and simulator-truth artifacts are deliberately separate. This
adapter requires exact customer-ID and source-split lineage and refuses
leakage columns or test-set model selection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from ecomopti.phase4.economic_optimizer import (
    BASELINE_RISK,
    CONTRIBUTION_AT_RISK,
    CUSTOMER_ID,
    ESTIMATED_REDUCTION,
    TREATMENT_COST,
    EconomicOptimizationError,
)

ARTIFACT_TYPE = "ecomopti_stage_d_customer_predictions"
SCHEMA_VERSION = "1.0"
MODEL_KINDS = {"hgb_s", "interaction_logistic", "control_logistic_risk"}
REQUIRED_COLUMNS = {
    CUSTOMER_ID,
    BASELINE_RISK,
    ESTIMATED_REDUCTION,
    CONTRIBUTION_AT_RISK,
    TREATMENT_COST,
}
FORBIDDEN_COLUMNS = {
    "A", "Y", "E", "T", "Churn", "true_propensity", "true_p0",
    "true_p1", "true_delta_p", "true_effect_y1_minus_y0",
    "true_absolute_churn_reduction", "true_incremental_net_value",
    "predicted_clv", "CLV", "synthetic_treatment_cost",
}
EFFECT_SEMANTICS = "absolute_churn_probability_reduction_p0_minus_p1"
VALUE_UNIT = "synthetic_value_units"


def _validate_customer_ids(frame: pd.DataFrame, label: str) -> list[str]:
    if CUSTOMER_ID not in frame:
        raise EconomicOptimizationError(f"{label} is missing {CUSTOMER_ID}")
    ids = frame[CUSTOMER_ID]
    if ids.isna().any():
        raise EconomicOptimizationError(f"{label} contains null customer IDs")
    normalized = ids.astype(str).str.strip()
    if normalized.eq("").any():
        raise EconomicOptimizationError(f"{label} contains empty customer IDs")
    if normalized.duplicated().any():
        raise EconomicOptimizationError(f"{label} contains duplicate customer IDs")
    return normalized.tolist()


def frame_sha256(frame: pd.DataFrame) -> str:
    """Hash the complete ordered source frame using a stable CSV representation."""
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def customer_id_sha256(frame: pd.DataFrame) -> str:
    ids = sorted(_validate_customer_ids(frame, "source frame"))
    payload = ("\n".join(ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_prediction_artifact(
    source_frame: pd.DataFrame,
    training_frame: pd.DataFrame,
    mu0: np.ndarray,
    mu1: np.ndarray,
    contribution_at_risk: np.ndarray,
    treatment_cost: float,
    *,
    split_role: str,
    model_kind: str,
    scenario: str,
    scenario_margin_rate: float,
    feature_names: list[str],
    model_source_commit: str,
    dgp_source_commit: str,
    selection_outcome: str = "candidate",
) -> tuple[pd.DataFrame, dict]:
    """Create a truth-free customer-level prediction artifact and manifest."""
    if split_role not in {"validation", "test"}:
        raise EconomicOptimizationError("split_role must be validation or test")
    if model_kind not in MODEL_KINDS:
        raise EconomicOptimizationError(f"unsupported model_kind: {model_kind}")
    if not scenario or not model_source_commit or not dgp_source_commit:
        raise EconomicOptimizationError("scenario and source commit identifiers are required")
    if not feature_names or set(feature_names).intersection(FORBIDDEN_COLUMNS):
        raise EconomicOptimizationError("feature_names contain forbidden leakage fields")
    _validate_customer_ids(source_frame, "source split")
    _validate_customer_ids(training_frame, "training split")
    n = len(source_frame)
    arrays = [
        np.asarray(mu0, dtype=float),
        np.asarray(mu1, dtype=float),
        np.asarray(contribution_at_risk, dtype=float),
    ]
    if any(a.ndim != 1 or len(a) != n or not np.isfinite(a).all() for a in arrays):
        raise EconomicOptimizationError("prediction arrays must be finite 1-D arrays matching source rows")
    if not np.isfinite(float(treatment_cost)) or float(treatment_cost) < 0:
        raise EconomicOptimizationError("treatment_cost must be finite and non-negative")
    if not np.isfinite(float(scenario_margin_rate)) or not 0 <= float(scenario_margin_rate) <= 1:
        raise EconomicOptimizationError("scenario_margin_rate must be finite and in [0, 1]")
    p0, p1, value = arrays
    # Stage C v4 HGB outputs are bounded to [0,1]. An explicit epsilon keeps
    # the downstream open-interval validation well-defined at exact endpoints.
    epsilon = 1e-8
    p0 = np.clip(p0, epsilon, 1.0 - epsilon)
    p1 = np.clip(p1, epsilon, 1.0 - epsilon)
    if (value < 0).any():
        raise EconomicOptimizationError("contribution_at_risk cannot be negative")

    predictions = pd.DataFrame({
        CUSTOMER_ID: source_frame[CUSTOMER_ID].astype(str).to_numpy(),
        BASELINE_RISK: p0,
        ESTIMATED_REDUCTION: p0 - p1,
        CONTRIBUTION_AT_RISK: value,
        TREATMENT_COST: np.full(n, float(treatment_cost), dtype=float),
    })
    manifest = {
        "artifact_type": ARTIFACT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "split_role": split_role,
        "model_kind": model_kind,
        "scenario": scenario,
        "model_source_commit": model_source_commit,
        "dgp_source_commit": dgp_source_commit,
        "training_split_role": "train",
        "training_split_sha256": frame_sha256(training_frame),
        "source_split_sha256": frame_sha256(source_frame),
        "customer_id_sha256": customer_id_sha256(source_frame),
        "row_count": int(n),
        "horizon_months": 6,
        "effect_semantics": EFFECT_SEMANTICS,
        "value_unit": VALUE_UNIT,
        "contribution_value_definition": "MonthlyCharges * 6 * scenario_margin_rate",
        "scenario_margin_rate": float(scenario_margin_rate),
        "scenario_treatment_cost": float(treatment_cost),
        "probability_boundary_epsilon": epsilon,
        "features_used": list(feature_names),
        "forbidden_features_excluded": sorted(FORBIDDEN_COLUMNS),
        "selection_split": "not_applicable" if model_kind == "control_logistic_risk" else "validation",
        "selection_outcome": selection_outcome,
        "locked_test_used_for_selection": False,
        "simulator_truth_in_prediction_file": False,
        "true_effect_used_for_prediction": False,
    }
    validate_prediction_artifact(
        predictions,
        manifest,
        source_frame,
        training_frame,
        expected_split_role=split_role,
        expected_model_source_commit=model_source_commit,
        expected_dgp_source_commit=dgp_source_commit,
    )
    return predictions, manifest


def validate_prediction_artifact(
    predictions: pd.DataFrame,
    manifest: Mapping,
    source_frame: pd.DataFrame,
    training_frame: pd.DataFrame,
    *,
    expected_split_role: str,
    expected_model_source_commit: str,
    expected_dgp_source_commit: str,
) -> pd.DataFrame:
    """Validate schema, provenance, split lineage, and exact customer alignment."""
    missing = sorted(REQUIRED_COLUMNS - set(predictions.columns))
    forbidden = sorted(FORBIDDEN_COLUMNS.intersection(predictions.columns))
    if missing:
        raise EconomicOptimizationError(f"prediction artifact missing columns: {missing}")
    if forbidden:
        raise EconomicOptimizationError(f"prediction artifact contains forbidden truth/leakage columns: {forbidden}")
    if expected_split_role not in {"validation", "test"}:
        raise EconomicOptimizationError("expected_split_role must be validation or test")
    if manifest.get("artifact_type") != ARTIFACT_TYPE or manifest.get("schema_version") != SCHEMA_VERSION:
        raise EconomicOptimizationError("unsupported prediction artifact type or schema version")
    if manifest.get("split_role") != expected_split_role:
        raise EconomicOptimizationError("prediction artifact split_role mismatch")
    if manifest.get("model_kind") not in MODEL_KINDS:
        raise EconomicOptimizationError("prediction artifact has unsupported model_kind")
    if manifest.get("model_source_commit") != expected_model_source_commit:
        raise EconomicOptimizationError("prediction artifact model source commit mismatch")
    if manifest.get("dgp_source_commit") != expected_dgp_source_commit:
        raise EconomicOptimizationError("prediction artifact DGP source commit mismatch")
    if manifest.get("training_split_role") != "train":
        raise EconomicOptimizationError("model training split must be train")
    if manifest.get("training_split_sha256") != frame_sha256(training_frame):
        raise EconomicOptimizationError("training split hash mismatch")
    if manifest.get("source_split_sha256") != frame_sha256(source_frame):
        raise EconomicOptimizationError("source split hash mismatch")
    if manifest.get("customer_id_sha256") != customer_id_sha256(source_frame):
        raise EconomicOptimizationError("customer ID lineage hash mismatch")
    if int(manifest.get("row_count", -1)) != len(source_frame) or len(predictions) != len(source_frame):
        raise EconomicOptimizationError("prediction artifact row count mismatch")
    if manifest.get("horizon_months") != 6 or manifest.get("effect_semantics") != EFFECT_SEMANTICS:
        raise EconomicOptimizationError("prediction artifact horizon or effect semantics mismatch")
    if manifest.get("value_unit") != VALUE_UNIT:
        raise EconomicOptimizationError("prediction artifact value unit mismatch")
    expected_selection_split = "not_applicable" if manifest.get("model_kind") == "control_logistic_risk" else "validation"
    if manifest.get("selection_split") != expected_selection_split or manifest.get("locked_test_used_for_selection") is not False:
        raise EconomicOptimizationError("uplift model selection must use validation only; test must remain locked")
    if manifest.get("simulator_truth_in_prediction_file") is not False or manifest.get("true_effect_used_for_prediction") is not False:
        raise EconomicOptimizationError("simulator truth must remain outside prediction artifacts")
    features = manifest.get("features_used")
    if (not isinstance(features, list) or not features
            or set(features).intersection(FORBIDDEN_COLUMNS)
            or not set(features).issubset(source_frame.columns)
            or not set(features).issubset(training_frame.columns)):
        raise EconomicOptimizationError("manifest feature list is invalid, unavailable, or contains leakage fields")
    margin = manifest.get("scenario_margin_rate")
    scenario_cost = manifest.get("scenario_treatment_cost")
    if margin is None or not np.isfinite(float(margin)) or not 0 <= float(margin) <= 1:
        raise EconomicOptimizationError("manifest scenario margin rate is invalid")
    if scenario_cost is None or not np.isfinite(float(scenario_cost)) or float(scenario_cost) < 0:
        raise EconomicOptimizationError("manifest scenario treatment cost is invalid")

    pred_ids = _validate_customer_ids(predictions, "prediction artifact")
    source_ids = _validate_customer_ids(source_frame, "source split")
    if set(pred_ids) != set(source_ids):
        raise EconomicOptimizationError("prediction customer IDs do not exactly match source split IDs")
    training_ids = _validate_customer_ids(training_frame, "training split")
    if set(pred_ids).intersection(training_ids):
        raise EconomicOptimizationError("train and evaluation customer IDs overlap")

    numeric_columns = [BASELINE_RISK, ESTIMATED_REDUCTION, CONTRIBUTION_AT_RISK, TREATMENT_COST]
    for column in numeric_columns:
        values = pd.to_numeric(predictions[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise EconomicOptimizationError(f"{column} must be finite numeric")
    p0 = predictions[BASELINE_RISK].to_numpy(dtype=float)
    delta = predictions[ESTIMATED_REDUCTION].to_numpy(dtype=float)
    p1 = p0 - delta
    if (p0 <= 0).any() or (p0 >= 1).any() or (p1 <= 0).any() or (p1 >= 1).any():
        raise EconomicOptimizationError("predicted potential-outcome probabilities must be strictly between 0 and 1")
    if (predictions[CONTRIBUTION_AT_RISK].to_numpy(dtype=float) < 0).any():
        raise EconomicOptimizationError("contribution_at_risk cannot be negative")
    costs = predictions[TREATMENT_COST].to_numpy(dtype=float)
    if (costs < 0).any() or not np.allclose(costs, float(scenario_cost), rtol=0.0, atol=1e-12):
        raise EconomicOptimizationError("prediction treatment costs do not match the manifest scenario")
    expected_value = source_frame["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * float(margin)
    if not np.allclose(
        predictions[CONTRIBUTION_AT_RISK].to_numpy(dtype=float),
        expected_value[np.argsort(np.argsort(source_frame[CUSTOMER_ID].astype(str).to_numpy()))]
        if False else expected_value,
        rtol=1e-9, atol=1e-8,
    ):
        # Compare after aligning to the source row order, not the artifact row order.
        ordered_ids = source_frame[CUSTOMER_ID].astype(str).tolist()
        values_by_id = dict(zip(predictions[CUSTOMER_ID].astype(str), predictions[CONTRIBUTION_AT_RISK]))
        aligned_value = np.asarray([values_by_id[cid] for cid in ordered_ids], dtype=float)
        if not np.allclose(aligned_value, expected_value, rtol=1e-9, atol=1e-8):
            raise EconomicOptimizationError("contribution_at_risk does not match source MonthlyCharges and manifest margin")

    ordered = source_frame[[CUSTOMER_ID]].copy()
    ordered[CUSTOMER_ID] = ordered[CUSTOMER_ID].astype(str)
    aligned = ordered.merge(
        predictions.assign(**{CUSTOMER_ID: predictions[CUSTOMER_ID].astype(str)}),
        on=CUSTOMER_ID,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if aligned[numeric_columns].isna().any().any():
        raise EconomicOptimizationError("prediction artifact has missing customer rows after alignment")
    return aligned


def write_prediction_artifact(
    predictions: pd.DataFrame,
    manifest: Mapping,
    csv_path: str | Path,
    manifest_path: str | Path,
) -> None:
    csv_target = Path(csv_path)
    json_target = Path(manifest_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(csv_target, index=False, float_format="%.17g", lineterminator="\n")
    json_target.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True), encoding="utf-8")


def load_prediction_artifact(
    csv_path: str | Path,
    manifest_path: str | Path,
    source_frame: pd.DataFrame,
    training_frame: pd.DataFrame,
    *,
    expected_split_role: str,
    expected_model_source_commit: str,
    expected_dgp_source_commit: str,
) -> tuple[pd.DataFrame, dict]:
    predictions = pd.read_csv(csv_path, dtype={CUSTOMER_ID: str})
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    aligned = validate_prediction_artifact(
        predictions,
        manifest,
        source_frame,
        training_frame,
        expected_split_role=expected_split_role,
        expected_model_source_commit=expected_model_source_commit,
        expected_dgp_source_commit=expected_dgp_source_commit,
    )
    return aligned, manifest
