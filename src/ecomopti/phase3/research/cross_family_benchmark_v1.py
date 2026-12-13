"""Development/validation runner for the predeclared Phase 3 mechanism registry.

This runner deliberately does not generate or inspect locked-test scenarios.
It pools factual data from development mechanism families, fits the fixed
S/T/X/R/DR learner suite, and evaluates only on validation mechanism families.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .estimators import (
    DEFAULT_N_SPLITS,
    MetaLearner,
    SUPPORTED_LEARNERS,
    learner_configuration_manifest,
)
from .policy import fractional_top_k_weights
from .scenario_registry_v1 import get_scenarios, make_config
from .simulator_v1 import fit_simulator_calibration, generate_causal_dataset


_FORBIDDEN_FEATURES = {
    "customerID", "unit_id", "E", "T", "A", "Y", "Churn",
    "true_propensity", "true_p0", "true_p1", "true_delta_p",
    "true_effect_y1_minus_y0", "true_incremental_net_value",
    "hidden_u", "synthetic_value_at_risk", "synthetic_treatment_cost",
}


def _prepare_covariates(frame: pd.DataFrame, id_column: str, label: str):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label}: features must be a non-empty DataFrame")
    if id_column not in frame.columns:
        raise ValueError(f"{label}: missing identifier column {id_column}")
    ids = frame[id_column]
    if ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError(f"{label}: identifiers must be non-null and unique")
    x_frame = frame.drop(columns=[id_column]).copy()
    if x_frame.empty or not x_frame.columns.is_unique:
        raise ValueError(f"{label}: feature columns must be non-empty and unique")
    if any(
        str(column) in _FORBIDDEN_FEATURES
        or str(column).startswith(("true_", "oracle_", "synthetic_"))
        for column in x_frame.columns
    ):
        raise ValueError(f"{label}: outcome, treatment, ID, or oracle columns are forbidden")
    if any(not isinstance(column, str) for column in x_frame.columns):
        raise ValueError(f"{label}: feature names must be strings")
    try:
        values = x_frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: all features must be numeric") from exc
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{label}: features must be a finite numeric matrix")
    return x_frame.reset_index(drop=True), ids.astype(str).reset_index(drop=True)


def _validate_capacity_fractions(capacity_fractions: Sequence[float]) -> tuple[float, ...]:
    fractions = tuple(float(value) for value in capacity_fractions)
    if not fractions or len(set(fractions)) != len(fractions):
        raise ValueError("capacity_fractions must be non-empty and unique")
    if any(not 0.0 < value <= 1.0 for value in fractions):
        raise ValueError("capacity fractions must be in (0, 1]")
    return fractions


def _positive_top_k(scores: np.ndarray, capacity: int) -> np.ndarray:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("policy scores must be non-empty and finite")
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    eligible = np.flatnonzero(values > 0.0)
    weights = np.zeros(len(values), dtype=float)
    if len(eligible):
        selected = min(int(capacity), len(eligible))
        weights[eligible] = fractional_top_k_weights(
            values[eligible], selected, largest=True
        )
    return weights


def _policy_metrics(
    true_net_value: np.ndarray,
    true_delta: np.ndarray,
    predicted_net_value: np.ndarray,
    capacity: int,
) -> dict:
    predicted_weights = _positive_top_k(predicted_net_value, capacity)
    oracle_weights = _positive_top_k(true_net_value, capacity)

    def summarize(weights):
        selected = float(weights.sum())
        value = float(np.dot(weights, true_net_value))
        harmful = (
            float(np.dot(weights, (true_delta < 0.0).astype(float)) / selected)
            if selected > 0.0 else 0.0
        )
        return {
            "selected_count": selected,
            "selected_fraction": float(selected / len(weights)),
            "true_incremental_net_value_total": value,
            "true_incremental_net_value_per_eligible": float(value / len(weights)),
            "harmful_treatment_fraction_selected": harmful,
        }

    predicted = summarize(predicted_weights)
    oracle = summarize(oracle_weights)
    no_action_value = 0.0
    return {
        "predicted_policy": predicted,
        "no_action": {
            "selected_count": 0.0,
            "selected_fraction": 0.0,
            "true_incremental_net_value_total": no_action_value,
            "true_incremental_net_value_per_eligible": no_action_value,
            "harmful_treatment_fraction_selected": 0.0,
        },
        "oracle_upper_bound": oracle,
        "regret_vs_oracle_total": float(
            oracle["true_incremental_net_value_total"]
            - predicted["true_incremental_net_value_total"]
        ),
        "capacity": int(capacity),
        "capacity_utilization": float(predicted["selected_count"] / capacity),
    }


def _effect_metrics(
    predicted_tau: np.ndarray,
    true_tau: np.ndarray,
    true_delta: np.ndarray,
) -> dict:
    prediction = np.asarray(predicted_tau, dtype=float).reshape(-1)
    truth = np.asarray(true_tau, dtype=float).reshape(-1)
    delta = np.asarray(true_delta, dtype=float).reshape(-1)
    if prediction.shape != truth.shape or truth.shape != delta.shape:
        raise ValueError("predicted effects and oracle arrays must have matching shapes")
    if not all(np.isfinite(values).all() for values in (prediction, truth, delta)):
        raise ValueError("effect predictions and oracle arrays must be finite")
    rank = None
    if np.ptp(prediction) > 1e-12 and np.ptp(truth) > 1e-12:
        candidate = float(spearmanr(truth, prediction)[0])
        if np.isfinite(candidate):
            rank = candidate
    error = prediction - truth
    return {
        "cate_rmse_pehe": float(np.sqrt(np.mean(error ** 2))),
        "cate_mae": float(np.mean(np.abs(error))),
        "cate_bias": float(np.mean(error)),
        "true_effect_mean_y1_minus_y0": float(truth.mean()),
        "predicted_effect_mean_y1_minus_y0": float(prediction.mean()),
        "spearman_true_vs_predicted_effect": rank,
        "true_beneficial_fraction": float((delta > 0.0).mean()),
        "true_harmful_fraction": float((delta < 0.0).mean()),
        "predicted_beneficial_fraction": float((prediction < 0.0).mean()),
        "predicted_harmful_fraction": float((prediction > 0.0).mean()),
    }


def run_registry_validation_benchmark(
    development_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    *,
    id_column: str,
    capacity_fractions: Sequence[float],
    data_seed: int,
    model_seed: int,
    learner_kinds: Sequence[str] = SUPPORTED_LEARNERS,
    n_splits: int = DEFAULT_N_SPLITS,
    config_overrides: Optional[Mapping[str, float]] = None,
    learner_params_by_kind: Optional[Mapping[str, Mapping]] = None,
    output_path: Optional[Path | str] = None,
) -> dict:
    """Fit on development mechanism families and evaluate validation families only.

    The locked-test partition is never requested or generated by this runner.
    All learner fitting uses factual X/A/Y only; evaluator oracle arrays are
    read after validation predictions have been produced.
    """
    if isinstance(data_seed, bool) or not isinstance(data_seed, int) or data_seed < 0:
        raise ValueError("data_seed must be a non-negative integer")
    if isinstance(model_seed, bool) or not isinstance(model_seed, int) or model_seed < 0:
        raise ValueError("model_seed must be a non-negative integer")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")

    fractions = _validate_capacity_fractions(capacity_fractions)
    learner_names = tuple(learner_kinds)
    if not learner_names or len(set(learner_names)) != len(learner_names):
        raise ValueError("learner_kinds must be non-empty and unique")
    unknown_learners = set(learner_names) - set(SUPPORTED_LEARNERS)
    if unknown_learners:
        raise ValueError(f"unsupported learners: {sorted(unknown_learners)}")

    learner_parameter_overrides = dict(learner_params_by_kind or {})
    unknown_parameter_learners = set(learner_parameter_overrides) - set(learner_names)
    if unknown_parameter_learners:
        raise ValueError(
            f"learner parameter overrides supplied for unrequested learners: "
            f"{sorted(unknown_parameter_learners)}"
        )

    overrides = dict(config_overrides or {})
    allowed_overrides = {
        "assignment_rate",
        "confounding_strength",
        "overlap_strength",
        "effect_amplitude",
        "treatment_value",
        "treatment_cost",
    }
    unexpected = set(overrides) - allowed_overrides
    if unexpected:
        raise ValueError(f"unsupported simulator config overrides: {sorted(unexpected)}")

    dev_frame, dev_ids = _prepare_covariates(
        development_features, id_column, "development"
    )
    val_frame, val_ids = _prepare_covariates(
        validation_features, id_column, "validation"
    )
    feature_names = tuple(dev_frame.columns)
    if tuple(val_frame.columns) != feature_names:
        raise ValueError("validation feature names/order must exactly match development")
    if set(dev_ids).intersection(set(val_ids)):
        raise ValueError("development and validation identifiers must be disjoint")

    development_specs = get_scenarios("development")
    validation_specs = get_scenarios("validation")
    if not development_specs or not validation_specs:
        raise ValueError("development and validation registry partitions must be non-empty")

    train_x_parts = []
    train_a_parts = []
    train_y_parts = []
    development_manifests = []

    for index, spec in enumerate(development_specs):
        scenario_seed = data_seed + 1009 * index
        config = make_config(spec, seed=scenario_seed, **overrides)
        calibration = fit_simulator_calibration(
            development_features, config, id_column=id_column
        )
        generated = generate_causal_dataset(
            development_features,
            config,
            id_column=id_column,
            calibration=calibration,
        )
        factual = generated["factual"]
        train_x_parts.append(factual.loc[:, list(feature_names)].to_numpy(dtype=float))
        train_a_parts.append(factual["A"].to_numpy(dtype=int))
        train_y_parts.append(factual["Y"].to_numpy(dtype=int))
        development_manifests.append({
            "scenario_id": spec.scenario_id,
            "n": int(len(factual)),
            "observed_treatment_rate": float(factual["A"].mean()),
            "observed_outcome_rate": float(factual["Y"].mean()),
            "simulator_manifest": generated["manifest"],
            "calibration": {
                "source_feature_sha256": calibration.source_feature_sha256,
                "feature_mean": list(calibration.feature_mean),
                "feature_scale": list(calibration.feature_scale),
                "assignment_intercept": calibration.assignment_intercept,
                "calibration_seed": calibration.calibration_seed,
            },
        })
        del generated

    train_x = np.concatenate(train_x_parts, axis=0)
    train_a = np.concatenate(train_a_parts)
    train_y = np.concatenate(train_y_parts)
    if set(np.unique(train_a)) != {0, 1}:
        raise ValueError("pooled development data must contain both treatment arms")

    learner_models = {}
    learner_configurations = {}
    for index, learner_name in enumerate(learner_names):
        learner_random_state = model_seed + index * 101
        learner_params = learner_parameter_overrides.get(learner_name)
        learner = MetaLearner(
            learner_name,
            random_state=learner_random_state,
            n_splits=n_splits,
            learner_params=learner_params,
        )
        learner.fit(train_x, train_a, train_y)
        learner_models[learner_name] = learner
        learner_configurations[learner_name] = learner_configuration_manifest(
            learner_name,
            random_state=learner_random_state,
            n_splits=n_splits,
            learner_params=learner_params,
        )

    validation_results = {}
    validation_manifests = []
    for index, spec in enumerate(validation_specs):
        scenario_seed = data_seed + 1_000_003 + 1009 * index
        config = make_config(spec, seed=scenario_seed, **overrides)
        calibration = fit_simulator_calibration(
            development_features, config, id_column=id_column
        )
        generated = generate_causal_dataset(
            validation_features,
            config,
            id_column=id_column,
            calibration=calibration,
        )
        factual = generated["factual"]
        x_validation = factual.loc[:, list(feature_names)].to_numpy(dtype=float)

        # Freeze every learner prediction before accessing evaluator-only truth.
        predictions = {
            name: model.effect(x_validation)
            for name, model in learner_models.items()
        }
        oracle = generated["oracle"]
        true_tau = oracle["true_effect_y1_minus_y0"].to_numpy(dtype=float)
        true_delta = oracle["true_delta_p"].to_numpy(dtype=float)
        true_net_value = oracle["true_incremental_net_value"].to_numpy(dtype=float)
        treatment_value = float(config.treatment_value)
        treatment_cost = float(config.treatment_cost)

        scenario_result = {}
        for learner_name, predicted_tau in predictions.items():
            effects = _effect_metrics(predicted_tau, true_tau, true_delta)
            predicted_net_value = (
                (-np.asarray(predicted_tau, dtype=float)) * treatment_value
                - treatment_cost
            )
            policies = {}
            for fraction in fractions:
                capacity = max(1, int(np.floor(len(factual) * fraction)))
                policies[str(fraction)] = _policy_metrics(
                    true_net_value,
                    true_delta,
                    predicted_net_value,
                    capacity,
                )
            scenario_result[learner_name] = {
                "effect_metrics": effects,
                "policy_metrics": policies,
                "learner_diagnostics": dict(learner_models[learner_name].diagnostics_),
            }
        validation_results[spec.scenario_id] = scenario_result
        validation_manifests.append({
            "scenario_id": spec.scenario_id,
            "n": int(len(factual)),
            "observed_treatment_rate": float(factual["A"].mean()),
            "observed_outcome_rate": float(factual["Y"].mean()),
            "simulator_manifest": generated["manifest"],
            "calibration": {
                "source_feature_sha256": calibration.source_feature_sha256,
                "feature_mean": list(calibration.feature_mean),
                "feature_scale": list(calibration.feature_scale),
                "assignment_intercept": calibration.assignment_intercept,
                "calibration_seed": calibration.calibration_seed,
            },
        })

    report = {
        "runner_version": "1.0.0",
        "status": "exploratory_validation_only",
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "acceptance_thresholds_frozen": False,
        "locked_test_generated": False,
        "locked_test_evaluated": False,
        "oracle_training_leakage": False,
        "prediction_frozen_before_oracle_read": True,
        "development_scenario_ids": [spec.scenario_id for spec in development_specs],
        "validation_scenario_ids": [spec.scenario_id for spec in validation_specs],
        "learner_kinds": list(learner_names),
        "learner_configurations": learner_configurations,
        "feature_names": list(feature_names),
        "seed_design": {
            "data_seed": int(data_seed),
            "model_seed": int(model_seed),
            "independent_parameter_seed_axis": False,
            "precision_based_replicate_plan": False,
        },
        "capacity_fractions": list(fractions),
        "config_overrides": overrides,
        "learner_parameter_overrides": learner_parameter_overrides,
        "training": {
            "n_rows": int(len(train_x)),
            "treatment_rate": float(train_a.mean()),
            "outcome_rate": float(train_y.mean()),
            "development_scenarios": development_manifests,
        },
        "validation": {
            "scenario_results": validation_results,
            "scenario_manifests": validation_manifests,
        },
        "limitations": [
            "The fixed registry contains two validation scenarios; validation breadth is still limited.",
            "All results are conditional on the supplied development and validation covariate frames.",
            "Repeated mechanism environments over the same development rows do not create a new customer population.",
            "No independent parameter-seed axis or precision-based replicate count is implemented.",
            "No primary estimand, minimum effect of interest, or acceptance threshold has been frozen.",
            "Locked-test scenarios are not generated or evaluated by this runner.",
            "Synthetic outcomes and economics do not establish real-customer causal validity or campaign ROI.",
        ],
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report
