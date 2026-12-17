"""Nested training/evaluation diagnostic for Phase 3 Gate 2 v2.

This is a development-only diagnostic. It deliberately keeps the Phase 1
evaluation covariates, each training fit, fitted nuisances, learned policies,
and policy weights fixed across repeated evaluation draws. Only evaluation
assignment/outcomes are regenerated within a training draw.

It does not select an inference method, change PR #57, or access validation or
locked-test mechanisms.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits, threadpool_info

from .abstention_policy_v1 import (
    PRIMARY_CAPACITY_FRACTION,
    NUISANCE_PROPENSITY_CLIP,
    _derive_seed,
    _fit_policy_nuisance,
    _policy_weights,
    _sha256_frame,
    _summarize_oracle_policy,
    dr_incremental_utility_scores,
    model_based_conditional_policy_standard_error,
    select_policy_with_abstention,
    simultaneous_policy_value_bounds,
    variance_only_policy_value_bounds,
)
from .gate2_v2_variance import (
    evaluate_conditional_variance_candidates,
    fit_oof_residual_moment_models,
)

from .estimators import MetaLearner, SUPPORTED_LEARNERS
from .scenario_registry_v1 import get_scenarios, make_config
from .simulator_v1 import fit_simulator_calibration, generate_causal_dataset


ROOT_SEED = 20261215
SPLIT_SEED = 20261215
TRAINING_REPLICATE_START = 550
N_TRAINING_DRAWS = 20
N_EVALUATION_DRAWS = 200
PRIMARY_CONFIDENCE_LEVEL = 0.95
ID_COLUMN = "customerID"
METADATA_COLUMNS = ("E", "T", "Churn", "A", "Y")


def plugin_model_based_policy_value_bounds(
    scores_by_policy: dict,
    weights_by_policy: dict,
    estimated_propensity,
    mu0,
    mu1,
    *,
    treatment_value: float,
    confidence_level: float = PRIMARY_CONFIDENCE_LEVEL,
) -> dict:
    """Plug-in conditional SE using fitted nuisance predictions only."""
    if not scores_by_policy or set(scores_by_policy) != set(weights_by_policy):
        raise ValueError("score and policy-weight mappings must have identical non-empty keys")
    baseline = simultaneous_policy_value_bounds(
        scores_by_policy, confidence_level=confidence_level
    )
    clipped_propensity = np.clip(
        np.asarray(estimated_propensity, dtype=float).reshape(-1),
        *NUISANCE_PROPENSITY_CLIP,
    )
    control = np.asarray(mu0, dtype=float).reshape(-1)
    treated = np.asarray(mu1, dtype=float).reshape(-1)
    result = {}
    for name in scores_by_policy:
        score_values = np.asarray(scores_by_policy[name], dtype=float).reshape(-1)
        weights = np.asarray(weights_by_policy[name], dtype=float).reshape(-1)
        if score_values.shape != weights.shape:
            raise ValueError("each policy score vector must align with its policy weights")
        if not (score_values.shape == clipped_propensity.shape == control.shape == treated.shape):
            raise ValueError("all plug-in variance vectors must align with evaluation rows")
        standard_error = model_based_conditional_policy_standard_error(
            weights, clipped_propensity, control, treated,
            treatment_value=treatment_value,
        )
        estimate = baseline[name]["value_estimate_per_eligible"]
        critical = baseline[name]["critical_value_bonferroni_one_sided"]
        result[name] = {
            **baseline[name],
            "standard_error": standard_error,
            "simultaneous_lcb_per_eligible": estimate - critical * standard_error,
            "method": "plugin_model_based_conditional_variance",
            "variance_inputs": ["estimated_propensity", "fitted_mu0", "fitted_mu1"],
            "propensity_clip": list(NUISANCE_PROPENSITY_CLIP),
        }
    return result


def derive_nested_seed(
    root_seed: int,
    scenario_index: int,
    training_replicate: int,
    evaluation_draw: int,
    stream_id: int,
) -> int:
    """Derive a deterministic seed from distinct nested experiment axes."""
    if min(root_seed, scenario_index, training_replicate, evaluation_draw, stream_id) < 0:
        raise ValueError("seed coordinates must be non-negative integers")
    sequence = np.random.SeedSequence(
        [
            int(root_seed),
            int(scenario_index),
            int(training_replicate),
            int(evaluation_draw),
            int(stream_id),
        ]
    )
    words = sequence.generate_state(2, dtype=np.uint32)
    return (int(words[0]) << 32) | int(words[1])


def summarize_error_decomposition(errors_by_training_draw: np.ndarray) -> dict:
    """Decompose error MSE into evaluation noise and training-stage components.

    Rows are training draws; columns are repeated evaluation draws. Each entry
    is estimate minus that training draw's own finite-cohort oracle policy value.
    This avoids treating changing learned policies as if they shared one target.
    """
    errors = np.asarray(errors_by_training_draw, dtype=float)
    if errors.ndim != 2 or errors.shape[0] < 2 or errors.shape[1] < 2:
        raise ValueError("errors must be a 2D array with at least two draws per axis")
    if not np.isfinite(errors).all():
        raise ValueError("errors must be finite")

    conditional_bias = errors.mean(axis=1)
    within_evaluation_variance = errors.var(axis=1, ddof=0)
    mean_bias = float(conditional_bias.mean())
    within = float(within_evaluation_variance.mean())

    # Descriptive finite-grid decomposition uses population moments and closes
    # exactly to the empirical MSE over the observed nested grid.
    between_raw = float(conditional_bias.var(ddof=0))
    squared_mean_bias = mean_bias**2
    decomposed_mse = within + between_raw + squared_mean_bias
    empirical_mse = float(np.mean(np.square(errors)))
    if not np.isclose(decomposed_mse, empirical_mse, rtol=1e-10, atol=1e-12):
        raise AssertionError("nested error MSE decomposition failed its identity check")

    # Each row mean estimates a training-conditional bias using m evaluation
    # draws. Its Monte Carlo variance is approximately sigma_T^2 / m.
    # Subtract the average within-training variance / m from the unbiased
    # across-training sample variance. Do not truncate negative estimates:
    # a negative value signals that 20 training draws do not resolve this
    # variance component at the available evaluation precision.
    n_training, n_evaluation = errors.shape
    correction = within / n_evaluation
    corrected_between = float(conditional_bias.var(ddof=1) - correction)
    corrected_decomposition = within + corrected_between + squared_mean_bias
    return {
        "mean_conditional_bias": mean_bias,
        "between_training_conditional_bias_variance": between_raw,
        "raw_descriptive_between_training_conditional_bias_variance": between_raw,
        "finite_evaluation_sample_correction": correction,
        "finite_evaluation_sample_corrected_between_training_conditional_bias_variance": corrected_between,
        "corrected_variance_component_may_be_negative": bool(corrected_between < 0.0),
        "mean_within_training_evaluation_error_variance": within,
        "squared_mean_bias": squared_mean_bias,
        "decomposed_total_error_mse": decomposed_mse,
        "finite_evaluation_corrected_decomposition_mse": corrected_decomposition,
        "empirical_total_error_mse": empirical_mse,
        "decomposition_identity_absolute_error": abs(decomposed_mse - empirical_mse),
        "training_draws": int(n_training),
        "evaluation_draws_per_training": int(n_evaluation),
        "training_variance_precision_note": (
            "The corrected between-training component is a method-of-moments estimate "
            "from only the observed training draws; it is exploratory and may be negative."
        ),
    }


def _validate_covariates(covariates: pd.DataFrame, id_column: str) -> tuple[pd.DataFrame, list[str]]:
    if not isinstance(covariates, pd.DataFrame) or covariates.empty:
        raise ValueError("covariates must be a non-empty DataFrame")
    if id_column not in covariates:
        raise ValueError(f"missing id column: {id_column}")
    metadata = [column for column in METADATA_COLUMNS if column in covariates.columns]
    frame = covariates.drop(columns=metadata).copy()
    feature_columns = [column for column in frame.columns if column != id_column]
    if not feature_columns:
        raise ValueError("no pre-treatment feature columns remain")
    if any(str(column).startswith(("true_", "oracle_", "synthetic_")) for column in feature_columns):
        raise ValueError("oracle/economic columns are forbidden in covariates")
    values = frame[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("covariates must be finite numeric features")
    ids = frame[id_column]
    if ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError("customer identifiers must be non-null and unique")
    return frame, feature_columns


def _load_learner_overrides(selected_config_path: Path | str) -> tuple[dict, str]:
    frozen = json.loads(Path(selected_config_path).read_text(encoding="utf-8"))
    digest = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if frozen.get("confirmatory") is not False or frozen.get("decision_grade") is not False:
        raise ValueError("selected learner manifest must remain exploratory")
    configurations = frozen.get("learner_configurations", {})
    if set(configurations) != set(SUPPORTED_LEARNERS):
        raise ValueError("selected learner manifest must contain S/T/X/R/DR")
    overrides = {}
    for kind, config in configurations.items():
        params = {}
        for key in ("hist_gradient_boosting", "propensity_logistic", "propensity_clip"):
            if config.get(key) is not None:
                params[key] = config[key]
        if params:
            overrides[kind] = params
    return overrides, digest


def _summarize_training_draw(
    scenario_id: str,
    training_replicate: int,
    evaluation_rows: list[dict],
    exact_null: bool,
) -> dict:
    result = {
        "scenario_id": scenario_id,
        "training_replicate": int(training_replicate),
        "evaluation_draws": len(evaluation_rows),
        "exact_null": bool(exact_null),
        "joint_coverage_count": int(sum(row["joint_covered"] for row in evaluation_rows)),
        "joint_coverage_rate": float(np.mean([row["joint_covered"] for row in evaluation_rows])),
        "false_action_count": (
            int(sum(row["selected_nonzero_policy"] for row in evaluation_rows))
            if exact_null else None
        ),
        "false_action_rate": (
            float(np.mean([row["selected_nonzero_policy"] for row in evaluation_rows]))
            if exact_null else None
        ),
        "selected_policy_frequency": {
            name: float(np.mean([row["selected_policy"] == name for row in evaluation_rows]))
            for name in ("no_action", *SUPPORTED_LEARNERS)
        },
        "policies": {},
    }
    for kind in SUPPORTED_LEARNERS:
        estimates = np.asarray([row["policies"][kind]["estimate"] for row in evaluation_rows])
        standard_errors = np.asarray([row["policies"][kind]["standard_error"] for row in evaluation_rows])
        truths = np.asarray([row["policies"][kind]["true_value"] for row in evaluation_rows])
        errors = estimates - truths
        z = np.divide(
            errors,
            standard_errors,
            out=np.full_like(errors, np.nan, dtype=float),
            where=standard_errors > 0.0,
        )
        finite_z = z[np.isfinite(z)]
        result["policies"][kind] = {
            "mean_estimate": float(estimates.mean()),
            "empirical_evaluation_sd": float(estimates.std(ddof=1)),
            "mean_reported_full_score_se": float(standard_errors.mean()),
            "empirical_sd_to_mean_se_ratio": (
                float(estimates.std(ddof=1) / standard_errors.mean())
                if standard_errors.mean() > 0.0 else None
            ),
            "mean_true_policy_value": float(truths.mean()),
            "mean_conditional_estimation_error": float(errors.mean()),
            "standardized_error_mean": float(finite_z.mean()) if finite_z.size else None,
            "standardized_error_sd": float(finite_z.std(ddof=1)) if finite_z.size > 1 else None,
            "standardized_error_q95": float(np.quantile(finite_z, 0.95)) if finite_z.size else None,
            "standardized_error_q99": float(np.quantile(finite_z, 0.99)) if finite_z.size else None,
            "marginal_coverage_count": int(sum(row["policies"][kind]["covered"] for row in evaluation_rows)),
            "marginal_coverage_rate": float(np.mean([row["policies"][kind]["covered"] for row in evaluation_rows])),
        }
    result["variance_only_joint_coverage_count"] = int(sum(
        all(row["variance_only_policies"][kind]["covered"] for kind in SUPPORTED_LEARNERS)
        for row in evaluation_rows
    ))
    result["variance_only_joint_coverage_rate"] = float(np.mean([
        all(row["variance_only_policies"][kind]["covered"] for kind in SUPPORTED_LEARNERS)
        for row in evaluation_rows
    ]))
    result["plugin_model_based_joint_coverage_count"] = int(sum(
        all(row["plugin_model_based_policies"][kind]["covered"] for kind in SUPPORTED_LEARNERS)
        for row in evaluation_rows
    ))
    result["plugin_model_based_joint_coverage_rate"] = float(np.mean([
        all(row["plugin_model_based_policies"][kind]["covered"] for kind in SUPPORTED_LEARNERS)
        for row in evaluation_rows
    ]))
    result["variance_only_policies"] = {}
    for kind in SUPPORTED_LEARNERS:
        estimates = np.asarray([row["policies"][kind]["estimate"] for row in evaluation_rows])
        truths = np.asarray([row["policies"][kind]["true_value"] for row in evaluation_rows])
        standard_errors = np.asarray([
            row["variance_only_policies"][kind]["standard_error"] for row in evaluation_rows
        ])
        baseline_standard_errors = np.asarray([
            row["policies"][kind]["standard_error"] for row in evaluation_rows
        ])
        errors = estimates - truths
        z = np.divide(
            errors,
            standard_errors,
            out=np.full_like(errors, np.nan, dtype=float),
            where=standard_errors > 0.0,
        )
        finite_z = z[np.isfinite(z)]
        result["variance_only_policies"][kind] = {
            "mean_conditional_standard_error": float(standard_errors.mean()),
            "mean_variance_only_to_full_score_se_ratio": (
                float(np.mean(standard_errors / baseline_standard_errors))
                if np.all(baseline_standard_errors > 0.0) else None
            ),
            "empirical_evaluation_sd": float(estimates.std(ddof=1)),
            "empirical_sd_to_mean_conditional_se_ratio": (
                float(estimates.std(ddof=1) / standard_errors.mean())
                if standard_errors.mean() > 0.0 else None
            ),
            "standardized_error_mean": float(finite_z.mean()) if finite_z.size else None,
            "standardized_error_sd": float(finite_z.std(ddof=1)) if finite_z.size > 1 else None,
            "standardized_error_q95": float(np.quantile(finite_z, 0.95)) if finite_z.size else None,
            "standardized_error_q99": float(np.quantile(finite_z, 0.99)) if finite_z.size else None,
            "marginal_coverage_count": int(sum(
                row["variance_only_policies"][kind]["covered"] for row in evaluation_rows
            )),
            "marginal_coverage_rate": float(np.mean([
                row["variance_only_policies"][kind]["covered"] for row in evaluation_rows
            ])),
        }
    result["plugin_model_based_policies"] = {}
    for kind in SUPPORTED_LEARNERS:
        estimates = np.asarray([row["policies"][kind]["estimate"] for row in evaluation_rows])
        truths = np.asarray([row["policies"][kind]["true_value"] for row in evaluation_rows])
        standard_errors = np.asarray([
            row["plugin_model_based_policies"][kind]["standard_error"] for row in evaluation_rows
        ])
        oracle_standard_errors = np.asarray([
            row["variance_only_policies"][kind]["standard_error"] for row in evaluation_rows
        ])
        errors = estimates - truths
        z = np.divide(errors, standard_errors, out=np.full_like(errors, np.nan), where=standard_errors > 0.0)
        finite_z = z[np.isfinite(z)]
        result["plugin_model_based_policies"][kind] = {
            "mean_conditional_standard_error": float(standard_errors.mean()),
            "mean_plugin_to_oracle_se_ratio": (
                float(np.mean(standard_errors / oracle_standard_errors))
                if np.all(oracle_standard_errors > 0.0) else None
            ),
            "empirical_evaluation_sd": float(estimates.std(ddof=1)),
            "empirical_sd_to_mean_plugin_se_ratio": (
                float(estimates.std(ddof=1) / standard_errors.mean())
                if standard_errors.mean() > 0.0 else None
            ),
            "standardized_error_mean": float(finite_z.mean()) if finite_z.size else None,
            "standardized_error_sd": float(finite_z.std(ddof=1)) if finite_z.size > 1 else None,
            "standardized_error_q95": float(np.quantile(finite_z, 0.95)) if finite_z.size else None,
            "standardized_error_q99": float(np.quantile(finite_z, 0.99)) if finite_z.size else None,
            "marginal_coverage_count": int(sum(row["plugin_model_based_policies"][kind]["covered"] for row in evaluation_rows)),
            "marginal_coverage_rate": float(np.mean([row["plugin_model_based_policies"][kind]["covered"] for row in evaluation_rows])),
        }
    for method_name in ("candidate_a_hc0", "candidate_b_conditional_moments"):
        covered_key = f"{method_name}_joint_covered"
        selected_key = f"{method_name}_selected_policy"
        nonzero_key = f"{method_name}_selected_nonzero_policy"
        result[f"{method_name}_joint_coverage_count"] = int(sum(
            row[covered_key] for row in evaluation_rows
        ))
        result[f"{method_name}_joint_coverage_rate"] = float(np.mean([
            row[covered_key] for row in evaluation_rows
        ]))
        result[f"{method_name}_selected_policy_frequency"] = {
            name: float(np.mean([row[selected_key] == name for row in evaluation_rows]))
            for name in ("no_action", *SUPPORTED_LEARNERS)
        }
        result[f"{method_name}_false_action_count"] = (
            int(sum(row[nonzero_key] for row in evaluation_rows)) if exact_null else None
        )
        result[f"{method_name}_false_action_rate"] = (
            float(np.mean([row[nonzero_key] for row in evaluation_rows]))
            if exact_null else None
        )
        result[f"{method_name}_policies"] = {}
        for kind in SUPPORTED_LEARNERS:
            policy_rows = [row["candidate_policy_results"][method_name][kind]
                           for row in evaluation_rows]
            result[f"{method_name}_policies"][kind] = {
                "mean_standard_error": float(np.mean([
                    item["standard_error"] for item in policy_rows
                ])),
                "marginal_coverage_count": int(sum(item["covered"] for item in policy_rows)),
                "marginal_coverage_rate": float(np.mean([
                    item["covered"] for item in policy_rows
                ])),
            }
    return result


def run_nested_training_eval_diagnostic(
    covariates: pd.DataFrame,
    *,
    selected_config_path: Path | str,
    output_path: Optional[Path | str] = None,
    id_column: str = ID_COLUMN,
) -> dict:
    """Run 20 training draws × 200 evaluation draws for each of six DGPs."""
    if TRAINING_REPLICATE_START < 550 or (
        TRAINING_REPLICATE_START + N_TRAINING_DRAWS - 1 > 1849
    ):
        raise AssertionError("nested diagnostic training seeds must remain in v2 selection partition")
    covariate_frame, feature_columns = _validate_covariates(covariates, id_column)
    train_frame, eval_frame = train_test_split(
        covariate_frame.reset_index(drop=True),
        test_size=0.35,
        random_state=SPLIT_SEED,
        shuffle=True,
    )
    train_frame = train_frame.reset_index(drop=True)
    eval_frame = eval_frame.reset_index(drop=True)
    train_ids = set(train_frame[id_column].astype(str))
    eval_ids = set(eval_frame[id_column].astype(str))
    if train_ids.intersection(eval_ids):
        raise AssertionError("training and evaluation customer IDs must be disjoint")

    learner_overrides, selected_config_sha256 = _load_learner_overrides(selected_config_path)
    scenarios = get_scenarios("development")
    all_evaluation_results: list[dict] = []
    all_training_results: list[dict] = []
    scenario_summaries: dict[str, dict] = {}
    used_eval_seeds: set[int] = set()

    with threadpool_limits(limits=1):
        active_threadpools = threadpool_info()

    for scenario_index, spec in enumerate(scenarios):
        scenario_training_results = []
        errors_by_policy: dict[str, list[np.ndarray]] = {kind: [] for kind in SUPPORTED_LEARNERS}
        conditional_bias_by_policy: dict[str, list[float]] = {kind: [] for kind in SUPPORTED_LEARNERS}
        within_variance_by_policy: dict[str, list[float]] = {kind: [] for kind in SUPPORTED_LEARNERS}
        true_value_by_policy: dict[str, list[float]] = {kind: [] for kind in SUPPORTED_LEARNERS}
        false_action_rates = []

        for training_offset in range(N_TRAINING_DRAWS):
            training_replicate = TRAINING_REPLICATE_START + training_offset
            train_seed = _derive_seed(ROOT_SEED, scenario_index, training_replicate, 0)
            calibration_seed = _derive_seed(ROOT_SEED, scenario_index, training_replicate, 2)
            nuisance_seed = _derive_seed(ROOT_SEED, scenario_index, training_replicate, 3)
            train_config = make_config(spec, seed=train_seed)
            calibration_config = make_config(spec, seed=calibration_seed)
            calibration = fit_simulator_calibration(
                train_frame, calibration_config, id_column=id_column
            )
            train_generated = generate_causal_dataset(
                train_frame, train_config, id_column=id_column, calibration=calibration
            )
            train_factual = train_generated["factual"]
            X_train = train_factual.loc[:, feature_columns].to_numpy(dtype=float)
            A_train = train_factual["A"].to_numpy(dtype=int)
            Y_train = train_factual["Y"].to_numpy(dtype=int)

            learner_random_states = {
                kind: _derive_seed(
                    ROOT_SEED, scenario_index, training_replicate, 100 + learner_index
                )
                for learner_index, kind in enumerate(SUPPORTED_LEARNERS)
            }
            learner_models = {}
            with threadpool_limits(limits=1):
                for kind in SUPPORTED_LEARNERS:
                    model = MetaLearner(
                        kind,
                        random_state=learner_random_states[kind],
                        learner_params=learner_overrides.get(kind),
                    )
                    model.fit(X_train, A_train, Y_train)
                    learner_models[kind] = model

            randomized_rate = (
                float(train_config.assignment_rate)
                if spec.assignment_regime == "randomized" else None
            )
            nuisance_predict = _fit_policy_nuisance(
                X_train, A_train, Y_train,
                randomized_rate=randomized_rate,
                seed=nuisance_seed,
            )
            X_eval = eval_frame.loc[:, feature_columns].to_numpy(dtype=float)
            moment_model_seed = _derive_seed(
                ROOT_SEED, scenario_index, training_replicate, 300
            )
            with threadpool_limits(limits=1):
                moment_models = fit_oof_residual_moment_models(
                    X_train, A_train, Y_train,
                    randomized_rate=randomized_rate,
                    seed=moment_model_seed,
                    n_splits=5,
                )
            with threadpool_limits(limits=1):
                policy_predictions = {
                    kind: np.asarray(model.effect(X_eval), dtype=float)
                    for kind, model in learner_models.items()
                }
                e_hat, mu0, mu1 = nuisance_predict(X_eval)

            eval_config_for_weights = make_config(spec, seed=0)
            capacity = max(1, int(np.floor(len(X_eval) * PRIMARY_CAPACITY_FRACTION)))
            policy_weights = {
                kind: _policy_weights(
                    policy_predictions[kind],
                    eval_config_for_weights.treatment_value,
                    eval_config_for_weights.treatment_cost,
                    capacity,
                )
                for kind in SUPPORTED_LEARNERS
            }

            evaluation_rows = []
            true_null = spec.effect_regime == "exact_null"
            for evaluation_draw in range(N_EVALUATION_DRAWS):
                eval_seed = derive_nested_seed(
                    ROOT_SEED, scenario_index, training_replicate, evaluation_draw, 1
                )
                if eval_seed in used_eval_seeds:
                    raise AssertionError("nested evaluation seed collision")
                used_eval_seeds.add(eval_seed)
                eval_config = make_config(spec, seed=eval_seed)
                eval_generated = generate_causal_dataset(
                    eval_frame, eval_config, id_column=id_column, calibration=calibration
                )
                eval_factual = eval_generated["factual"]
                scores = dr_incremental_utility_scores(
                    eval_factual["Y"].to_numpy(dtype=int),
                    eval_factual["A"].to_numpy(dtype=int),
                    e_hat,
                    mu0,
                    mu1,
                    treatment_value=eval_config.treatment_value,
                    treatment_cost=eval_config.treatment_cost,
                )
                weighted_scores = {
                    kind: policy_weights[kind] * scores for kind in SUPPORTED_LEARNERS
                }
                bounds = simultaneous_policy_value_bounds(
                    weighted_scores, confidence_level=PRIMARY_CONFIDENCE_LEVEL
                )
                selected_policy = select_policy_with_abstention(bounds)

                # Oracle is first read after the estimate, bounds, and selected
                # policy are fixed for this evaluation draw.
                oracle = eval_generated["oracle"]
                oracle_metrics = {
                    kind: _summarize_oracle_policy(
                        policy_weights[kind], oracle, eval_config
                    )
                    for kind in SUPPORTED_LEARNERS
                }
                # Evaluator-only variance benchmark. Oracle probabilities are
                # read only after the deployed estimate and original selector
                # have been fixed; they never enter the deployed score or policy.
                variance_bounds = variance_only_policy_value_bounds(
                    weighted_scores,
                    policy_weights,
                    oracle["true_propensity"].to_numpy(dtype=float),
                    e_hat,
                    oracle["true_p0"].to_numpy(dtype=float),
                    oracle["true_p1"].to_numpy(dtype=float),
                    mu0,
                    mu1,
                    treatment_value=eval_config.treatment_value,
                    confidence_level=PRIMARY_CONFIDENCE_LEVEL,
                )
                plugin_bounds = plugin_model_based_policy_value_bounds(
                    weighted_scores, policy_weights, e_hat, mu0, mu1,
                    treatment_value=eval_config.treatment_value,
                    confidence_level=PRIMARY_CONFIDENCE_LEVEL,
                )
                candidate_bounds = evaluate_conditional_variance_candidates(
                    y_eval=eval_factual["Y"].to_numpy(dtype=int),
                    treatment_eval=eval_factual["A"].to_numpy(dtype=int),
                    propensity_eval=e_hat,
                    mu0_eval=mu0,
                    mu1_eval=mu1,
                    X_eval=X_eval,
                    scores_by_policy=weighted_scores,
                    weights_by_policy=policy_weights,
                    moment_models=moment_models,
                    treatment_value=eval_config.treatment_value,
                    confidence_level=PRIMARY_CONFIDENCE_LEVEL,
                    include_wild_bootstrap=False,
                )
                candidate_a_bounds = candidate_bounds["candidate_a_hc0"]
                candidate_b_bounds = candidate_bounds["candidate_b_conditional_moments"]
                candidate_policy_results = {
                    "candidate_a_hc0": {},
                    "candidate_b_conditional_moments": {},
                }
                policy_results = {}
                variance_only_policy_results = {}
                plugin_policy_results = {}
                for kind in SUPPORTED_LEARNERS:
                    estimate = float(bounds[kind]["value_estimate_per_eligible"])
                    standard_error = float(bounds[kind]["standard_error"])
                    lcb = float(bounds[kind]["simultaneous_lcb_per_eligible"])
                    truth = float(
                        oracle_metrics[kind]["true_expected_incremental_value_per_eligible"]
                    )
                    policy_results[kind] = {
                        "estimate": estimate,
                        "standard_error": standard_error,
                        "lcb": lcb,
                        "true_value": truth,
                        "covered": bool(lcb <= truth),
                    }
                    variance_result = variance_bounds[kind]
                    if not np.isclose(
                        variance_result["value_estimate_per_eligible"],
                        estimate,
                        rtol=0.0,
                        atol=1e-12,
                    ):
                        raise AssertionError("variance-only benchmark changed the point estimate")
                    if variance_result["critical_value_bonferroni_one_sided"] != bounds[kind][
                        "critical_value_bonferroni_one_sided"
                    ]:
                        raise AssertionError("variance-only benchmark changed the critical value")
                    variance_only_policy_results[kind] = {
                        "standard_error": float(variance_result["standard_error"]),
                        "lcb": float(variance_result["simultaneous_lcb_per_eligible"]),
                        "covered": bool(
                            variance_result["simultaneous_lcb_per_eligible"] <= truth
                        ),
                    }
                    plugin_result = plugin_bounds[kind]
                    if not np.isclose(plugin_result["value_estimate_per_eligible"], estimate, rtol=0.0, atol=1e-12):
                        raise AssertionError("plug-in benchmark changed the point estimate")
                    if plugin_result["critical_value_bonferroni_one_sided"] != bounds[kind]["critical_value_bonferroni_one_sided"]:
                        raise AssertionError("plug-in benchmark changed the critical value")
                    plugin_policy_results[kind] = {
                        "standard_error": float(plugin_result["standard_error"]),
                        "lcb": float(plugin_result["simultaneous_lcb_per_eligible"]),
                        "covered": bool(plugin_result["simultaneous_lcb_per_eligible"] <= truth),
                    }
                    for method_name, method_bounds in (
                        ("candidate_a_hc0", candidate_a_bounds),
                        ("candidate_b_conditional_moments", candidate_b_bounds),
                    ):
                        candidate_bound = method_bounds[kind]
                        if not np.isclose(
                            candidate_bound["value_estimate_per_eligible"],
                            estimate, rtol=0.0, atol=1e-12,
                        ):
                            raise AssertionError("Gate 2 v2 variance candidate changed the point estimate")
                        if candidate_bound["critical_value_bonferroni_one_sided"] != bounds[kind][
                            "critical_value_bonferroni_one_sided"
                        ]:
                            raise AssertionError("Gate 2 v2 variance candidate changed the Student-t critical value")
                        candidate_policy_results[method_name][kind] = {
                            "standard_error": float(candidate_bound["standard_error"]),
                            "lcb": float(candidate_bound["simultaneous_lcb_per_eligible"]),
                            "covered": bool(candidate_bound["simultaneous_lcb_per_eligible"] <= truth),
                        }
                candidate_selected = candidate_bounds["selected_policy_by_candidate"]
                evaluation_row = {
                    "scenario_id": spec.scenario_id,
                    "training_replicate": int(training_replicate),
                    "evaluation_draw": int(evaluation_draw),
                    "evaluation_seed": int(eval_seed),
                    "selected_policy": selected_policy,
                    "selected_nonzero_policy": selected_policy != "no_action",
                    "exact_null": bool(true_null),
                    "joint_covered": bool(all(
                        policy_results[kind]["covered"] for kind in SUPPORTED_LEARNERS
                    )),
                    "variance_only_joint_covered": bool(all(
                        variance_only_policy_results[kind]["covered"]
                        for kind in SUPPORTED_LEARNERS
                    )),
                    "plugin_model_based_joint_covered": bool(all(
                        plugin_policy_results[kind]["covered"] for kind in SUPPORTED_LEARNERS
                    )),
                    "candidate_a_hc0_joint_covered": bool(all(
                        candidate_policy_results["candidate_a_hc0"][kind]["covered"]
                        for kind in SUPPORTED_LEARNERS
                    )),
                    "candidate_b_conditional_moments_joint_covered": bool(all(
                        candidate_policy_results["candidate_b_conditional_moments"][kind]["covered"]
                        for kind in SUPPORTED_LEARNERS
                    )),
                    "candidate_a_hc0_selected_policy": candidate_selected["candidate_a_hc0"],
                    "candidate_b_conditional_moments_selected_policy": candidate_selected[
                        "candidate_b_conditional_moments"
                    ],
                    "candidate_a_hc0_selected_nonzero_policy": (
                        candidate_selected["candidate_a_hc0"] != "no_action"
                    ),
                    "candidate_b_conditional_moments_selected_nonzero_policy": (
                        candidate_selected["candidate_b_conditional_moments"] != "no_action"
                    ),
                    "candidate_policy_results": candidate_policy_results,
                    "candidate_diagnostics": candidate_bounds["diagnostics"],
                    "policies": policy_results,
                    "variance_only_policies": variance_only_policy_results,
                    "plugin_model_based_policies": plugin_policy_results,
                }
                evaluation_rows.append(evaluation_row)
                all_evaluation_results.append(evaluation_row)

            training_summary = _summarize_training_draw(
                spec.scenario_id,
                training_replicate,
                evaluation_rows,
                true_null,
            )
            training_summary["seed_manifest"] = {
                "training_seed": int(train_seed),
                "calibration_seed": int(calibration_seed),
                "nuisance_seed": int(nuisance_seed),
                "learner_random_states": {
                    name: int(value) for name, value in learner_random_states.items()
                },
                "moment_model_seed": int(moment_model_seed),
            }
            scenario_training_results.append(training_summary)
            all_training_results.append(training_summary)
            if true_null:
                false_action_rates.append(training_summary["false_action_rate"])

            for kind in SUPPORTED_LEARNERS:
                estimates = np.asarray([
                    row["policies"][kind]["estimate"] for row in evaluation_rows
                ])
                truths = np.asarray([
                    row["policies"][kind]["true_value"] for row in evaluation_rows
                ])
                errors = estimates - truths
                errors_by_policy[kind].append(errors)
                conditional_bias_by_policy[kind].append(float(errors.mean()))
                within_variance_by_policy[kind].append(float(errors.var(ddof=0)))
                true_value_by_policy[kind].append(float(truths.mean()))

        policy_summaries = {}
        for kind in SUPPORTED_LEARNERS:
            error_matrix = np.vstack(errors_by_policy[kind])
            decomposition = summarize_error_decomposition(error_matrix)
            bias_values = np.asarray(conditional_bias_by_policy[kind], dtype=float)
            within_values = np.asarray(within_variance_by_policy[kind], dtype=float)
            true_values = np.asarray(true_value_by_policy[kind], dtype=float)
            policy_summaries[kind] = {
                **decomposition,
                "between_training_true_policy_value_variance": float(true_values.var(ddof=0)),
                "mean_within_training_empirical_evaluation_sd": float(np.mean(np.sqrt(within_values))),
                "sd_of_training_conditional_bias": float(bias_values.std(ddof=0)),
                "training_draws": N_TRAINING_DRAWS,
                "evaluation_draws_per_training": N_EVALUATION_DRAWS,
            }

        scenario_summaries[spec.scenario_id] = {
            "training_draws": N_TRAINING_DRAWS,
            "evaluation_draws_per_training": N_EVALUATION_DRAWS,
            "total_evaluation_draws": N_TRAINING_DRAWS * N_EVALUATION_DRAWS,
            "exact_null": bool(spec.effect_regime == "exact_null"),
            "mean_joint_coverage_rate_across_training_draws": float(np.mean([
                item["joint_coverage_rate"] for item in scenario_training_results
            ])),
            "sd_joint_coverage_rate_across_training_draws": float(np.std([
                item["joint_coverage_rate"] for item in scenario_training_results
            ], ddof=1)),
            "mean_variance_only_joint_coverage_rate_across_training_draws": float(np.mean([
                item["variance_only_joint_coverage_rate"] for item in scenario_training_results
            ])),
            "sd_variance_only_joint_coverage_rate_across_training_draws": float(np.std([
                item["variance_only_joint_coverage_rate"] for item in scenario_training_results
            ], ddof=1)),
            "mean_plugin_model_based_joint_coverage_rate_across_training_draws": float(np.mean([
                item["plugin_model_based_joint_coverage_rate"] for item in scenario_training_results
            ])),
            "sd_plugin_model_based_joint_coverage_rate_across_training_draws": float(np.std([
                item["plugin_model_based_joint_coverage_rate"] for item in scenario_training_results
            ], ddof=1)),
            "candidate_method_summaries": {
                method_name: {
                    "mean_joint_coverage_rate_across_training_draws": float(np.mean([
                        item[f"{method_name}_joint_coverage_rate"]
                        for item in scenario_training_results
                    ])),
                    "sd_joint_coverage_rate_across_training_draws": float(np.std([
                        item[f"{method_name}_joint_coverage_rate"]
                        for item in scenario_training_results
                    ], ddof=1)),
                    "mean_false_action_rate_across_training_draws": (
                        float(np.mean([
                            item[f"{method_name}_false_action_rate"]
                            for item in scenario_training_results
                        ])) if spec.effect_regime == "exact_null" else None
                    ),
                    "selected_policy_frequency": {
                        name: float(np.mean([
                            item[f"{method_name}_selected_policy_frequency"][name]
                            for item in scenario_training_results
                        ]))
                        for name in ("no_action", *SUPPORTED_LEARNERS)
                    },
                }
                for method_name in ("candidate_a_hc0", "candidate_b_conditional_moments")
            },
            "mean_false_action_rate_across_training_draws": (
                float(np.mean(false_action_rates)) if false_action_rates else None
            ),
            "sd_false_action_rate_across_training_draws": (
                float(np.std(false_action_rates, ddof=1)) if len(false_action_rates) > 1 else None
            ),
            "policy_error_decomposition": policy_summaries,
            "training_draw_results": scenario_training_results,
        }

    report = {
        "protocol": "phase3_gate2_v2_nested_training_eval_conditional_residual_variance_diagnostic_v1",
        "base_diagnostic_protocol": "phase3_nested_training_eval_variance_only_benchmark_v1",
        "protocol_version": "1.0.0",
        "status": "development_diagnostic_only",
        "confirmatory": False,
        "decision_grade": False,
        "candidate_selection_performed": False,
        "candidate_policy_selection_performed": True,
        "inference_candidate_selected": False,
        "acceptance_indices_accessed": False,
        "locked_mechanisms_accessed": False,
        "source_commit_sha": os.environ.get("GITHUB_SHA"),
        "inference_method_selected": False,
        "real_customer_targeting_authorized": False,
        "validation_generated": False,
        "locked_test_generated": False,
        "oracle_training_leakage": False,
        "inference_scope": (
            "Fixed Phase 1 evaluation covariates and each training draw's fitted models, "
            "nuisance functions, learned policies, and policy weights; the evaluator-only "
            "variance calculation additionally conditions on the simulator's row-level "
            "oracle state, including latent state where present."
        ),
        "gate2_v2_conditional_residual_candidates": {
            "status": "exploratory_nested_development_comparison",
            "candidates": ["candidate_a_hc0", "candidate_b_conditional_moments"],
            "training_only_oof_nuisance_folds": 5,
            "candidate_a_variance": "V^2/n^2 * sum_i w_i^2 * (R_i - muhat_R(X_i))^2",
            "candidate_b_variance": "V^2/n^2 * sum_i w_i^2 * max(M2hat_R(X_i)-muhat_R(X_i)^2,0)",
            "candidate_specific_selector_applied": True,
            "point_estimates_changed": False,
            "policy_weights_changed": False,
            "acceptance_indices_accessed": False,
            "limitation": "OOF training residual moments are learned from fold-specific nuisance fits and transported to evaluation residuals formed with the full-training nuisance fit; finite-sample transport is an explicit assumption. This nested study is a diagnostic only, not the 1,300-replicate method-selection screen.",
        },
        "plugin_model_based_benchmark": {
            "status": "development_candidate_comparison",
            "method": "plug-in Bernoulli conditional variance using fitted outcome probabilities and clipped fitted propensity",
            "variance_inputs": ["e_hat", "mu0", "mu1"],
            "simulator_oracle_inputs_used_in_candidate_variance": False,
            "point_estimates_changed": False,
            "policy_weights_changed": False,
            "critical_values_changed": False,
            "selection_decisions_changed": False,
            "deployable_candidate": "potentially_estimable_from_observed_data; not validated or authorized for deployment",
            "limitation": "Conditional on fixed fitted nuisance functions, policies, policy weights, and evaluation covariates; does not include nuisance-estimation or policy-learning uncertainty.",
        },
        "variance_only_benchmark": {
            "status": "evaluator_only_comparison",
            "method": "exact conditional variance of the combined deployed AIPW residual contribution, including its covariance term",
            "policy_family": list(SUPPORTED_LEARNERS),
            "family_size": len(SUPPORTED_LEARNERS),
            "point_estimates_changed": False,
            "policy_weights_changed": False,
            "critical_values_changed": False,
            "selection_decisions_changed": False,
            "oracle_inputs_used_only_for_variance": [
                "true_propensity", "true_p0", "true_p1"
            ],
            "fitted_nuisance_inputs": ["e_hat", "mu0", "mu1"],
            "false_action_rate": "not recalculated; original selector decisions are retained unchanged",
            "deployable_candidate": False,
        },
        "design": {
            "root_seed": ROOT_SEED,
            "covariate_split_seed": SPLIT_SEED,
            "training_replicate_indices": [
                TRAINING_REPLICATE_START,
                TRAINING_REPLICATE_START + N_TRAINING_DRAWS - 1,
            ],
            "method_selection_partition_indices": [550, 1849],
            "reserved_acceptance_partition_indices": [1850, 3149],
            "training_seed_derivation": "_derive_seed(root_seed, scenario_index, training_replicate, stream_id)",
            "evaluation_seed_derivation": "SeedSequence([root_seed, scenario_index, training_replicate, evaluation_draw, stream_id=1])",
            "training_draws_per_mechanism": N_TRAINING_DRAWS,
            "evaluation_draws_per_training": N_EVALUATION_DRAWS,
            "evaluation_draws_per_mechanism": N_TRAINING_DRAWS * N_EVALUATION_DRAWS,
            "development_scenario_ids": [spec.scenario_id for spec in scenarios],
            "primary_confidence_level": PRIMARY_CONFIDENCE_LEVEL,
            "primary_bound": "one-sided Student-t lower bounds, Bonferroni across five learned policies",
            "fixed_between_evaluation_draws": [
                "Phase 1 evaluation covariate rows and customer IDs",
                "training covariate rows and customer IDs",
                "training factual draw within each training replicate",
                "fitted S/T/X/R/DR learner models",
                "fitted policy nuisance models and evaluation predictions",
                "five learned policy weight vectors",
                "simulator calibration fitted from the training covariates",
            ],
            "regenerated_for_each_evaluation_draw": [
                "evaluation treatment assignment",
                "evaluation binary six-month churn outcome",
                "simulator evaluation seed and factual/oracle draw",
            ],
            "seed_partition": (
                "Training replicate identifiers 550-569 are a diagnostic subset of the "
                "pre-registered v2 selection partition 550-1849. Nested evaluation seeds "
                "use a separate five-coordinate SeedSequence namespace. No indices "
                "1850-3149 are generated or inspected."
            ),
        },
        "inputs": {
            "covariates_path_contract": "data/splits/train.csv",
            "selected_config_path_contract": "configs/phase3_tuning_selected_v1.json",
            "covariates_sha256": _sha256_frame(covariate_frame),
            "training_covariates_sha256": _sha256_frame(train_frame),
            "evaluation_covariates_sha256": _sha256_frame(eval_frame),
            "selected_config_sha256": selected_config_sha256,
            "diagnostic_module_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "candidate_variance_module_sha256": hashlib.sha256(
                Path(__file__).with_name("gate2_v2_variance.py").read_bytes()
            ).hexdigest(),
            "base_policy_module_sha256": hashlib.sha256(
                Path(__file__).with_name("abstention_policy_v1.py").read_bytes()
            ).hexdigest(),
            "simulator_module_sha256": hashlib.sha256(
                Path(__file__).with_name("simulator_v1.py").read_bytes()
            ).hexdigest(),
            "scenario_registry_module_sha256": hashlib.sha256(
                Path(__file__).with_name("scenario_registry_v1.py").read_bytes()
            ).hexdigest(),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "threadpools": active_threadpools,
        },
        "scenario_summaries": scenario_summaries,
        "training_draw_results": all_training_results,
        "evaluation_draw_results": all_evaluation_results,
        "limitations": [
            "This is a nested variance/bias decomposition, not a Gate 2 acceptance run.",
            "Only the six registered development mechanisms are generated.",
            "The four locked mechanisms and both validation mechanisms are not generated or inspected.",
            "The existing full-score Student-t/Bonferroni procedure is a historical comparator, not a validated fixed-cohort variance method.",
            "The nested comparison evaluates Candidate A HC0 and Candidate B conditional-moment Student-t bounds with candidate-specific positive-LCB abstention decisions. Candidate A wild-bootstrap critical values are implemented and unit-tested but are disabled in this 24,000-draw nested run; they require a separate paired diagnostic before consideration.",
            "The variance-only benchmark uses simulator oracle propensity and outcome probabilities only in the evaluator-side variance calculation; it is not deployable and does not authorize policy selection.",
            "The variance-only comparison conditions on the simulator's row-level oracle state, including hidden latent state in mechanisms where it exists; this is an oracle diagnostic, not an estimable real-world variance procedure.",
            "The plug-in candidate uses only fitted nuisance predictions for its standard errors; simulator truth is used only by the evaluator to calculate coverage and compare against the oracle benchmark.",
            "The plug-in candidate assumes the fitted nuisance probabilities adequately describe the conditional assignment/outcome law; misspecification can invalidate its variance calibration.",
            "Candidate-specific lower bounds are passed through the unchanged positive-LCB abstention selector for diagnostic comparison; this is not selection of an inference method. The evaluator-only variance benchmark retains the original selector decisions unchanged and does not pass its oracle lower bounds to the selector.",
            "The target is the finite Phase 1 evaluation cohort for each training draw's fixed learned policy; it does not support transport to new customers.",
            "The between-training component is computed from conditional estimation errors relative to each training draw's own policy-specific oracle value, not from raw estimates with changing targets.",
            "Results are synthetic and do not establish causal validity for real customers or production targeting.",
        ],
    }
    if len(used_eval_seeds) != (
        len(scenarios) * N_TRAINING_DRAWS * N_EVALUATION_DRAWS
    ):
        raise AssertionError("unexpected nested evaluation seed count")
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report
