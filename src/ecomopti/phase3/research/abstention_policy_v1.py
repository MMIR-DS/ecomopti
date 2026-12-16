"""Development-only risk-aware policy-value pilot, protocol version 1.9.1.

Policies are learned on a training split and evaluated on a disjoint factual
sample. An honest sample-split DR/AIPW utility score is used for policy-value
inference with Student-t/Bonferroni and Gaussian multiplier max-t bounds.
No-action is a known zero-value policy. Oracle data are evaluator-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits, threadpool_info

from .estimators import MetaLearner, SUPPORTED_LEARNERS
from .policy import fractional_top_k_weights
from .scenario_registry_v1 import get_scenarios, make_config
from .simulator_v1 import fit_simulator_calibration, generate_causal_dataset


PRIMARY_CONFIDENCE_LEVEL = 0.95
SENSITIVITY_CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)
PRIMARY_CAPACITY_FRACTION = 0.10
MULTIPLIER_BOOTSTRAP_REPLICATES = 9999
CONDITIONAL_RANDOMIZATION_REPLICATES = 1999
NUISANCE_PROPENSITY_CLIP = (0.025, 0.975)
NUISANCE_HGB_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


def _sha256_array(values) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _sha256_frame(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _derive_seed(root_seed: int, scenario_index: int, replicate: int, stream_id: int) -> int:
    """Derive a reproducible 32-bit seed from independent labeled axes."""
    sequence = np.random.SeedSequence([
        int(root_seed), int(scenario_index), int(replicate), int(stream_id)
    ])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _validate_confidence_levels(levels) -> tuple[float, ...]:
    values = tuple(float(value) for value in levels)
    if not values or len(set(values)) != len(values):
        raise ValueError("confidence levels must be non-empty and unique")
    if any(not 0.5 < value < 1.0 for value in values):
        raise ValueError("confidence levels must be between 0.5 and 1")
    return values


def _reliability_bins(predicted, reference, *, n_bins: int = 10) -> list[dict]:
    """Equal-count reliability bins comparing predictions with a reference."""
    prediction = np.asarray(predicted, dtype=float).reshape(-1)
    target = np.asarray(reference, dtype=float).reshape(-1)
    if prediction.shape != target.shape or prediction.size == 0:
        raise ValueError("reliability inputs must be non-empty and aligned")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("reliability inputs must be finite")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    order = np.argsort(prediction, kind="mergesort")
    groups = np.array_split(order, min(n_bins, len(order)))
    return [
        {
            "n": int(len(indices)),
            "mean_prediction": float(np.mean(prediction[indices])),
            "mean_reference": float(np.mean(target[indices])),
            "calibration_gap": float(
                np.mean(prediction[indices]) - np.mean(target[indices])
            ),
        }
        for indices in groups
        if len(indices)
    ]


def _binary_probability_diagnostics(predicted, observed, reference_probability) -> dict:
    """Evaluator-only calibration and proper-score diagnostics for a binary model."""
    prediction = np.asarray(predicted, dtype=float).reshape(-1)
    outcome = np.asarray(observed, dtype=float).reshape(-1)
    reference = np.asarray(reference_probability, dtype=float).reshape(-1)
    if not (prediction.shape == outcome.shape == reference.shape) or prediction.size == 0:
        raise ValueError("probability diagnostic inputs must be non-empty and aligned")
    if not all(np.isfinite(value).all() for value in (prediction, outcome, reference)):
        raise ValueError("probability diagnostic inputs must be finite")
    if (
        ((prediction < 0.0) | (prediction > 1.0)).any()
        or ((reference < 0.0) | (reference > 1.0)).any()
        or not np.isin(outcome, [0.0, 1.0]).all()
    ):
        raise ValueError("probabilities must lie in [0,1] and outcomes must be binary")
    clipped = np.clip(prediction, 1e-8, 1.0 - 1e-8)
    return {
        "n": int(len(prediction)),
        "brier_score_factual": float(np.mean(np.square(prediction - outcome))),
        "log_loss_factual": float(
            -np.mean(outcome * np.log(clipped) + (1.0 - outcome) * np.log(1.0 - clipped))
        ),
        "calibration_in_large_factual": float(np.mean(prediction) - np.mean(outcome)),
        "mean_prediction": float(np.mean(prediction)),
        "mean_factual_outcome": float(np.mean(outcome)),
        "oracle_mae": float(np.mean(np.abs(prediction - reference))),
        "oracle_rmse": float(np.sqrt(np.mean(np.square(prediction - reference)))),
        "oracle_bias": float(np.mean(prediction - reference)),
        "oracle_reliability_bins": _reliability_bins(prediction, reference),
        "factual_reliability_bins": _reliability_bins(prediction, outcome),
    }


def _policy_score_distribution_diagnostics(
    scores,
    weights,
    *,
    true_value: float,
    plugin_se: float,
    residual_second_moment_se: float,
    oracle_conditional_se: float,
) -> dict:
    """Describe sparse DR score tails without changing policy selection."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    inclusion = np.asarray(weights, dtype=float).reshape(-1)
    if values.shape != inclusion.shape or values.size < 2:
        raise ValueError("score and policy-weight inputs must align with at least two rows")
    if not np.isfinite(values).all() or not np.isfinite(inclusion).all():
        raise ValueError("score and policy-weight inputs must be finite")
    if ((inclusion < 0.0) | (inclusion > 1.0)).any():
        raise ValueError("policy weights must lie in [0,1]")
    centered = values - float(np.mean(values))
    centered_square = np.square(centered)
    square_total = float(centered_square.sum())
    sample_sd = float(np.std(values, ddof=1))
    sample_se = sample_sd / np.sqrt(len(values))
    variance_mean = float(np.mean(centered_square))
    if variance_mean > 0.0:
        skewness = float(np.mean(centered ** 3) / variance_mean ** 1.5)
        excess_kurtosis = float(np.mean(centered ** 4) / variance_mean ** 2 - 3.0)
    else:
        skewness = None
        excess_kurtosis = None
    sorted_squares = np.sort(centered_square)[::-1]
    top_one = max(1, int(np.ceil(0.01 * len(values))))
    top_five = max(1, int(np.ceil(0.05 * len(values))))
    weight_sum = float(inclusion.sum())
    squared_weight_sum = float(np.square(inclusion).sum())

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator > 0.0 else None

    return {
        "n_evaluation_rows": int(len(values)),
        "score_mean": float(np.mean(values)),
        "score_sample_sd": sample_sd,
        "score_sample_standard_error": float(sample_se),
        "score_skewness": skewness,
        "score_excess_kurtosis": excess_kurtosis,
        "nonzero_score_fraction": float(np.mean(np.abs(values) > 1e-12)),
        "max_absolute_standardized_contribution": (
            ratio(float(np.max(np.abs(centered))), len(values) * sample_se)
        ),
        "top_1pct_squared_deviation_share": ratio(
            float(sorted_squares[:top_one].sum()), square_total
        ),
        "top_5pct_squared_deviation_share": ratio(
            float(sorted_squares[:top_five].sum()), square_total
        ),
        "max_squared_deviation_share": ratio(
            float(sorted_squares[0]), square_total
        ),
        "selected_weight_sum": weight_sum,
        "effective_selected_sample_size": (
            ratio(weight_sum ** 2, squared_weight_sum)
        ),
        "true_policy_value_per_eligible": float(true_value),
        "estimation_error_per_eligible": float(np.mean(values) - true_value),
        "standardized_estimation_error": (
            ratio(float(np.mean(values) - true_value), sample_se)
        ),
        "sample_to_plugin_se_ratio": ratio(sample_se, plugin_se),
        "sample_to_residual_second_moment_se_ratio": ratio(
            sample_se, residual_second_moment_se
        ),
        "sample_to_oracle_conditional_se_ratio": ratio(
            sample_se, oracle_conditional_se
        ),
    }


def dr_incremental_utility_scores(
    y, treatment, propensity, mu0, mu1, *, treatment_value: float,
    treatment_cost: float, propensity_clip=NUISANCE_PROPENSITY_CLIP,
) -> np.ndarray:
    """AIPW score for value reduction (p0-p1) times value, less treatment cost."""
    y = np.asarray(y, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    m0 = np.asarray(mu0, dtype=float).reshape(-1)
    m1 = np.asarray(mu1, dtype=float).reshape(-1)
    if not (y.shape == a.shape == e.shape == m0.shape == m1.shape):
        raise ValueError("AIPW inputs must have identical shapes")
    if y.size < 2 or not all(np.isfinite(v).all() for v in (y, a, e, m0, m1)):
        raise ValueError("AIPW inputs must be finite and contain at least two rows")
    if not np.isin(a, [0, 1]).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("AIPW requires binary treatment and outcome")
    if ((e < 0.0) | (e > 1.0)).any():
        raise ValueError("propensities must lie in [0, 1] before clipping")
    if not np.isfinite([treatment_value, treatment_cost]).all():
        raise ValueError("treatment value and cost must be finite")
    lower, upper = map(float, propensity_clip)
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("propensity_clip must satisfy 0 < lower < upper < 1")
    if treatment_value < 0.0 or treatment_cost < 0.0:
        raise ValueError("treatment value and cost must be non-negative")
    e = np.clip(e, lower, upper)
    delta_score = (
        m0 - m1
        + (1 - a) * (y - m0) / (1.0 - e)
        - a * (y - m1) / e
    )
    result = float(treatment_value) * delta_score - float(treatment_cost)
    if not np.isfinite(result).all():
        raise ValueError("AIPW utility scores must be finite")
    return result


def simultaneous_policy_value_bounds(
    scores_by_policy: Mapping[str, np.ndarray],
    *, confidence_level: float = PRIMARY_CONFIDENCE_LEVEL,
) -> dict:
    """One-sided Bonferroni simultaneous lower bounds for a fixed policy menu."""
    if not scores_by_policy:
        raise ValueError("at least one nonzero policy is required")
    if not 0.5 < float(confidence_level) < 1.0:
        raise ValueError("confidence_level must be between 0.5 and 1")
    names = tuple(scores_by_policy)
    arrays = {
        name: np.asarray(scores_by_policy[name], dtype=float).reshape(-1)
        for name in names
    }
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise ValueError("policy score arrays must have equal length of at least two")
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("policy score arrays must be finite")
    n = next(iter(lengths))
    alpha = 1.0 - float(confidence_level)
    critical = float(student_t.ppf(1.0 - alpha / len(names), df=n - 1))
    result = {}
    for name, values in arrays.items():
        estimate = float(values.mean())
        standard_error = float(values.std(ddof=1) / np.sqrt(n))
        result[name] = {
            "value_estimate_per_eligible": estimate,
            "standard_error": standard_error,
            "simultaneous_lcb_per_eligible": estimate - critical * standard_error,
            "critical_value_bonferroni_one_sided": critical,
            "n_evaluation_rows": n,
            "family_size_nonzero_policies": len(names),
            "confidence_level": float(confidence_level),
            "method": "one_sided_student_t_bonferroni",
        }
    return result


def simultaneous_policy_value_bounds_multiplier(
    scores_by_policy: Mapping[str, np.ndarray],
    *,
    confidence_levels=SENSITIVITY_CONFIDENCE_LEVELS,
    n_bootstrap: int = MULTIPLIER_BOOTSTRAP_REPLICATES,
    random_state: int = 20261213,
) -> dict:
    """Gaussian multiplier max-t lower bounds for a fixed finite policy menu.

    One common multiplier is drawn per evaluation unit and reused across all
    policies, preserving their cross-policy dependence. Inference is conditional
    on the fitted policies/nuisances and the evaluation covariates.
    """
    if not scores_by_policy:
        raise ValueError("at least one nonzero policy is required")
    levels = _validate_confidence_levels(confidence_levels)
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, int)
        or n_bootstrap < 1000
    ):
        raise ValueError("n_bootstrap must be an integer of at least 1000")
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
        or random_state < 0
    ):
        raise ValueError("random_state must be a non-negative integer")

    names = tuple(scores_by_policy)
    arrays = {
        name: np.asarray(scores_by_policy[name], dtype=float).reshape(-1)
        for name in names
    }
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise ValueError("policy score arrays must have equal length of at least two")
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("policy score arrays must be finite")

    matrix = np.column_stack([arrays[name] for name in names])
    n = matrix.shape[0]
    estimates = matrix.mean(axis=0)
    standard_deviations = matrix.std(axis=0, ddof=1)
    active = standard_deviations > 0.0
    max_t = np.zeros(n_bootstrap, dtype=float)

    if active.any():
        centered = matrix[:, active] - estimates[active]
        scales = standard_deviations[active]
        rng = np.random.default_rng(random_state)
        batch_size = 256
        for start in range(0, n_bootstrap, batch_size):
            stop = min(start + batch_size, n_bootstrap)
            multipliers = rng.standard_normal((stop - start, n))
            studentized = (
                multipliers @ centered
            ) / (np.sqrt(n) * scales)
            max_t[start:stop] = np.max(studentized, axis=1)

    max_t_sha256 = _sha256_array(max_t)
    bounds_by_confidence = {}
    for level in levels:
        critical_value = float(np.quantile(max_t, level, method="higher"))
        bounds_by_confidence[str(level)] = {
            name: {
                "value_estimate_per_eligible": float(estimates[index]),
                "standard_error": float(standard_deviations[index] / np.sqrt(n)),
                "simultaneous_lcb_per_eligible": float(
                    estimates[index]
                    - critical_value * standard_deviations[index] / np.sqrt(n)
                ),
                "critical_value_multiplier_max_t": critical_value,
                "n_evaluation_rows": int(n),
                "family_size_nonzero_policies": len(names),
                "confidence_level": float(level),
                "method": "gaussian_multiplier_max_t",
                "zero_variance": bool(standard_deviations[index] == 0.0),
            }
            for index, name in enumerate(names)
        }

    return {
        "metadata": {
            "method": "gaussian_multiplier_max_t",
            "multiplier_distribution": "standard_normal",
            "shared_multipliers_across_policies": True,
            "n_bootstrap": int(n_bootstrap),
            "random_state": int(random_state),
            "max_t_sha256": max_t_sha256,
            "quantile_method": "higher",
            "conditional_on_fixed_training_and_evaluation_covariates": True,
        },
        "bounds_by_confidence": bounds_by_confidence,
    }


def conditional_randomization_max_t_test(
    y,
    treatment,
    propensity,
    mu0,
    mu1,
    weights_by_policy: Mapping[str, np.ndarray],
    *,
    treatment_value: float,
    treatment_cost: float,
    n_draws: int = 1999,
    random_state: int = 20261213,
    confidence_level: float = 0.95,
) -> dict:
    """Conditional randomization max-t test for the sharp no-effect null.

    This is a simulator-only falsification diagnostic. It conditions on the
    observed evaluation covariates/outcomes and fixed learned policy weights,
    and redraws treatment from the known assignment probabilities. It is not
    a general confidence procedure for non-null or observational deployment.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    m0 = np.asarray(mu0, dtype=float).reshape(-1)
    m1 = np.asarray(mu1, dtype=float).reshape(-1)
    if not (y.shape == a.shape == e.shape == m0.shape == m1.shape):
        raise ValueError("randomization-test inputs must have identical shapes")
    if y.size < 2 or not all(
        np.isfinite(value).all() for value in (y, a, e, m0, m1)
    ):
        raise ValueError("randomization-test inputs must be finite and contain at least two rows")
    if not np.isin(y, [0.0, 1.0]).all() or not np.isin(a, [0, 1]).all():
        raise ValueError("randomization test requires binary outcomes and treatment")
    if ((e <= 0.0) | (e >= 1.0)).any():
        raise ValueError("known assignment propensities must be strictly inside (0, 1)")
    if not np.allclose(m0, m1, rtol=0.0, atol=1e-12):
        raise ValueError("conditional randomization diagnostic requires the sharp no-effect null")
    if not weights_by_policy:
        raise ValueError("at least one fixed policy weight vector is required")
    if (
        isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 999
        or isinstance(random_state, bool) or not isinstance(random_state, int) or random_state < 0
    ):
        raise ValueError("n_draws must be >=999 and random_state must be non-negative")
    if not 0.5 < float(confidence_level) < 1.0:
        raise ValueError("confidence_level must be between 0.5 and 1")
    if not np.isfinite([treatment_value, treatment_cost]).all():
        raise ValueError("treatment value and cost must be finite")
    if treatment_value < 0.0 or treatment_cost < 0.0:
        raise ValueError("treatment value and cost must be non-negative")

    names = tuple(weights_by_policy)
    weight_matrix = np.column_stack([
        np.asarray(weights_by_policy[name], dtype=float).reshape(-1)
        for name in names
    ])
    if weight_matrix.shape[0] != y.size or not np.isfinite(weight_matrix).all():
        raise ValueError("policy weights must be finite and aligned with evaluation rows")
    if ((weight_matrix < 0.0) | (weight_matrix > 1.0)).any():
        raise ValueError("policy inclusion weights must lie in [0, 1]")

    control_residual = (y - m0) / (1.0 - e)
    treated_residual = (y - m1) / e
    observed_delta_score = (
        (1 - a) * control_residual - a * treated_residual
    )
    observed_utility_score = (
        float(treatment_value) * observed_delta_score - float(treatment_cost)
    )
    observed_estimates = observed_utility_score @ weight_matrix / y.size
    null_means = -float(treatment_cost) * weight_matrix.mean(axis=0)

    rng = np.random.default_rng(random_state)
    draw_estimates = np.empty((n_draws, len(names)), dtype=float)
    batch_size = 128
    for start in range(0, n_draws, batch_size):
        stop = min(start + batch_size, n_draws)
        assignments = rng.binomial(1, e, size=(stop - start, y.size))
        delta_scores = (
            (1 - assignments) * control_residual[None, :]
            - assignments * treated_residual[None, :]
        )
        utility_scores = (
            float(treatment_value) * delta_scores - float(treatment_cost)
        )
        draw_estimates[start:stop] = utility_scores @ weight_matrix / y.size

    # Exact conditional randomization variance given fixed X and observed Y:
    # Var_A[(1-A)(Y-p0)/(1-e) - A(Y-p0)/e | X,Y] = (Y-p0)^2 / [e(1-e)].
    per_unit_randomization_variance = (
        float(treatment_value) ** 2 * np.square(y - m0) / (e * (1.0 - e))
    )
    randomization_sd = np.sqrt(
        np.sum(np.square(weight_matrix) * per_unit_randomization_variance[:, None], axis=0)
        / (y.size ** 2)
    )
    active = (weight_matrix.sum(axis=0) > 0.0) & (randomization_sd > 0.0)
    if not active.any():
        return {
            "method": "conditional_randomization_max_t_sharp_null",
            "null_hypothesis": "sharp_no_effect",
            "confidence_level": float(confidence_level),
            "n_draws": int(n_draws),
            "random_state": int(random_state),
            "variance_source": "exact_conditional_randomization_variance_given_X_and_Y",
            "active_policy_count": 0,
            "observed_max_t": None,
            "critical_value": None,
            "p_value": 1.0,
            "reject_at_confidence": False,
            "max_t_sha256": _sha256_array(np.zeros(n_draws, dtype=float)),
            "per_policy": {},
        }

    observed_t = (observed_estimates[active] - null_means[active]) / randomization_sd[active]
    draw_t = (
        draw_estimates[:, active] - null_means[active][None, :]
    ) / randomization_sd[active][None, :]
    max_t_draws = np.max(draw_t, axis=1)
    observed_max_t = float(np.max(observed_t))
    critical_value = float(
        np.quantile(max_t_draws, confidence_level, method="higher")
    )
    p_value = float(
        (1 + np.count_nonzero(max_t_draws >= observed_max_t)) / (n_draws + 1)
    )
    per_policy = {}
    active_indices = np.flatnonzero(active)
    for local_index, policy_index in enumerate(active_indices):
        name = names[int(policy_index)]
        per_policy[name] = {
            "observed_value_estimate_per_eligible": float(observed_estimates[policy_index]),
            "sharp_null_value_per_eligible": float(null_means[policy_index]),
            "randomization_standard_deviation": float(randomization_sd[policy_index]),
            "observed_studentized_statistic": float(observed_t[local_index]),
        }

    return {
        "method": "conditional_randomization_max_t_sharp_null",
        "null_hypothesis": "sharp_no_effect",
        "confidence_level": float(confidence_level),
        "n_draws": int(n_draws),
        "random_state": int(random_state),
        "variance_source": "exact_conditional_randomization_variance_given_X_and_Y",
        "active_policy_count": int(active.sum()),
        "observed_max_t": observed_max_t,
        "critical_value": critical_value,
        "p_value": p_value,
        "reject_at_confidence": bool(p_value <= 1.0 - float(confidence_level)),
        "max_t_sha256": _sha256_array(max_t_draws),
        "per_policy": per_policy,
    }


def oracle_conditional_policy_standard_error(
    weights, propensity, p0, p1, *, treatment_value: float
) -> float:
    """Exact conditional-on-X standard error under oracle Bernoulli outcomes."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    control = np.asarray(p0, dtype=float).reshape(-1)
    treated = np.asarray(p1, dtype=float).reshape(-1)
    if not (w.shape == e.shape == control.shape == treated.shape):
        raise ValueError("oracle variance inputs must have identical shapes")
    if w.size < 2 or not all(
        np.isfinite(value).all() for value in (w, e, control, treated)
    ):
        raise ValueError("oracle variance inputs must be finite and contain at least two rows")
    if ((w < 0.0) | (w > 1.0)).any() or ((e <= 0.0) | (e >= 1.0)).any():
        raise ValueError("weights must be in [0,1] and propensities strictly inside (0,1)")
    if ((control < 0.0) | (control > 1.0)).any() or ((treated < 0.0) | (treated > 1.0)).any():
        raise ValueError("oracle outcome probabilities must lie in [0,1]")
    if not np.isfinite(treatment_value) or treatment_value < 0.0:
        raise ValueError("treatment_value must be finite and non-negative")
    variance_delta = (
        control * (1.0 - control) / (1.0 - e)
        + treated * (1.0 - treated) / e
    )
    variance_total = float(treatment_value) ** 2 * variance_delta
    return float(np.sqrt(np.sum(np.square(w) * variance_total) / (w.size ** 2)))



def deployed_aipw_conditional_policy_standard_error(
    weights,
    true_propensity,
    estimated_propensity,
    p0,
    p1,
    mu0,
    mu1,
    *,
    treatment_value: float,
    propensity_clip=NUISANCE_PROPENSITY_CLIP,
) -> float:
    """Exact conditional SE of the deployed AIPW score under simulator truth.

    Conditions on X and the fitted nuisance predictions. Treatment is drawn
    with the simulator's true propensity, while the score uses the clipped
    estimated propensity and fitted outcome regressions. This is an
    evaluator-only variance benchmark: oracle inputs must never enter the
    deployed estimator, policy construction, or selection.

    The two residual contributions are mutually exclusive components of the
    same AIPW score. Their covariance is therefore included by computing
    E[R**2 | X] - E[R | X]**2 for their combined residual R. Treatment cost
    is constant in each score and contributes no conditional variance.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    e_true = np.asarray(true_propensity, dtype=float).reshape(-1)
    e_hat_raw = np.asarray(estimated_propensity, dtype=float).reshape(-1)
    control = np.asarray(p0, dtype=float).reshape(-1)
    treated = np.asarray(p1, dtype=float).reshape(-1)
    mu_control = np.asarray(mu0, dtype=float).reshape(-1)
    mu_treated = np.asarray(mu1, dtype=float).reshape(-1)
    arrays = (w, e_true, e_hat_raw, control, treated, mu_control, mu_treated)
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("deployed variance inputs must have identical shapes")
    if w.size < 2 or not all(np.isfinite(value).all() for value in arrays):
        raise ValueError(
            "deployed variance inputs must be finite and contain at least two rows"
        )
    if ((w < 0.0) | (w > 1.0)).any():
        raise ValueError("policy weights must lie in [0,1]")
    if ((e_true <= 0.0) | (e_true >= 1.0)).any():
        raise ValueError("true propensities must lie strictly inside (0,1)")
    if ((e_hat_raw < 0.0) | (e_hat_raw > 1.0)).any():
        raise ValueError("estimated propensities must lie in [0,1] before clipping")
    probabilities = (control, treated, mu_control, mu_treated)
    if any(((value < 0.0) | (value > 1.0)).any() for value in probabilities):
        raise ValueError("outcome probabilities must lie in [0,1]")
    if not np.isfinite(treatment_value) or treatment_value < 0.0:
        raise ValueError("treatment_value must be finite and non-negative")
    lower, upper = map(float, propensity_clip)
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("propensity_clip must satisfy 0 < lower < upper < 1")

    e_hat = np.clip(e_hat_raw, lower, upper)
    q0 = control * np.square(1.0 - mu_control) + (1.0 - control) * np.square(mu_control)
    q1 = treated * np.square(1.0 - mu_treated) + (1.0 - treated) * np.square(mu_treated)
    residual_mean = (
        (1.0 - e_true) * (control - mu_control) / (1.0 - e_hat)
        - e_true * (treated - mu_treated) / e_hat
    )
    residual_second_moment = (
        (1.0 - e_true) * q0 / np.square(1.0 - e_hat)
        + e_true * q1 / np.square(e_hat)
    )
    conditional_variance = residual_second_moment - np.square(residual_mean)
    # Roundoff can produce tiny negative values at degenerate probability limits.
    conditional_variance = np.maximum(conditional_variance, 0.0)
    weighted_variance = np.square(float(treatment_value)) * np.square(w) * conditional_variance
    return float(np.sqrt(weighted_variance.sum() / (w.size ** 2)))


def variance_only_policy_value_bounds(
    scores_by_policy: Mapping[str, np.ndarray],
    weights_by_policy: Mapping[str, np.ndarray],
    true_propensity,
    estimated_propensity,
    p0,
    p1,
    mu0,
    mu1,
    *,
    treatment_value: float,
    confidence_level: float = PRIMARY_CONFIDENCE_LEVEL,
) -> dict:
    """Replace only the SE in existing bounds with the oracle variance benchmark.

    Point estimates, policy weights, policy family, confidence level, and
    Bonferroni critical values are inherited unchanged from
    simultaneous_policy_value_bounds. This function does not select a
    policy or expose oracle inputs to the deployed estimator.
    """
    if not scores_by_policy or set(scores_by_policy) != set(weights_by_policy):
        raise ValueError("score and policy-weight mappings must have identical non-empty keys")
    baseline = simultaneous_policy_value_bounds(
        scores_by_policy, confidence_level=confidence_level
    )
    result = {}
    for name in scores_by_policy:
        score_values = np.asarray(scores_by_policy[name], dtype=float).reshape(-1)
        policy_weights = np.asarray(weights_by_policy[name], dtype=float).reshape(-1)
        if score_values.shape != policy_weights.shape:
            raise ValueError("each policy score vector must align with its policy weights")
        estimate = baseline[name]["value_estimate_per_eligible"]
        critical = baseline[name]["critical_value_bonferroni_one_sided"]
        standard_error = deployed_aipw_conditional_policy_standard_error(
            policy_weights,
            true_propensity,
            estimated_propensity,
            p0,
            p1,
            mu0,
            mu1,
            treatment_value=treatment_value,
        )
        result[name] = {
            **baseline[name],
            "standard_error": standard_error,
            "simultaneous_lcb_per_eligible": estimate - critical * standard_error,
            "method": "variance_only_exact_conditional_deployed_aipw",
        }
    return result

def model_based_conditional_policy_standard_error(
    weights, propensity, mu0, mu1, *, treatment_value: float
) -> float:
    """Plug-in Bernoulli conditional SE using estimated e, mu0, and mu1."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    control = np.asarray(mu0, dtype=float).reshape(-1)
    treated = np.asarray(mu1, dtype=float).reshape(-1)
    if not (w.shape == e.shape == control.shape == treated.shape):
        raise ValueError("model-based variance inputs must have identical shapes")
    if w.size < 2 or not all(
        np.isfinite(value).all() for value in (w, e, control, treated)
    ):
        raise ValueError("model-based variance inputs must be finite and contain at least two rows")
    if ((w < 0.0) | (w > 1.0)).any() or ((e <= 0.0) | (e >= 1.0)).any():
        raise ValueError("weights must be in [0,1] and propensities strictly inside (0,1)")
    if ((control < 0.0) | (control > 1.0)).any() or ((treated < 0.0) | (treated > 1.0)).any():
        raise ValueError("estimated outcome probabilities must lie in [0,1]")
    if not np.isfinite(treatment_value) or treatment_value < 0.0:
        raise ValueError("treatment_value must be finite and non-negative")
    variance_delta = (
        control * (1.0 - control) / (1.0 - e)
        + treated * (1.0 - treated) / e
    )
    variance_total = float(treatment_value) ** 2 * variance_delta
    return float(np.sqrt(np.sum(np.square(w) * variance_total) / (w.size ** 2)))


def residual_ipw_second_moment_policy_standard_error(
    weights, treatment, outcome, propensity, mu0, mu1, *, treatment_value: float
) -> float:
    """IPW residual second-moment scale; conservative when nuisance means are misspecified."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    control = np.asarray(mu0, dtype=float).reshape(-1)
    treated = np.asarray(mu1, dtype=float).reshape(-1)
    if not (w.shape == a.shape == y.shape == e.shape == control.shape == treated.shape):
        raise ValueError("residual variance inputs must have identical shapes")
    if w.size < 2 or not all(
        np.isfinite(value).all() for value in (w, a, y, e, control, treated)
    ):
        raise ValueError("residual variance inputs must be finite and contain at least two rows")
    if not np.isin(a, [0, 1]).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("residual variance estimator requires binary treatment and outcome")
    if ((w < 0.0) | (w > 1.0)).any() or ((e <= 0.0) | (e >= 1.0)).any():
        raise ValueError("weights must be in [0,1] and propensities strictly inside (0,1)")
    if ((control < 0.0) | (control > 1.0)).any() or ((treated < 0.0) | (treated > 1.0)).any():
        raise ValueError("estimated outcome probabilities must lie in [0,1]")
    if not np.isfinite(treatment_value) or treatment_value < 0.0:
        raise ValueError("treatment_value must be finite and non-negative")
    residual_second_moment = (
        (1 - a) * np.square(y - control) / np.square(1.0 - e)
        + a * np.square(y - treated) / np.square(e)
    )
    variance_proxy = float(treatment_value) ** 2 * residual_second_moment
    return float(np.sqrt(np.sum(np.square(w) * variance_proxy) / (w.size ** 2)))


def select_policy_with_abstention(bounds: Mapping[str, Mapping]) -> str:
    """Choose the largest simultaneous LCB, abstaining unless it is positive."""
    if not bounds:
        raise ValueError("at least one nonzero policy bound is required")
    best_kind = max(
        bounds,
        key=lambda kind: float(bounds[kind]["simultaneous_lcb_per_eligible"]),
    )
    return (
        best_kind
        if float(bounds[best_kind]["simultaneous_lcb_per_eligible"]) > 0.0
        else "no_action"
    )


def _fit_policy_nuisance(X, A, Y, *, randomized_rate: Optional[float], seed: int):
    if randomized_rate is None:
        propensity_model = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs")
        propensity_model.fit(X, A)
    else:
        propensity_model = None

    outcome_models = {}
    for arm in (0, 1):
        arm_mask = A == arm
        if int(arm_mask.sum()) < 20:
            raise ValueError(f"insufficient nuisance training rows in arm {arm}")
        model = HistGradientBoostingRegressor(
            **NUISANCE_HGB_PARAMS, random_state=int(seed + arm)
        )
        model.fit(X[arm_mask], Y[arm_mask])
        outcome_models[arm] = model

    def predict(x_eval):
        if randomized_rate is None:
            raw_e = propensity_model.predict_proba(x_eval)[:, 1]
        else:
            raw_e = np.full(len(x_eval), float(randomized_rate), dtype=float)
        mu0 = np.clip(outcome_models[0].predict(x_eval), 0.0, 1.0)
        mu1 = np.clip(outcome_models[1].predict(x_eval), 0.0, 1.0)
        return raw_e, mu0, mu1

    return predict


def _policy_weights(predicted_tau, treatment_value, treatment_cost, capacity):
    score = -np.asarray(predicted_tau, dtype=float).reshape(-1) * treatment_value - treatment_cost
    if not np.isfinite(score).all():
        raise ValueError("learner policy scores must be finite")
    eligible = np.flatnonzero(score > 0.0)
    weights = np.zeros(len(score), dtype=float)
    if len(eligible):
        k = min(int(capacity), len(eligible))
        weights[eligible] = fractional_top_k_weights(score[eligible], k, largest=True)
    return weights


def _summarize_oracle_policy(weights, oracle, config):
    delta = oracle["true_delta_p"].to_numpy(dtype=float)
    net = oracle["true_incremental_net_value"].to_numpy(dtype=float)
    selected = float(weights.sum())
    return {
        "true_expected_incremental_value_total": float(np.dot(weights, net)),
        "true_expected_incremental_value_per_eligible": float(np.dot(weights, net) / len(weights)),
        "selected_fraction": float(selected / len(weights)),
        "harmful_fraction_selected": (
            float(np.dot(weights, (delta < 0.0).astype(float)) / selected)
            if selected > 0.0 else 0.0
        ),
        "negative_net_value_fraction_selected": (
            float(np.dot(weights, (net < 0.0).astype(float)) / selected)
            if selected > 0.0 else 0.0
        ),
        "selected_count": selected,
    }


def run_abstention_policy_pilot(
    covariates: pd.DataFrame,
    *,
    id_column: str,
    selected_config_path: Path | str,
    replicates: int = 5,
    replicate_start: int = 0,
    split_seed: int = 20261215,
    confidence_levels=SENSITIVITY_CONFIDENCE_LEVELS,
    output_path: Optional[Path | str] = None,
) -> dict:
    """Run development-only sample-split policy-value pilot; never requests validation."""
    if not isinstance(covariates, pd.DataFrame) or covariates.empty:
        raise ValueError("covariates must be a non-empty DataFrame")
    if id_column not in covariates:
        raise ValueError(f"missing id column: {id_column}")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 2:
        raise ValueError("replicates must be an integer of at least 2")
    if isinstance(replicate_start, bool) or not isinstance(replicate_start, int) or replicate_start < 0:
        raise ValueError("replicate_start must be a non-negative integer")
    levels = _validate_confidence_levels(confidence_levels)
    if PRIMARY_CONFIDENCE_LEVEL not in levels:
        raise ValueError("the agreed 95% primary confidence level must be included")
    metadata_columns = [c for c in ("E", "T", "Churn", "A", "Y") if c in covariates.columns]
    covariate_frame = covariates.drop(columns=metadata_columns).copy()
    forbidden = {id_column}
    feature_columns = [c for c in covariate_frame.columns if c not in forbidden]
    if not feature_columns:
        raise ValueError("no pre-treatment feature columns remain")
    if any(str(c).startswith(("true_", "oracle_", "synthetic_")) for c in feature_columns):
        raise ValueError("oracle/economic columns are forbidden in covariates")
    values = covariates[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("covariates must be finite numeric features")
    if covariates[id_column].isna().any() or covariates[id_column].astype(str).duplicated().any():
        raise ValueError("customer identifiers must be non-null and unique")

    train_frame, eval_frame = train_test_split(
        covariate_frame.reset_index(drop=True),
        test_size=0.35,
        random_state=int(split_seed),
        shuffle=True,
    )
    train_frame = train_frame.reset_index(drop=True)
    eval_frame = eval_frame.reset_index(drop=True)
    covariates_sha256 = _sha256_frame(covariate_frame)
    train_covariates_sha256 = _sha256_frame(train_frame)
    eval_covariates_sha256 = _sha256_frame(eval_frame)
    train_ids = set(train_frame[id_column].astype(str))
    eval_ids = set(eval_frame[id_column].astype(str))
    if train_ids.intersection(eval_ids):
        raise AssertionError("policy training and evaluation customers must be disjoint")

    frozen = json.loads(Path(selected_config_path).read_text(encoding="utf-8"))
    selected_config_sha256 = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if frozen.get("confirmatory") is not False or frozen.get("decision_grade") is not False:
        raise ValueError("selected learner manifest must remain exploratory")
    configs = frozen.get("learner_configurations", {})
    if set(configs) != set(SUPPORTED_LEARNERS):
        raise ValueError("selected learner manifest must contain S/T/X/R/DR")
    learner_overrides = {}
    for kind, config in configs.items():
        params = {}
        for key, group in (
            ("hist_gradient_boosting", "hist_gradient_boosting"),
            ("propensity_logistic", "propensity_logistic"),
            ("propensity_clip", "propensity_clip"),
        ):
            if config.get(key) is not None:
                params[group] = config[key]
        if params:
            learner_overrides[kind] = params

    scenario_specs = get_scenarios("development")
    with threadpool_limits(limits=1):
        active_threadpools = threadpool_info()
    runtime_versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": {
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu_feature_controls": {
            name: os.environ.get(name)
            for name in (
                "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES",
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED",
            )
        },
        "threadpools": active_threadpools,
    }
    rows = []
    for scenario_index, spec in enumerate(scenario_specs):
        for replicate in range(replicate_start, replicate_start + replicates):
            train_seed = _derive_seed(split_seed, scenario_index, replicate, 0)
            eval_seed = _derive_seed(split_seed, scenario_index, replicate, 1)
            calibration_seed = _derive_seed(split_seed, scenario_index, replicate, 2)
            nuisance_seed = _derive_seed(split_seed, scenario_index, replicate, 3)
            bootstrap_seed = _derive_seed(split_seed, scenario_index, replicate, 200)
            randomization_seed = _derive_seed(split_seed, scenario_index, replicate, 201)
            train_config = make_config(spec, seed=train_seed)
            eval_config = make_config(spec, seed=eval_seed)
            calibration_config = make_config(spec, seed=calibration_seed)
            train_config_sha256 = hashlib.sha256(
                json.dumps(vars(train_config), sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            eval_config_sha256 = hashlib.sha256(
                json.dumps(vars(eval_config), sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            calibration_config_sha256 = hashlib.sha256(
                json.dumps(vars(calibration_config), sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            with threadpool_limits(limits=1):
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

            learner_models = {}
            learner_random_states = {
                kind: _derive_seed(
                    split_seed, scenario_index, replicate, 100 + learner_index
                )
                for learner_index, kind in enumerate(SUPPORTED_LEARNERS)
            }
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
            with threadpool_limits(limits=1):
                nuisance_predict = _fit_policy_nuisance(
                    X_train, A_train, Y_train,
                    randomized_rate=randomized_rate,
                    seed=nuisance_seed,
                )

            with threadpool_limits(limits=1):
                eval_generated = generate_causal_dataset(
                    eval_frame, eval_config, id_column=id_column, calibration=calibration
                )
            eval_factual = eval_generated["factual"]
            X_eval = eval_factual.loc[:, feature_columns].to_numpy(dtype=float)

            # Construct every policy and its held-out predictions before oracle access.
            with threadpool_limits(limits=1):
                policy_score_predictions = {
                    kind: np.asarray(model.effect(X_eval), dtype=float)
                    for kind, model in learner_models.items()
                }
                e_hat, mu0, mu1 = nuisance_predict(X_eval)
            policy_prediction_hashes_by_learner = {
                kind: _sha256_array(policy_score_predictions[kind])
                for kind in SUPPORTED_LEARNERS
            }
            policy_predictions_sha256 = _sha256_array(
                np.column_stack([policy_score_predictions[kind] for kind in SUPPORTED_LEARNERS])
            )
            policy_weights = {
                kind: _policy_weights(
                    policy_score_predictions[kind],
                    eval_config.treatment_value,
                    eval_config.treatment_cost,
                    max(1, int(np.floor(len(X_eval) * PRIMARY_CAPACITY_FRACTION))),
                )
                for kind in SUPPORTED_LEARNERS
            }
            dr_scores = dr_incremental_utility_scores(
                eval_factual["Y"].to_numpy(dtype=int),
                eval_factual["A"].to_numpy(dtype=int),
                e_hat, mu0, mu1,
                treatment_value=eval_config.treatment_value,
                treatment_cost=eval_config.treatment_cost,
            )
            weighted_scores = {
                kind: weights * dr_scores
                for kind, weights in policy_weights.items()
            }
            dr_scores_sha256 = _sha256_array(dr_scores)
            nuisance_prediction_hashes_by_component = {
                "propensity": _sha256_array(e_hat),
                "mu0": _sha256_array(mu0),
                "mu1": _sha256_array(mu1),
            }
            nuisance_predictions_sha256 = _sha256_array(
                np.column_stack([e_hat, mu0, mu1])
            )
            calibration_feature_mean_sha256 = _sha256_array(calibration.feature_mean)
            calibration_feature_scale_sha256 = _sha256_array(calibration.feature_scale)
            assignment_intercept_value = (
                None if calibration.assignment_intercept is None
                else float(calibration.assignment_intercept)
            )
            assignment_intercept_sha256 = _sha256_array([
                -999.0 if assignment_intercept_value is None else assignment_intercept_value
            ])
            calibration_parameters_sha256 = _sha256_array(np.concatenate([
                np.asarray(calibration.feature_mean, dtype=float).reshape(-1),
                np.asarray(calibration.feature_scale, dtype=float).reshape(-1),
                np.asarray([
                    -999.0 if assignment_intercept_value is None else assignment_intercept_value
                ]),
            ]))
            policy_weights_sha256 = _sha256_array(
                np.column_stack([policy_weights[kind] for kind in SUPPORTED_LEARNERS])
            )
            bounds_by_level = {
                str(level): simultaneous_policy_value_bounds(
                    weighted_scores, confidence_level=level
                )
                for level in levels
            }
            multiplier_inference = simultaneous_policy_value_bounds_multiplier(
                weighted_scores,
                confidence_levels=levels,
                n_bootstrap=MULTIPLIER_BOOTSTRAP_REPLICATES,
                random_state=bootstrap_seed,
            )
            multiplier_bounds_by_level = multiplier_inference["bounds_by_confidence"]

            seed_manifest = {
                "root_seed": int(split_seed),
                "scenario_index": int(scenario_index),
                "replicate": int(replicate),
                "training_data_seed": int(train_seed),
                "evaluation_data_seed": int(eval_seed),
                "calibration_seed": int(calibration_seed),
                "nuisance_model_seed": int(nuisance_seed),
                "learner_random_states": {
                    kind: int(value) for kind, value in learner_random_states.items()
                },
                "multiplier_bootstrap_seed": int(bootstrap_seed),
                "conditional_randomization_seed": int(randomization_seed),
                "simulator_internal_streams": ["hidden_u", "assignment", "outcome"],
            }
            seed_manifest_sha256 = hashlib.sha256(
                json.dumps(
                    seed_manifest, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()

            # No-action is a known policy with exact incremental value and LCB zero.
            selected_by_level = {
                str(level): select_policy_with_abstention(bounds_by_level[str(level)])
                for level in levels
            }
            multiplier_selected_by_level = {
                str(level): select_policy_with_abstention(multiplier_bounds_by_level[str(level)])
                for level in levels
            }

            # Evaluator-only oracle is first accessed after policy scores, bounds,
            # and selected policies have been fully determined.
            oracle = eval_generated["oracle"]
            oracle_numeric_sha256 = _sha256_array(np.column_stack([
                oracle[column].to_numpy(dtype=float)
                for column in ("true_propensity", "true_p0", "true_p1", "true_delta_p", "hidden_u")
            ]))
            true_null = bool(np.all(oracle["true_delta_p"].to_numpy(dtype=float) == 0.0))
            oracle_policy_metrics = {
                kind: _summarize_oracle_policy(weights, oracle, eval_config)
                for kind, weights in policy_weights.items()
            }

            # Evaluator-only decomposition: compare estimated-nuisance DR scores
            # with post-selection scores using the simulator's known propensity,
            # then with all oracle nuisances. These diagnostics never alter policy
            # weights, bounds used for selection, or the selected policy.
            true_e = oracle["true_propensity"].to_numpy(dtype=float)
            true_p0 = oracle["true_p0"].to_numpy(dtype=float)
            true_p1 = oracle["true_p1"].to_numpy(dtype=float)
            eval_y = eval_factual["Y"].to_numpy(dtype=int)
            eval_a = eval_factual["A"].to_numpy(dtype=int)
            conditional_randomization_test = (
                conditional_randomization_max_t_test(
                    eval_y,
                    eval_a,
                    true_e,
                    true_p0,
                    true_p1,
                    policy_weights,
                    treatment_value=eval_config.treatment_value,
                    treatment_cost=eval_config.treatment_cost,
                    n_draws=CONDITIONAL_RANDOMIZATION_REPLICATES,
                    random_state=randomization_seed,
                    confidence_level=PRIMARY_CONFIDENCE_LEVEL,
                )
                if true_null else None
            )
            known_e_scores = dr_incremental_utility_scores(
                eval_y, eval_a, true_e, mu0, mu1,
                treatment_value=eval_config.treatment_value,
                treatment_cost=eval_config.treatment_cost,
            )
            oracle_nuisance_scores = dr_incremental_utility_scores(
                eval_y, eval_a, true_e, true_p0, true_p1,
                treatment_value=eval_config.treatment_value,
                treatment_cost=eval_config.treatment_cost,
            )
            known_e_bounds = {
                str(level): simultaneous_policy_value_bounds(
                    {kind: weights * known_e_scores for kind, weights in policy_weights.items()},
                    confidence_level=level,
                )
                for level in levels
            }
            oracle_nuisance_bounds = {
                str(level): simultaneous_policy_value_bounds(
                    {kind: weights * oracle_nuisance_scores for kind, weights in policy_weights.items()},
                    confidence_level=level,
                )
                for level in levels
            }
            oracle_conditional_variance_diagnostics = {}
            for kind, weights in policy_weights.items():
                conditional_se = oracle_conditional_policy_standard_error(
                    weights,
                    true_e,
                    true_p0,
                    true_p1,
                    treatment_value=eval_config.treatment_value,
                )
                sample_se = oracle_nuisance_bounds[str(PRIMARY_CONFIDENCE_LEVEL)][kind][
                    "standard_error"
                ]
                weight_sum = float(np.sum(weights))
                squared_weight_sum = float(np.square(weights).sum())
                oracle_conditional_variance_diagnostics[kind] = {
                    "oracle_conditional_standard_error": conditional_se,
                    "sample_standard_error_with_oracle_nuisances": float(sample_se),
                    "sample_to_oracle_conditional_se_ratio": (
                        float(sample_se / conditional_se) if conditional_se > 0.0 else None
                    ),
                    "effective_selected_sample_size": (
                        float(weight_sum ** 2 / squared_weight_sum)
                        if squared_weight_sum > 0.0 else 0.0
                    ),
                    "selected_weight_sum": weight_sum,
                }
            nuisance_diagnostics = {
                "estimated_propensity_mae_vs_oracle": float(np.mean(np.abs(e_hat - true_e))),
                "estimated_propensity_rmse_vs_oracle": float(np.sqrt(np.mean((e_hat - true_e) ** 2))),
                "estimated_propensity_min": float(np.min(e_hat)),
                "estimated_propensity_max": float(np.max(e_hat)),
                "oracle_propensity_min": float(np.min(true_e)),
                "oracle_propensity_max": float(np.max(true_e)),
                "outcome_mu0_mae_vs_oracle": float(np.mean(np.abs(mu0 - true_p0))),
                "outcome_mu1_mae_vs_oracle": float(np.mean(np.abs(mu1 - true_p1))),
                "known_propensity_policy_bounds": known_e_bounds,
                "oracle_nuisance_policy_bounds": oracle_nuisance_bounds,
                "oracle_conditional_variance_diagnostics": oracle_conditional_variance_diagnostics,
                "oracle_diagnostic_only": True,
                "used_for_policy_selection": False,
            }
            conditional_variance_method_names = (
                "model_based_plugin",
                "residual_ipw_second_moment",
                "oracle_conditional_benchmark",
            )
            conditional_se_by_method = {
                "model_based_plugin": {},
                "residual_ipw_second_moment": {},
                "oracle_conditional_benchmark": {},
            }
            for kind, weights in policy_weights.items():
                conditional_se_by_method["model_based_plugin"][kind] = (
                    model_based_conditional_policy_standard_error(
                        weights,
                        e_hat,
                        mu0,
                        mu1,
                        treatment_value=eval_config.treatment_value,
                    )
                )
                conditional_se_by_method["residual_ipw_second_moment"][kind] = (
                    residual_ipw_second_moment_policy_standard_error(
                        weights,
                        eval_a,
                        eval_y,
                        e_hat,
                        mu0,
                        mu1,
                        treatment_value=eval_config.treatment_value,
                    )
                )
                conditional_se_by_method["oracle_conditional_benchmark"][kind] = (
                    oracle_conditional_variance_diagnostics[kind][
                        "oracle_conditional_standard_error"
                    ]
                )

            conditional_variance_bounds_by_level = {}
            for level in levels:
                level_key = str(level)
                method_bounds = {}
                for method_name in conditional_variance_method_names:
                    policy_bounds = {}
                    for kind in SUPPORTED_LEARNERS:
                        base = (
                            oracle_nuisance_bounds[level_key][kind]
                            if method_name == "oracle_conditional_benchmark"
                            else bounds_by_level[level_key][kind]
                        )
                        estimate = float(base["value_estimate_per_eligible"])
                        critical_value = float(
                            base["critical_value_bonferroni_one_sided"]
                        )
                        standard_error = float(
                            conditional_se_by_method[method_name][kind]
                        )
                        lower_bound = estimate - critical_value * standard_error
                        true_value = float(
                            oracle_policy_metrics[kind][
                                "true_expected_incremental_value_per_eligible"
                            ]
                        )
                        policy_bounds[kind] = {
                            "method": method_name,
                            "confidence_level": float(level),
                            "value_estimate_per_eligible": estimate,
                            "standard_error": standard_error,
                            "critical_value_bonferroni_one_sided": critical_value,
                            "simultaneous_lcb_per_eligible": float(lower_bound),
                            "true_value_per_eligible": true_value,
                            "covers_true_value": bool(lower_bound <= true_value),
                            "positive_lcb": bool(lower_bound > 0.0),
                        }
                    method_bounds[method_name] = policy_bounds
                conditional_variance_bounds_by_level[level_key] = method_bounds

            nuisance_calibration_diagnostics = {
                "propensity": _binary_probability_diagnostics(
                    e_hat, eval_a, true_e
                ),
                "outcome_control": _binary_probability_diagnostics(
                    mu0[eval_a == 0], eval_y[eval_a == 0], true_p0[eval_a == 0]
                ),
                "outcome_treated": _binary_probability_diagnostics(
                    mu1[eval_a == 1], eval_y[eval_a == 1], true_p1[eval_a == 1]
                ),
                "outcome_oracle_reliability": {
                    "control": _reliability_bins(mu0, true_p0),
                    "treated": _reliability_bins(mu1, true_p1),
                },
            }
            policy_score_diagnostics = {
                kind: _policy_score_distribution_diagnostics(
                    weighted_scores[kind],
                    policy_weights[kind],
                    true_value=oracle_policy_metrics[kind][
                        "true_expected_incremental_value_per_eligible"
                    ],
                    plugin_se=conditional_se_by_method["model_based_plugin"][kind],
                    residual_second_moment_se=conditional_se_by_method[
                        "residual_ipw_second_moment"
                    ][kind],
                    oracle_conditional_se=conditional_se_by_method[
                        "oracle_conditional_benchmark"
                    ][kind],
                )
                for kind in SUPPORTED_LEARNERS
            }

            conditional_variance_standard_errors_sha256 = _sha256_array(
                np.asarray([
                    conditional_se_by_method[method_name][kind]
                    for method_name in conditional_variance_method_names
                    for kind in SUPPORTED_LEARNERS
                ], dtype=float)
            )

            for level, selected_kind in selected_by_level.items():
                selected_weights = (
                    np.zeros(len(X_eval), dtype=float)
                    if selected_kind == "no_action" else policy_weights[selected_kind]
                )
                selected_metrics = _summarize_oracle_policy(
                    selected_weights, oracle, eval_config
                )
                multiplier_selected_kind = multiplier_selected_by_level[level]
                multiplier_selected_weights = (
                    np.zeros(len(X_eval), dtype=float)
                    if multiplier_selected_kind == "no_action"
                    else policy_weights[multiplier_selected_kind]
                )
                multiplier_selected_metrics = _summarize_oracle_policy(
                    multiplier_selected_weights, oracle, eval_config
                )
                rows.append({
                    "scenario_id": spec.scenario_id,
                    "partition": spec.partition,
                    "replicate": replicate,
                    "data_seed": int(train_seed),
                    "evaluation_seed": int(eval_seed),
                    "seed_manifest": seed_manifest,
                    "confidence_level": float(level),
                    "primary_confidence_level": PRIMARY_CONFIDENCE_LEVEL,
                    "selected_policy": selected_kind,
                    "selected_policy_lcb": (
                        0.0 if selected_kind == "no_action"
                        else bounds_by_level[level][selected_kind]["simultaneous_lcb_per_eligible"]
                    ),
                    "exact_null": true_null,
                    "selected_nonzero_policy": selected_kind != "no_action",
                    "selected_policy_oracle": selected_metrics,
                    "candidate_policy_oracle": oracle_policy_metrics,
                    "candidate_policy_bounds": bounds_by_level[level],
                    "selected_policy_multiplier": multiplier_selected_kind,
                    "selected_policy_multiplier_lcb": (
                        0.0
                        if multiplier_selected_kind == "no_action"
                        else multiplier_bounds_by_level[level][multiplier_selected_kind][
                            "simultaneous_lcb_per_eligible"
                        ]
                    ),
                    "selected_nonzero_policy_multiplier": (
                        multiplier_selected_kind != "no_action"
                    ),
                    "selected_policy_multiplier_oracle": multiplier_selected_metrics,
                    "candidate_policy_bounds_multiplier": (
                        multiplier_bounds_by_level[level]
                    ),
                    "multiplier_bootstrap_metadata": multiplier_inference["metadata"],
                    "nuisance_diagnostics": nuisance_diagnostics,
                    "nuisance_calibration_diagnostics": nuisance_calibration_diagnostics,
                    "policy_score_diagnostics": policy_score_diagnostics,
                    "conditional_randomization_test": conditional_randomization_test,
                    "candidate_policy_bounds_conditional_variance": (
                        conditional_variance_bounds_by_level[str(level)]
                    ),
                    "reproducibility_hashes": {
                        "covariates_sha256": covariates_sha256,
                        "train_covariates_sha256": train_covariates_sha256,
                        "eval_covariates_sha256": eval_covariates_sha256,
                        "calibration_source_feature_sha256": calibration.source_feature_sha256,
                        "calibration_parameters_sha256": calibration_parameters_sha256,
                        "calibration_feature_mean_sha256": calibration_feature_mean_sha256,
                        "calibration_feature_scale_sha256": calibration_feature_scale_sha256,
                        "assignment_intercept_sha256": assignment_intercept_sha256,
                        "eval_oracle_numeric_sha256": oracle_numeric_sha256,
                        "train_config_sha256": train_config_sha256,
                        "eval_config_sha256": eval_config_sha256,
                        "calibration_config_sha256": calibration_config_sha256,
                        "seed_manifest_sha256": seed_manifest_sha256,
                        "selected_config_sha256": selected_config_sha256,
                        "train_matrix_sha256": _sha256_array(X_train),
                        "train_treatment_sha256": _sha256_array(A_train),
                        "train_outcome_sha256": _sha256_array(Y_train),
                        "eval_matrix_sha256": _sha256_array(X_eval),
                        "learner_random_states_sha256": hashlib.sha256(
                            json.dumps(learner_random_states, sort_keys=True).encode("utf-8")
                        ).hexdigest(),
                        "train_factual_sha256": train_generated["manifest"]["factual_sha256"],
                        "eval_factual_sha256": eval_generated["manifest"]["factual_sha256"],
                        "eval_oracle_sha256": eval_generated["manifest"]["oracle_sha256"],
                        "policy_predictions_sha256": policy_predictions_sha256,
                        "policy_prediction_hashes_by_learner": policy_prediction_hashes_by_learner,
                        "policy_weights_sha256": policy_weights_sha256,
                        "dr_scores_sha256": dr_scores_sha256,
                        "nuisance_predictions_sha256": nuisance_predictions_sha256,
                        "nuisance_prediction_hashes_by_component": nuisance_prediction_hashes_by_component,
                        "multiplier_max_t_sha256": multiplier_inference["metadata"]["max_t_sha256"],
                        "conditional_variance_standard_errors_sha256": (
                            conditional_variance_standard_errors_sha256
                        ),
                        **({
                            "conditional_randomization_max_t_sha256": conditional_randomization_test["max_t_sha256"]
                        } if conditional_randomization_test is not None else {}),
                    },
                    "n_train": int(len(X_train)),
                    "n_evaluation": int(len(X_eval)),
                    "training_evaluation_ids_disjoint": True,
                    "locked_test_generated": False,
                    "validation_generated": False,
                    "oracle_training_leakage": False,
                })
            del train_generated, eval_generated, learner_models

    null_rows = [
        row for row in rows
        if row["confidence_level"] == PRIMARY_CONFIDENCE_LEVEL and row["exact_null"]
    ]
    selected_rows = [
        row for row in rows if row["confidence_level"] == PRIMARY_CONFIDENCE_LEVEL
    ]
    multiplier_null_rows = [
        row for row in rows
        if row["confidence_level"] == PRIMARY_CONFIDENCE_LEVEL and row["exact_null"]
    ]
    multiplier_selected_rows = [
        row for row in rows if row["confidence_level"] == PRIMARY_CONFIDENCE_LEVEL
    ]
    development_scenario_ids = [spec.scenario_id for spec in scenario_specs]
    conditional_variance_method_names = [
        "model_based_plugin",
        "residual_ipw_second_moment",
        "oracle_conditional_benchmark",
    ]
    conditional_variance_method_summary = {}
    for method_name in conditional_variance_method_names:
        conditional_variance_method_summary[method_name] = {}
        for level in levels:
            level_key = str(level)
            conditional_variance_method_summary[method_name][level_key] = {}
            for scenario_id in development_scenario_ids:
                group = [
                    row for row in rows
                    if row["scenario_id"] == scenario_id
                    and row["confidence_level"] == level
                ]
                joint_covered = [
                    all(
                        row["candidate_policy_bounds_conditional_variance"][method_name][kind][
                            "covers_true_value"
                        ]
                        for kind in SUPPORTED_LEARNERS
                    )
                    for row in group
                ]
                exact_null_group = [row for row in group if row["exact_null"]]
                false_actions = [
                    any(
                        row["candidate_policy_bounds_conditional_variance"][method_name][kind][
                            "positive_lcb"
                        ]
                        for kind in SUPPORTED_LEARNERS
                    )
                    for row in exact_null_group
                ]
                conditional_variance_method_summary[method_name][level_key][scenario_id] = {
                    "joint_coverage_rate": (
                        float(np.mean(joint_covered)) if joint_covered else None
                    ),
                    "joint_coverage_count": int(sum(joint_covered)),
                    "replicates": len(group),
                    "exact_null_false_actions": int(sum(false_actions)),
                    "exact_null_replicates": len(exact_null_group),
                }
    report = {
        "protocol_version": "1.9.1",
        "runtime_versions": runtime_versions,
        "seed_design": {
            "root_seed": int(split_seed),
            "covariate_split_seed": int(split_seed),
            "replicate_index_start": int(replicate_start),
            "replicate_index_stop_exclusive": int(replicate_start + replicates),
            "parameter_axis": "fixed_by_scenario_registry",
            "training_data_seed": "SeedSequence([root_seed, scenario_index, replicate, 0])",
            "evaluation_data_seed": "SeedSequence([root_seed, scenario_index, replicate, 1])",
            "calibration_seed": "SeedSequence([root_seed, scenario_index, replicate, 2])",
            "nuisance_model_seed": "SeedSequence([root_seed, scenario_index, replicate, 3])",
            "learner_model_seeds": "SeedSequence([root_seed, scenario_index, replicate, 100 + learner_index])",
            "multiplier_bootstrap_seed": "SeedSequence([root_seed, scenario_index, replicate, 200])",
            "conditional_randomization_seed": "SeedSequence([root_seed, scenario_index, replicate, 201])",
            "simulator_internal_streams": ["hidden_u", "assignment", "outcome"],
            "parameter_uncertainty_assessed": False,
            "inference_scope": "conditional on fixed Phase 1 covariates and train/evaluation split",
        },
        "status": "development_only_abstention_policy_pilot",
        "decision_grade": False,
        "confirmatory": False,
        "primary_confidence_level": PRIMARY_CONFIDENCE_LEVEL,
        "sensitivity_confidence_levels": list(levels),
        "simultaneous_bound_method": "one_sided_student_t_bonferroni",
        "multiplier_bootstrap_settings": {
            "method": "gaussian_multiplier_max_t",
            "multiplier_distribution": "standard_normal",
            "n_bootstrap": MULTIPLIER_BOOTSTRAP_REPLICATES,
            "shared_multipliers_across_policies": True,
            "quantile_method": "higher",
            "conditional_scope": "fixed training split, fitted policies/nuisances, and evaluation covariates",
        },
        "conditional_variance_method_names": conditional_variance_method_names,
        "conditional_variance_method_settings": {
            "model_based_plugin": {
                "formula": "V^2/n^2 * sum_i w_i^2 * [mu0_hat_i*(1-mu0_hat_i)/(1-e_hat_i) + mu1_hat_i*(1-mu1_hat_i)/e_hat_i]",
                "interpretation": "Bernoulli model-based conditional variance; relies on nuisance probability calibration",
                "used_for_policy_selection": False,
            },
            "residual_ipw_second_moment": {
                "formula": "V^2/n^2 * sum_i w_i^2 * [(1-A_i)*(Y_i-mu0_hat_i)^2/(1-e_hat_i)^2 + A_i*(Y_i-mu1_hat_i)^2/e_hat_i^2]",
                "interpretation": "IPW residual second-moment scale; does not subtract the squared conditional residual mean and may be conservative",
                "used_for_policy_selection": False,
            },
            "oracle_conditional_benchmark": {
                "formula": "V^2/n^2 * sum_i w_i^2 * [p0_i*(1-p0_i)/(1-e_i) + p1_i*(1-p1_i)/e_i]",
                "interpretation": "Simulator-truth benchmark only; not available in deployment",
                "used_for_policy_selection": False,
            },
        },
        "conditional_variance_method_summary_by_confidence_and_scenario": (
            conditional_variance_method_summary
        ),
        "conditional_randomization_settings": {
            "method": "conditional_randomization_max_t_sharp_null",
            "null_hypothesis": "sharp_no_effect",
            "n_draws_per_exact_null_replicate": CONDITIONAL_RANDOMIZATION_REPLICATES,
            "confidence_level": PRIMARY_CONFIDENCE_LEVEL,
            "scope": "simulator-only exact-null falsification; fixed evaluation outcomes, known propensity, and fixed learned policies",
        },
        "family_size_nonzero_policies": len(SUPPORTED_LEARNERS),
        "policy_menu": ["no_action", *SUPPORTED_LEARNERS],
        "capacity_fraction": PRIMARY_CAPACITY_FRACTION,
        "replicates_per_development_mechanism": replicates,
        "replicate_index_start": int(replicate_start),
        "replicate_index_stop_exclusive": int(replicate_start + replicates),
        "development_scenario_ids": [spec.scenario_id for spec in scenario_specs],
        "validation_generated": False,
        "locked_test_generated": False,
        "oracle_training_leakage": False,
        "training_evaluation_customers_disjoint": True,
        "primary_null_false_action_rate": (
            float(np.mean([row["selected_nonzero_policy"] for row in null_rows]))
            if null_rows else None
        ),
        "primary_null_replicates": len(null_rows),
        "exact_null_conditional_randomization": {
            "method": "conditional_randomization_max_t_sharp_null",
            "null_hypothesis": "sharp_no_effect",
            "n_draws_per_replicate": CONDITIONAL_RANDOMIZATION_REPLICATES,
            "replicates": len(null_rows),
            "rejections_at_primary_confidence": sum(
                bool(row["conditional_randomization_test"]["reject_at_confidence"])
                for row in null_rows
            ),
            "rejection_rate": (
                float(np.mean([
                    row["conditional_randomization_test"]["reject_at_confidence"]
                    for row in null_rows
                ])) if null_rows else None
            ),
        },
        "primary_null_no_action_rate": (
            float(np.mean([not row["selected_nonzero_policy"] for row in null_rows]))
            if null_rows else None
        ),
        "primary_selected_nonzero_rate": (
            float(np.mean([row["selected_nonzero_policy"] for row in selected_rows]))
            if selected_rows else None
        ),
        "multiplier_primary_null_false_action_rate": (
            float(np.mean([row["selected_nonzero_policy_multiplier"] for row in multiplier_null_rows]))
            if multiplier_null_rows else None
        ),
        "multiplier_primary_null_replicates": len(multiplier_null_rows),
        "multiplier_primary_null_no_action_rate": (
            float(np.mean([not row["selected_nonzero_policy_multiplier"] for row in multiplier_null_rows]))
            if multiplier_null_rows else None
        ),
        "multiplier_primary_selected_nonzero_rate": (
            float(np.mean([row["selected_nonzero_policy_multiplier"] for row in multiplier_selected_rows]))
            if multiplier_selected_rows else None
        ),
        "replicate_results": rows,
        "lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    kind: {
                        "coverage_rate": float(np.mean([
                            row["candidate_policy_bounds"][kind]["simultaneous_lcb_per_eligible"]
                            <= row["candidate_policy_oracle"][kind]["true_expected_incremental_value_per_eligible"]
                            for row in rows
                            if row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                        ])),
                        "replicates": sum(
                            row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                            for row in rows
                        ),
                    }
                    for kind in SUPPORTED_LEARNERS
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "multiplier_lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    kind: {
                        "coverage_rate": float(np.mean([
                            row["candidate_policy_bounds_multiplier"][kind]["simultaneous_lcb_per_eligible"]
                            <= row["candidate_policy_oracle"][kind]["true_expected_incremental_value_per_eligible"]
                            for row in rows
                            if row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                        ])),
                        "replicates": sum(
                            row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                            for row in rows
                        ),
                    }
                    for kind in SUPPORTED_LEARNERS
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "joint_lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    "coverage_rate": float(np.mean([
                        all(
                            row["candidate_policy_bounds"][kind][
                                "simultaneous_lcb_per_eligible"
                            ]
                            <= row["candidate_policy_oracle"][kind][
                                "true_expected_incremental_value_per_eligible"
                            ]
                            for kind in SUPPORTED_LEARNERS
                        )
                        for row in rows
                        if row["confidence_level"] == level
                        and row["scenario_id"] == spec.scenario_id
                    ])),
                    "replicates": sum(
                        row["confidence_level"] == level
                        and row["scenario_id"] == spec.scenario_id
                        for row in rows
                    ),
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "multiplier_joint_lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    "coverage_rate": float(np.mean([
                        all(
                            row["candidate_policy_bounds_multiplier"][kind][
                                "simultaneous_lcb_per_eligible"
                            ]
                            <= row["candidate_policy_oracle"][kind][
                                "true_expected_incremental_value_per_eligible"
                            ]
                            for kind in SUPPORTED_LEARNERS
                        )
                        for row in rows
                        if row["confidence_level"] == level
                        and row["scenario_id"] == spec.scenario_id
                    ])),
                    "replicates": sum(
                        row["confidence_level"] == level
                        and row["scenario_id"] == spec.scenario_id
                        for row in rows
                    ),
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "known_propensity_lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    kind: {
                        "coverage_rate": float(np.mean([
                            row["nuisance_diagnostics"]["known_propensity_policy_bounds"][str(level)][kind]["simultaneous_lcb_per_eligible"]
                            <= row["candidate_policy_oracle"][kind]["true_expected_incremental_value_per_eligible"]
                            for row in rows
                            if row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                        ])),
                        "replicates": sum(
                            row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                            for row in rows
                        ),
                    }
                    for kind in SUPPORTED_LEARNERS
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "oracle_nuisance_lower_bound_coverage_by_confidence_and_scenario": {
            str(level): {
                spec.scenario_id: {
                    kind: {
                        "coverage_rate": float(np.mean([
                            row["nuisance_diagnostics"]["oracle_nuisance_policy_bounds"][str(level)][kind]["simultaneous_lcb_per_eligible"]
                            <= row["candidate_policy_oracle"][kind]["true_expected_incremental_value_per_eligible"]
                            for row in rows
                            if row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                        ])),
                        "replicates": sum(
                            row["confidence_level"] == level and row["scenario_id"] == spec.scenario_id
                            for row in rows
                        ),
                    }
                    for kind in SUPPORTED_LEARNERS
                }
                for spec in scenario_specs
            }
            for level in levels
        },
        "nuisance_diagnostic_summary_by_scenario": {
            spec.scenario_id: {
                metric: float(np.mean([
                    row["nuisance_diagnostics"][metric]
                    for row in rows
                    if row["confidence_level"] == PRIMARY_CONFIDENCE_LEVEL
                    and row["scenario_id"] == spec.scenario_id
                ]))
                for metric in (
                    "estimated_propensity_mae_vs_oracle",
                    "estimated_propensity_rmse_vs_oracle",
                    "outcome_mu0_mae_vs_oracle",
                    "outcome_mu1_mae_vs_oracle",
                )
            }
            for spec in scenario_specs
        },
        "limitations": [
            "Exploratory development-only pilot; not a confirmatory or decision-grade risk guarantee.",
            "The 95% family-wise confidence level is the user-approved primary setting; 90% and 99% are sensitivity checks.",
            "The Gaussian multiplier max-t comparator uses common customer-level multipliers across the five fixed policies and is conditional on the fitted training-split models and evaluation covariates.",
            "The multiplier bootstrap is exploratory; its empirical coverage must be assessed across independent development replicates before any confirmatory or decision-grade claim.",
            "BLAS/OpenMP thread pools are limited to one thread during calibration, simulation, model fitting, and prediction; runtime versions, configuration hashes, calibration components, input matrices, nuisance predictions, per-learner predictions, policy weights, and DR scores are retained for reproducibility audits.",
            "The simultaneous family comprises five nonzero learner policies; the known no-action policy has exact incremental value and lower bound zero.",
            "Lower-bound coverage summaries are exploratory with only five replicates per mechanism and must not be interpreted as a validated 95% guarantee.",
            "Joint family-wise coverage is reported separately as the fraction of mechanism/replicate rows where all five nonzero policy bounds cover their oracle values.",
            "Bonferroni bounds are based on a Student-t approximation to held-out DR score means; coverage must be assessed across many independent replicates.",
            "Nuisance models are trained on a disjoint sample; this is honest sample splitting, not K-fold cross-fitting.",
            "Randomized scenarios use their known design propensity; observed-confounding scenarios estimate propensity with logistic regression.",
            "Evaluation inference is conditional on the fixed Phase 1 covariate split; no independent covariate-population axis is introduced.",
            "The development registry contains no hidden-confounding or structural-nonoverlap scenarios; these remain important stress tests.",
            "Oracle truth is evaluator-only and is accessed only after policy selection; post-selection oracle-nuisance diagnostics do not alter selected policies.",
            "Known-propensity and oracle-nuisance policy bounds are simulator diagnostics only, not deployable estimates.",
            "The Bernoulli model-based conditional SE assumes calibrated nuisance probability predictions and does not account for nuisance-estimation uncertainty.",
            "The residual IPW second-moment scale does not subtract the squared conditional residual mean; it is a potentially conservative diagnostic scale, not claimed to be an exact variance estimator.",
            "The oracle conditional-SE benchmark uses simulator truth and is evaluator-only; none of the v1.8 variance comparisons alter policy selection.",
            "Any observed gap between estimated-nuisance and oracle-nuisance bounds signals nuisance-estimation bias or finite-sample instability; the simple Student-t bound is not assumed valid until coverage is supported by many replicates.",
            "Doubly robust estimation does not solve unmeasured confounding or positivity violations.",
            "Synthetic treatment value and cost are assumptions, not observed commercial economics.",
        ],
    }
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report
