"""Monte Carlo precision pilot for the fixed Phase 3 learner configuration.

This estimates conditional Monte Carlo variability over simulator data seeds
and learner random seeds on fixed covariate frames. It is not population
uncertainty, a parameter-uncertainty analysis, or a confirmatory benchmark.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import t

from .cross_family_benchmark_v1 import run_registry_validation_benchmark


DEFAULT_DATA_SEEDS = (101, 211, 307, 401, 503, 607, 709, 809, 907, 1009, 1103, 1201)
DEFAULT_MODEL_SEEDS = (41, 73)
PLANNING_RELATIVE_HALF_WIDTHS = (0.25, 0.20, 0.10)


def _required_replicates_for_relative_half_width(
    relative_half_width: float, *, confidence: float = 0.95, max_replicates: int = 100_000
) -> Optional[int]:
    """Find n where a two-sided t interval half-width is <= ratio * sample SD."""
    if not 0.0 < relative_half_width < 1.0:
        raise ValueError("relative_half_width must be in (0, 1)")
    alpha = 1.0 - confidence
    for n in range(3, max_replicates + 1):
        ratio = float(t.ppf(1.0 - alpha / 2.0, df=n - 1) / np.sqrt(n))
        if ratio <= relative_half_width:
            return n
    return None


def _summarize(values: Sequence[float], *, confidence: float = 0.95) -> dict:
    array = np.asarray([float(value) for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        return {
            "n": int(len(array)),
            "mean": float(array.mean()) if len(array) else None,
            "sample_sd": None,
            "standard_error": None,
            "ci_lower": None,
            "ci_upper": None,
            "ci_half_width": None,
            "ci_half_width_over_sd": None,
            "planning_replicates_for_relative_half_width": {},
        }
    n = len(array)
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    standard_error = sd / np.sqrt(n)
    critical = float(t.ppf(0.5 + confidence / 2.0, df=n - 1))
    half_width = critical * standard_error
    ratio = half_width / sd if sd > 0.0 else 0.0
    projections = {
        str(target): _required_replicates_for_relative_half_width(target, confidence=confidence)
        for target in PLANNING_RELATIVE_HALF_WIDTHS
    }
    return {
        "n": int(n),
        "mean": mean,
        "sample_sd": sd,
        "standard_error": float(standard_error),
        "ci_lower": float(mean - half_width),
        "ci_upper": float(mean + half_width),
        "ci_half_width": float(half_width),
        "ci_half_width_over_sd": float(ratio),
        "planning_replicates_for_relative_half_width": projections,
    }


def _feature_hash(frame: pd.DataFrame) -> str:
    payload = frame.reset_index(drop=True).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_monte_carlo_precision_pilot(
    development_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    *,
    id_column: str,
    capacity_fractions: Sequence[float],
    data_seeds: Sequence[int] = DEFAULT_DATA_SEEDS,
    model_seeds: Sequence[int] = DEFAULT_MODEL_SEEDS,
    n_splits: int = 5,
    config_overrides: Optional[Mapping[str, float]] = None,
    output_path: Optional[Path | str] = None,
) -> dict:
    """Run a paired data-seed × model-seed pilot and estimate MC precision.

    Each data seed deterministically spawns independent hidden-U, assignment,
    and outcome random streams inside the simulator. Model seeds are varied
    separately. DGP parameter values are fixed; there is no parameter-seed axis.
    """
    data_values = tuple(int(value) for value in data_seeds)
    model_values = tuple(int(value) for value in model_seeds)
    if (
        not data_values
        or len(set(data_values)) != len(data_values)
        or any(value < 0 for value in data_values)
    ):
        raise ValueError("data_seeds must be non-empty, unique, non-negative integers")
    if (
        not model_values
        or len(set(model_values)) != len(model_values)
        or any(value < 0 for value in model_values)
    ):
        raise ValueError("model_seeds must be non-empty, unique, non-negative integers")
    if len(data_values) * len(model_values) < 2:
        raise ValueError("at least two data/model seed combinations are required")

    metric_values: dict = {}
    replicate_rows = []
    learner_configurations = None
    learner_random_states_by_model_seed = {}
    development_scenario_ids = None
    validation_scenario_ids = None
    training_rows = None

    for data_seed in data_values:
        for model_seed in model_values:
            run = run_registry_validation_benchmark(
                development_features,
                validation_features,
                id_column=id_column,
                capacity_fractions=capacity_fractions,
                data_seed=data_seed,
                model_seed=model_seed,
                n_splits=n_splits,
                config_overrides=config_overrides,
            )
            current_configurations = run["learner_configurations"]
            current_template = {
                name: {**config, "random_state": None}
                for name, config in current_configurations.items()
            }
            if learner_configurations is None:
                learner_configurations = current_template
                development_scenario_ids = run["development_scenario_ids"]
                validation_scenario_ids = run["validation_scenario_ids"]
                training_rows = run["training"]["n_rows"]
            elif learner_configurations != current_template:
                raise RuntimeError("learner hyperparameters changed between Monte Carlo replicates")
            learner_random_states_by_model_seed[str(model_seed)] = {
                name: config["random_state"]
                for name, config in current_configurations.items()
            }

            replicate_rows.append({
                "data_seed": data_seed,
                "model_seed": model_seed,
                "training_rows": run["training"]["n_rows"],
            })
            for scenario_id, learner_results in run["validation"]["scenario_results"].items():
                for learner_name, result in learner_results.items():
                    prefix = (scenario_id, learner_name)
                    effect_values = result["effect_metrics"]
                    for metric_name in (
                        "cate_rmse_pehe",
                        "cate_mae",
                        "cate_bias",
                        "spearman_true_vs_predicted_effect",
                    ):
                        value = effect_values.get(metric_name)
                        if value is not None:
                            metric_values.setdefault(prefix + ("effect." + metric_name,), []).append(value)

                    for capacity, policy in result["policy_metrics"].items():
                        predicted = policy["predicted_policy"]
                        for metric_name in (
                            "true_incremental_net_value_total",
                            "true_incremental_net_value_per_eligible",
                            "selected_fraction",
                            "harmful_treatment_fraction_selected",
                        ):
                            metric_values.setdefault(
                                prefix + (f"policy[{capacity}].{metric_name}",), []
                            ).append(predicted[metric_name])
                        metric_values.setdefault(
                            prefix + (f"policy[{capacity}].regret_vs_oracle_total",), []
                        ).append(policy["regret_vs_oracle_total"])

    summaries = {}
    for key, values in metric_values.items():
        scenario_id, learner_name, metric_name = key
        summaries.setdefault(scenario_id, {}).setdefault(learner_name, {})[metric_name] = _summarize(values)

    report = {
        "study_version": "1.0.0",
        "status": "exploratory_monte_carlo_precision_pilot",
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "locked_test_generated": False,
        "locked_test_evaluated": False,
        "parameter_seed_axis": "not_included_fixed_dgp_parameters",
        "data_seed_design": {
            "data_seeds": list(data_values),
            "interpretation": (
                "Each parent data seed spawns independent hidden-U, assignment, and outcome "
                "random streams within each simulator call; assignment and outcome seed axes "
                "are not independently crossed in this pilot."
            ),
        },
        "model_seed_design": {"model_seeds": list(model_values)},
        "replicate_count": len(replicate_rows),
        "capacity_fractions": [float(value) for value in capacity_fractions],
        "n_splits": int(n_splits),
        "config_overrides": dict(config_overrides or {}),
        "fixed_simulator_defaults": {
            "assignment_rate": 0.35,
            "confounding_strength": 1.0,
            "overlap_strength": 4.0,
            "effect_amplitude": 0.04,
            "treatment_value": 100.0,
            "treatment_cost": 2.0,
        },
        "learner_configurations": learner_configurations,
        "learner_random_states_by_model_seed": learner_random_states_by_model_seed,
        "development_scenario_ids": development_scenario_ids,
        "validation_scenario_ids": validation_scenario_ids,
        "training_rows_per_replicate": training_rows,
        "covariate_frame_hashes": {
            "development": _feature_hash(development_features),
            "validation": _feature_hash(validation_features),
        },
        "replicates": replicate_rows,
        "confidence_level": 0.95,
        "planning_relative_ci_half_width_targets": list(PLANNING_RELATIVE_HALF_WIDTHS),
        "summary": summaries,
        "limitations": [
            "Monte Carlo intervals describe variation across the specified simulator and learner seeds, conditional on fixed covariate rows.",
            "They are not customer-population confidence intervals or evidence of external generalization.",
            "DGP parameter uncertainty is not sampled; the parameter-seed axis is intentionally absent.",
            "The assignment and outcome child streams are statistically separate but not independently crossed as top-level seed axes.",
            "The required-replicate projections are planning diagnostics based on observed replicate SD, not acceptance thresholds.",
            "The five learner configurations are fixed and not hyperparameter-tuned.",
            "No locked-test scenarios are generated or evaluated.",
            "Synthetic effects and economic values do not establish real campaign impact or ROI.",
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
