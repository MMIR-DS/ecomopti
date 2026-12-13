"""Development-only randomized hyperparameter search for Phase 3 meta-learners.

Uses leave-one-development-mechanism-out evaluation. Validation and locked-test
mechanisms are never generated. Every fit receives factual X/A/Y only; oracle
truth is accessed only after the held-out predictions have been frozen.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .cross_family_benchmark_v1 import (
    _effect_metrics,
    _policy_metrics,
    _prepare_covariates,
    _validate_capacity_fractions,
)
from .estimators import (
    DEFAULT_N_SPLITS,
    MetaLearner,
    SUPPORTED_LEARNERS,
    learner_configuration_manifest,
)
from .scenario_registry_v1 import get_scenarios, make_config
from .simulator_v1 import fit_simulator_calibration, generate_causal_dataset


DEFAULT_DATA_SEEDS = (101, 211, 307)
DEFAULT_CANDIDATE_BUDGET = 5
DEFAULT_SEARCH_SEED = 20261213
CLIPPING_CANDIDATES = (
    (0.01, 0.99),
    (0.025, 0.975),
    (0.05, 0.95),
    (0.10, 0.90),
)


def _draw_candidate(rng: np.random.Generator, learner: str) -> dict:
    """Draw one bounded candidate from the versioned v1 search space."""
    hgb = {
        "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.20)))),
        "max_iter": int(rng.choice((50, 100, 200, 400))),
        "max_leaf_nodes": int(rng.choice((3, 7, 15, 31))),
        "min_samples_leaf": int(rng.choice((10, 20, 40, 80))),
        "l2_regularization": float(np.exp(rng.uniform(np.log(0.001), np.log(10.0)))),
        "early_stopping": False,
    }
    result = {"hist_gradient_boosting": hgb}
    if learner in {"x", "r", "dr"}:
        result["propensity_logistic"] = {
            "C": float(np.exp(rng.uniform(np.log(0.001), np.log(1000.0)))),
            "max_iter": 3000,
            "solver": "lbfgs",
        }
        result["propensity_clip"] = list(CLIPPING_CANDIDATES[int(rng.integers(0, len(CLIPPING_CANDIDATES)))])
    return result


def _candidate_set(learner: str, budget: int, seed: int) -> list[dict]:
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError("candidate_budget must be an integer of at least 2 (baseline plus search)")
    candidates = [{}]
    rng = np.random.default_rng(seed)
    seen = {json.dumps(candidates[0], sort_keys=True)}
    while len(candidates) < budget:
        candidate = _draw_candidate(rng, learner)
        key = json.dumps(candidate, sort_keys=True)
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)
    return candidates


def _validate_inputs(
    development_features,
    *,
    id_column: str,
    data_seeds: Sequence[int],
    learner_kinds: Sequence[str],
    candidate_budget: int,
    n_splits: int,
):
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")
    seeds = tuple(data_seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds
    ):
        raise ValueError("data_seeds must be non-empty, unique, non-negative integers")
    learners = tuple(learner_kinds)
    if not learners or len(set(learners)) != len(learners):
        raise ValueError("learner_kinds must be non-empty and unique")
    unknown = set(learners) - set(SUPPORTED_LEARNERS)
    if unknown:
        raise ValueError(f"unsupported learners: {sorted(unknown)}")
    if isinstance(candidate_budget, bool) or not isinstance(candidate_budget, int) or candidate_budget < 2:
        raise ValueError("candidate_budget must be at least 2")
    frame, ids = _prepare_covariates(development_features, id_column, "development")
    return frame, ids, seeds, learners


def run_development_hyperparameter_search(
    development_features,
    *,
    id_column: str,
    capacity_fractions: Sequence[float] = (0.10,),
    data_seeds: Sequence[int] = DEFAULT_DATA_SEEDS,
    learner_kinds: Sequence[str] = SUPPORTED_LEARNERS,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    search_seed: int = DEFAULT_SEARCH_SEED,
    n_splits: int = DEFAULT_N_SPLITS,
    output_path: Optional[Path | str] = None,
) -> dict:
    """Tune each learner on development mechanisms only; never touch validation/test."""
    frame, ids, seeds, learners = _validate_inputs(
        development_features,
        id_column=id_column,
        data_seeds=data_seeds,
        learner_kinds=learner_kinds,
        candidate_budget=candidate_budget,
        n_splits=n_splits,
    )
    capacities = _validate_capacity_fractions(capacity_fractions)
    if isinstance(search_seed, bool) or not isinstance(search_seed, int) or search_seed < 0:
        raise ValueError("search_seed must be a non-negative integer")

    development_specs = get_scenarios("development")
    if len(development_specs) < 2:
        raise ValueError("at least two registered development mechanisms are required")

    feature_names = tuple(frame.columns)
    # Generate each development mechanism once per data seed. Candidate models
    # reuse these exact factual/oracle draws (common random numbers).
    generated_by_seed = {}
    manifests_by_seed = {}
    for data_seed in seeds:
        generated_by_scenario = {}
        manifests = []
        for index, spec in enumerate(development_specs):
            scenario_seed = int(data_seed) + 1009 * index
            config = make_config(spec, seed=scenario_seed)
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
            oracle = generated["oracle"]
            generated_by_scenario[spec.scenario_id] = {
                "factual": factual,
                "oracle": oracle,
                "config": config,
            }
            manifests.append({
                "scenario_id": spec.scenario_id,
                "n": int(len(factual)),
                "scenario_seed": int(scenario_seed),
                "simulator_manifest": generated["manifest"],
            })
        generated_by_seed[int(data_seed)] = generated_by_scenario
        manifests_by_seed[str(data_seed)] = manifests

    trials = []
    selected_configurations = {}
    for learner_index, learner_name in enumerate(learners):
        candidates = _candidate_set(
            learner_name, candidate_budget, search_seed + learner_index * 1009
        )
        learner_trial_summaries = []
        for candidate_index, candidate_params in enumerate(candidates):
            fold_rows = []
            started = time.perf_counter()
            failure = None
            try:
                for data_seed in seeds:
                    scenarios = generated_by_seed[int(data_seed)]
                    for heldout_spec in development_specs:
                        heldout_id = heldout_spec.scenario_id
                        train_x_parts, train_a_parts, train_y_parts = [], [], []
                        for train_spec in development_specs:
                            if train_spec.scenario_id == heldout_id:
                                continue
                            factual_train = scenarios[train_spec.scenario_id]["factual"]
                            train_x_parts.append(
                                factual_train.loc[:, list(feature_names)].to_numpy(dtype=float)
                            )
                            train_a_parts.append(factual_train["A"].to_numpy(dtype=int))
                            train_y_parts.append(factual_train["Y"].to_numpy(dtype=int))
                        train_x = np.concatenate(train_x_parts, axis=0)
                        train_a = np.concatenate(train_a_parts)
                        train_y = np.concatenate(train_y_parts)
                        if set(np.unique(train_a)) != {0, 1}:
                            raise ValueError("pooled inner-training data must contain both treatment arms")

                        model_seed = int(search_seed + 1_000_003 * learner_index + int(data_seed))
                        learner = MetaLearner(
                            learner_name,
                            random_state=model_seed,
                            n_splits=n_splits,
                            learner_params=candidate_params,
                        )
                        learner.fit(train_x, train_a, train_y)

                        heldout = scenarios[heldout_id]
                        factual_val = heldout["factual"]
                        x_val = factual_val.loc[:, list(feature_names)].to_numpy(dtype=float)
                        # Freeze predictions before reading oracle truth.
                        predicted_tau = learner.effect(x_val)
                        oracle = heldout["oracle"]
                        true_tau = oracle["true_effect_y1_minus_y0"].to_numpy(dtype=float)
                        true_delta = oracle["true_delta_p"].to_numpy(dtype=float)
                        true_net = oracle["true_incremental_net_value"].to_numpy(dtype=float)
                        effect_metrics = _effect_metrics(predicted_tau, true_tau, true_delta)
                        predicted_net = (
                            (-np.asarray(predicted_tau, dtype=float)) * float(heldout["config"].treatment_value)
                            - float(heldout["config"].treatment_cost)
                        )
                        policy_metrics = {}
                        for fraction in capacities:
                            capacity = max(1, int(np.floor(len(factual_val) * fraction)))
                            policy_result = _policy_metrics(
                                true_net, true_delta, predicted_net, capacity
                            )
                            if np.all(np.abs(true_delta) <= 1e-12):
                                policy_result["exact_null_false_action_fraction"] = float(
                                    policy_result["predicted_policy"]["selected_fraction"]
                                )
                            policy_metrics[str(fraction)] = policy_result
                        fold_rows.append({
                            "data_seed": int(data_seed),
                            "heldout_development_scenario": heldout_id,
                            "n_train": int(len(train_x)),
                            "n_evaluation": int(len(factual_val)),
                            "effect_metrics": effect_metrics,
                            "policy_metrics": policy_metrics,
                            "learner_diagnostics": dict(learner.diagnostics_),
                        })
            except Exception as exc:  # retain failed trials instead of silently dropping them
                failure = f"{type(exc).__name__}: {exc}"

            elapsed = float(time.perf_counter() - started)
            valid_rows = fold_rows if failure is None else []
            if valid_rows:
                pehe = float(np.mean([row["effect_metrics"]["cate_rmse_pehe"] for row in valid_rows]))
                mae = float(np.mean([row["effect_metrics"]["cate_mae"] for row in valid_rows]))
                bias = float(np.mean([row["effect_metrics"]["cate_bias"] for row in valid_rows]))
                rank_values = [
                    row["effect_metrics"]["spearman_true_vs_predicted_effect"]
                    for row in valid_rows
                    if row["effect_metrics"]["spearman_true_vs_predicted_effect"] is not None
                ]
                mean_rank = float(np.mean(rank_values)) if rank_values else None
                mean_policy_value = {
                    capacity: float(np.mean([
                        row["policy_metrics"][capacity]["predicted_policy"]["true_incremental_net_value_total"]
                        for row in valid_rows
                    ]))
                    for capacity in (str(value) for value in capacities)
                }
                mean_harmful_fraction = {
                    capacity: float(np.mean([
                        row["policy_metrics"][capacity]["predicted_policy"]["harmful_treatment_fraction_selected"]
                        for row in valid_rows
                    ]))
                    for capacity in (str(value) for value in capacities)
                }
                mean_regret = {
                    capacity: float(np.mean([
                        row["policy_metrics"][capacity]["regret_vs_oracle_total"]
                        for row in valid_rows
                    ]))
                    for capacity in (str(value) for value in capacities)
                }
                null_rows = [
                    row for row in valid_rows
                    if "exact_null_false_action_fraction" in row["policy_metrics"][str(capacities[0])]
                ]
                mean_null_false_action = {
                    capacity: float(np.mean([
                        row["policy_metrics"][capacity]["exact_null_false_action_fraction"]
                        for row in valid_rows
                        if "exact_null_false_action_fraction" in row["policy_metrics"][capacity]
                    ]))
                    for capacity in (str(value) for value in capacities)
                    if any("exact_null_false_action_fraction" in row["policy_metrics"][capacity] for row in valid_rows)
                }
                primary_score = pehe
            else:
                pehe = mae = bias = mean_rank = None
                mean_policy_value = {}
                mean_harmful_fraction = {}
                mean_regret = {}
                mean_null_false_action = {}
                primary_score = None

            trial = {
                "learner": learner_name,
                "candidate_index": int(candidate_index),
                "candidate_role": "fixed_baseline" if candidate_index == 0 else "random_search_candidate",
                "learner_params": candidate_params,
                "primary_objective": "mean_leave_one_development_mechanism_out_cate_rmse_pehe",
                "primary_score": primary_score,
                "mean_cate_mae": mae,
                "mean_cate_bias": bias,
                "mean_effect_rank_correlation": mean_rank,
                "mean_policy_net_value_by_capacity": mean_policy_value,
                "mean_harmful_treatment_fraction_by_capacity": mean_harmful_fraction,
                "mean_regret_vs_oracle_by_capacity": mean_regret,
                "mean_exact_null_false_action_fraction_by_capacity": mean_null_false_action,
                "successful_fold_count": len(valid_rows),
                "expected_fold_count": len(seeds) * len(development_specs),
                "runtime_seconds": elapsed,
                "failure": failure,
                "fold_results": fold_rows,
            }
            trials.append(trial)
            learner_trial_summaries.append(trial)

        baseline = learner_trial_summaries[0]
        for trial in learner_trial_summaries:
            if trial["primary_score"] is not None and baseline["primary_score"] is not None:
                trial["primary_score_difference_vs_baseline"] = float(
                    trial["primary_score"] - baseline["primary_score"]
                )
                baseline_folds = {
                    (row["data_seed"], row["heldout_development_scenario"]):
                    row["effect_metrics"]["cate_rmse_pehe"]
                    for row in baseline["fold_results"]
                }
                trial["paired_fold_pehe_differences_vs_baseline"] = [
                    {
                        "data_seed": row["data_seed"],
                        "heldout_development_scenario": row["heldout_development_scenario"],
                        "candidate_minus_baseline_pehe": float(
                            row["effect_metrics"]["cate_rmse_pehe"]
                            - baseline_folds[(row["data_seed"], row["heldout_development_scenario"])]
                        ),
                    }
                    for row in trial["fold_results"]
                ]
            else:
                trial["primary_score_difference_vs_baseline"] = None
                trial["paired_fold_pehe_differences_vs_baseline"] = []

        successful = [trial for trial in learner_trial_summaries if trial["primary_score"] is not None]
        selected = min(successful, key=lambda trial: trial["primary_score"]) if successful else None
        selected_configurations[learner_name] = (
            selected["learner_params"] if selected is not None else None
        )

    report = {
        "protocol_version": "1.0.0",
        "status": "development_only_tuning_search",
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": True,
        "validation_generated": False,
        "validation_evaluated": False,
        "locked_test_generated": False,
        "locked_test_evaluated": False,
        "oracle_training_leakage": False,
        "prediction_frozen_before_oracle_read": True,
        "development_scenario_ids": [spec.scenario_id for spec in development_specs],
        "learner_kinds": list(learners),
        "candidate_budget_per_learner": int(candidate_budget),
        "search_seed": int(search_seed),
        "data_seeds": list(seeds),
        "n_splits": int(n_splits),
        "capacity_fractions": list(capacities),
        "feature_names": list(feature_names),
        "development_covariate_hash": __import__("hashlib").sha256(
            frame.reset_index(drop=True).to_csv(index=False, lineterminator="\\n").encode("utf-8")
        ).hexdigest(),
        "scenario_manifests_by_data_seed": manifests_by_seed,
        "selected_configurations_by_primary_pehe": selected_configurations,
        "selection_rule": "minimum mean held-out development PEHE; secondary policy metrics remain separate and may reveal trade-offs",
        "trials": trials,
        "limitations": [
            "Selection is internal to the registered development mechanism family and does not establish external mechanism validity.",
            "The candidate search budget is intentionally bounded and is not evidence of a global optimum.",
            "All estimates and economics are synthetic; no real-customer causal effect or campaign ROI is established.",
            "Validation and locked-test mechanisms are not generated or evaluated by this runner.",
            "A lower PEHE does not guarantee safer or more valuable intervention policies; policy diagnostics must be reviewed separately.",
        ],
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return report
