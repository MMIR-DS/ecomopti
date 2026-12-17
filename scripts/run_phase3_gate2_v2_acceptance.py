"""Run the frozen Gate 2 v2 Candidate B acceptance study.

This runner uses only the reserved acceptance replicates 1850-3149. Candidate B
conditional second moments is the sole frozen inference method; no method selection
or wild bootstrap is performed in the acceptance study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import beta, binom
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info, threadpool_limits

from ecomopti.phase3.research.abstention_policy_v1 import (
    PRIMARY_CAPACITY_FRACTION,
    _derive_seed,
    _fit_policy_nuisance,
    _policy_weights,
    _sha256_frame,
    _summarize_oracle_policy,
    dr_incremental_utility_scores,
    simultaneous_policy_value_bounds,
)
from ecomopti.phase3.research.gate2_v2_variance import (
    evaluate_conditional_variance_candidates,
    fit_oof_residual_moment_models,
)
from ecomopti.phase3.research.nested_training_eval_gate2_v2_benchmark import (
    ROOT_SEED,
    SPLIT_SEED,
    _load_learner_overrides,
    _validate_covariates,
    derive_nested_seed,
)
from ecomopti.phase3.research.estimators import MetaLearner, SUPPORTED_LEARNERS
from ecomopti.phase3.research.scenario_registry_v1 import get_scenarios, make_config
from ecomopti.phase3.research.simulator_v1 import (
    fit_simulator_calibration,
    generate_causal_dataset,
)

TRAINING_REPLICATE_START = 1850
TRAINING_REPLICATE_STOP = 3150
N_REPLICATES = TRAINING_REPLICATE_STOP - TRAINING_REPLICATE_START
BOOTSTRAP_DRAWS = 0
EVALUATION_STREAM_ID = 2
BOOTSTRAP_STREAM_ID = 400
CONFIDENCE_LEVEL = 0.95
COVERAGE_FLOOR = 0.90
COVERAGE_SUCCESS_MIN = 1189
FALSE_ACTION_RATE_MAX = 0.05
FALSE_ACTION_COUNT_MAX = 51
CANDIDATES = ("candidate_b_conditional_moments",)


def _cp_coverage_lower(successes: int, n: int) -> float:
    if successes <= 0:
        return 0.0
    return float(beta.ppf(0.05, successes, n - successes + 1))


def _cp_false_action_upper(false_actions: int, n: int) -> float:
    if false_actions >= n:
        return 1.0
    return float(beta.ppf(0.95, false_actions + 1, n - false_actions))


def _candidate_row(method_bounds: dict, selected_policy: str, oracle_metrics: dict,
                   exact_null: bool) -> dict:
    policies = {}
    for name in SUPPORTED_LEARNERS:
        bound = method_bounds[name]
        truth = float(
            oracle_metrics[name]["true_expected_incremental_value_per_eligible"]
        )
        policies[name] = {
            "estimate": float(bound["value_estimate_per_eligible"]),
            "standard_error": float(bound["standard_error"]),
            "lower_bound": float(bound["simultaneous_lcb_per_eligible"]),
            "true_value": truth,
            "covered": bool(bound["simultaneous_lcb_per_eligible"] <= truth),
        }
        if "critical_value_wild_studentized" in bound:
            policies[name]["wild_studentized_critical_value"] = float(
                bound["critical_value_wild_studentized"]
            )
        else:
            policies[name]["bonferroni_student_t_critical_value"] = float(
                bound["critical_value_bonferroni_one_sided"]
            )
    return {
        "joint_covered": bool(all(policies[name]["covered"] for name in SUPPORTED_LEARNERS)),
        "selected_policy": selected_policy,
        "false_action": bool(exact_null and selected_policy != "no_action"),
        "policies": policies,
    }


def _summarize_mechanism(rows: list[dict], scenario_id: str, exact_null: bool) -> dict:
    n = len(rows)
    result = {"replicates": n, "exact_null": bool(exact_null), "candidates": {}}
    for candidate in CANDIDATES:
        candidate_rows = [row["candidates"][candidate] for row in rows]
        coverage_count = sum(int(row["joint_covered"]) for row in candidate_rows)
        coverage_lower = _cp_coverage_lower(coverage_count, n)
        false_count = (
            sum(int(row["false_action"]) for row in candidate_rows)
            if exact_null else None
        )
        false_upper = (
            _cp_false_action_upper(false_count, n) if exact_null else None
        )
        coverage_pass = coverage_lower >= COVERAGE_FLOOR
        false_action_pass = (
            false_count <= FALSE_ACTION_COUNT_MAX if exact_null else None
        )
        policy_summary = {}
        for policy in SUPPORTED_LEARNERS:
            values = [row["policies"][policy] for row in candidate_rows]
            policy_summary[policy] = {
                "marginal_coverage_rate": float(np.mean([v["covered"] for v in values])),
                "mean_standard_error": float(np.mean([v["standard_error"] for v in values])),
                "mean_interval_width": float(np.mean([
                    v["estimate"] - v["lower_bound"] for v in values
                ])),
            }
        result["candidates"][candidate] = {
            "joint_coverage_count": int(coverage_count),
            "joint_coverage_rate": float(coverage_count / n),
            "joint_coverage_cp_lower_95": coverage_lower,
            "joint_coverage_pass": bool(coverage_pass),
            "exact_null_false_action_count": false_count,
            "exact_null_false_action_rate": (
                float(false_count / n) if exact_null else None
            ),
            "exact_null_false_action_cp_upper_95": false_upper,
            "exact_null_false_action_pass": false_action_pass,
            "candidate_eligible_in_mechanism": bool(
                coverage_pass and (false_action_pass is not False)
            ),
            "policy_summaries": policy_summary,
        }
    return result


def run_acceptance_study(
    covariates: pd.DataFrame,
    *,
    selected_config_path: Path | str,
    output_path: Path | str,
    replicate_start: int = TRAINING_REPLICATE_START,
    replicate_stop: int = TRAINING_REPLICATE_STOP,
    scenario_ids: tuple[str, ...] | None = None,
) -> dict:
    """Run a contiguous slice of the frozen acceptance partition only."""
    if not (TRAINING_REPLICATE_START <= replicate_start < replicate_stop <= TRAINING_REPLICATE_STOP):
        raise ValueError("replicate slice must be within the frozen 1850-3149 acceptance partition")
    replicate_count = replicate_stop - replicate_start
    if scenario_ids is not None and not scenario_ids:
        raise ValueError("scenario_ids must be non-empty when supplied")
    covariate_frame, feature_columns = _validate_covariates(
        covariates, "customerID"
    )
    train_frame, eval_frame = train_test_split(
        covariate_frame.reset_index(drop=True),
        test_size=0.35,
        random_state=SPLIT_SEED,
        shuffle=True,
    )
    train_frame = train_frame.reset_index(drop=True)
    eval_frame = eval_frame.reset_index(drop=True)
    train_ids = set(train_frame["customerID"].astype(str))
    eval_ids = set(eval_frame["customerID"].astype(str))
    if train_ids.intersection(eval_ids):
        raise AssertionError("training and evaluation customer IDs must be disjoint")

    learner_overrides, selected_config_sha256 = _load_learner_overrides(
        selected_config_path
    )
    scenarios = get_scenarios("development")
    scenario_results = {}
    all_rows = []
    used_evaluation_seeds = set()
    with threadpool_limits(limits=1):
        active_threadpools = threadpool_info()
        X_eval = eval_frame.loc[:, feature_columns].to_numpy(dtype=float)

    requested_scenarios = set(scenario_ids) if scenario_ids is not None else None
    unknown_scenarios = requested_scenarios - {spec.scenario_id for spec in scenarios} if requested_scenarios else set()
    if unknown_scenarios:
        raise ValueError(f"unknown development scenarios: {sorted(unknown_scenarios)}")

    for scenario_index, spec in enumerate(scenarios):
        if requested_scenarios is not None and spec.scenario_id not in requested_scenarios:
            continue
        scenario_rows = []
        exact_null = spec.effect_regime == "exact_null"
        eval_config_for_weights = make_config(spec, seed=0)
        capacity = max(
            1, int(np.floor(len(X_eval) * PRIMARY_CAPACITY_FRACTION))
        )

        for replicate in range(replicate_start, replicate_stop):
            train_seed = _derive_seed(ROOT_SEED, scenario_index, replicate, 0)
            calibration_seed = _derive_seed(ROOT_SEED, scenario_index, replicate, 2)
            nuisance_seed = _derive_seed(ROOT_SEED, scenario_index, replicate, 3)
            moment_seed = _derive_seed(ROOT_SEED, scenario_index, replicate, 300)
            bootstrap_seed = None
            learner_random_states = {
                kind: _derive_seed(
                    ROOT_SEED, scenario_index, replicate, 100 + learner_index
                )
                for learner_index, kind in enumerate(SUPPORTED_LEARNERS)
            }

            train_config = make_config(spec, seed=train_seed)
            calibration_config = make_config(spec, seed=calibration_seed)
            calibration = fit_simulator_calibration(
                train_frame, calibration_config, id_column="customerID"
            )
            train_generated = generate_causal_dataset(
                train_frame, train_config,
                id_column="customerID", calibration=calibration,
            )
            train_factual = train_generated["factual"]
            X_train = train_factual.loc[:, feature_columns].to_numpy(dtype=float)
            A_train = train_factual["A"].to_numpy(dtype=int)
            Y_train = train_factual["Y"].to_numpy(dtype=int)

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
            moment_models = fit_oof_residual_moment_models(
                X_train, A_train, Y_train,
                randomized_rate=randomized_rate,
                seed=moment_seed,
                n_splits=5,
            )
            with threadpool_limits(limits=1):
                policy_predictions = {
                    kind: np.asarray(model.effect(X_eval), dtype=float)
                    for kind, model in learner_models.items()
                }
                e_hat, mu0, mu1 = nuisance_predict(X_eval)

            policy_weights = {
                kind: _policy_weights(
                    policy_predictions[kind],
                    eval_config_for_weights.treatment_value,
                    eval_config_for_weights.treatment_cost,
                    capacity,
                )
                for kind in SUPPORTED_LEARNERS
            }

            evaluation_seed = derive_nested_seed(
                ROOT_SEED, scenario_index, replicate, 0, EVALUATION_STREAM_ID
            )
            if evaluation_seed in used_evaluation_seeds:
                raise AssertionError("evaluation seed collision in selection partition")
            used_evaluation_seeds.add(evaluation_seed)
            eval_config = make_config(spec, seed=evaluation_seed)
            eval_generated = generate_causal_dataset(
                eval_frame, eval_config,
                id_column="customerID", calibration=calibration,
            )
            eval_factual = eval_generated["factual"]
            scores = dr_incremental_utility_scores(
                eval_factual["Y"].to_numpy(dtype=int),
                eval_factual["A"].to_numpy(dtype=int),
                e_hat, mu0, mu1,
                treatment_value=eval_config.treatment_value,
                treatment_cost=eval_config.treatment_cost,
            )
            weighted_scores = {
                kind: policy_weights[kind] * scores for kind in SUPPORTED_LEARNERS
            }
            baseline_bounds = simultaneous_policy_value_bounds(
                weighted_scores, confidence_level=CONFIDENCE_LEVEL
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
                confidence_level=CONFIDENCE_LEVEL,
                n_bootstrap=BOOTSTRAP_DRAWS,
                bootstrap_seed=0,
                include_wild_bootstrap=False,
            )
            selected = candidate_bounds["selected_policy_by_candidate"]

            # Read simulator oracle truth only after all candidate estimates,
            # bounds, and candidate-specific selector decisions are fixed.
            oracle = eval_generated["oracle"]
            oracle_metrics = {
                kind: _summarize_oracle_policy(policy_weights[kind], oracle, eval_config)
                for kind in SUPPORTED_LEARNERS
            }
            methods = {
                "candidate_b_conditional_moments": candidate_bounds["candidate_b_conditional_moments"],
            }
            candidate_rows = {}
            for method, bounds in methods.items():
                for kind in SUPPORTED_LEARNERS:
                    if not np.isclose(
                        bounds[kind]["value_estimate_per_eligible"],
                        baseline_bounds[kind]["value_estimate_per_eligible"],
                        rtol=0.0, atol=1e-12,
                    ):
                        raise AssertionError("candidate changed the deployed point estimate")
                candidate_rows[method] = _candidate_row(
                    bounds, selected[method], oracle_metrics, exact_null
                )

            row = {
                "scenario_id": spec.scenario_id,
                "replicate": int(replicate),
                "exact_null": bool(exact_null),
                "candidate_policy_selection_performed": True,
                "evaluation_seed": int(evaluation_seed),
                "bootstrap_seed": None,
                "bootstrap_draws": 0,
                "training_seed_manifest": {
                    "training_seed": int(train_seed),
                    "calibration_seed": int(calibration_seed),
                    "nuisance_seed": int(nuisance_seed),
                    "moment_model_seed": int(moment_seed),
                    "learner_random_states": {
                        name: int(value) for name, value in learner_random_states.items()
                    },
                },
                "candidates": candidate_rows,
                "validation_generated": False,
                "locked_test_generated": False,
                "oracle_training_leakage": False,
                "training_evaluation_ids_disjoint": True,
            }
            scenario_rows.append(row)
            all_rows.append(row)

        scenario_results[spec.scenario_id] = _summarize_mechanism(
            scenario_rows, spec.scenario_id, exact_null
        )

    if len(used_evaluation_seeds) != len(scenario_results) * replicate_count:
        raise AssertionError("unexpected number of unique acceptance evaluation seeds")

    overall = {}
    for candidate in CANDIDATES:
        mechanism_coverage_pass = all(
            scenario_results[s]["candidates"][candidate]["joint_coverage_pass"]
            for s in scenario_results
        )
        null_false_action_pass = all(
            scenario_results[s]["candidates"][candidate]["exact_null_false_action_pass"]
            for s in scenario_results
            if scenario_results[s]["exact_null"]
        )
        overall[candidate] = {
            "coverage_pass_all_six_mechanisms": bool(mechanism_coverage_pass),
            "false_action_pass_both_null_mechanisms": bool(null_false_action_pass),
            "eligible_to_advance": bool(
                mechanism_coverage_pass and null_false_action_pass
            ),
        }

    eligible = [name for name, value in overall.items() if value["eligible_to_advance"]]
    operating_characteristics = {
        "false_action_acceptance": {
            "replicates_per_null_mechanism": N_REPLICATES,
            "one_sided_cp_upper_limit": 0.95,
            "maximum_false_actions": FALSE_ACTION_COUNT_MAX,
            "maximum_false_action_rate": FALSE_ACTION_RATE_MAX,
            "pass_probability_at_true_rate_5_percent": float(
                binom.cdf(FALSE_ACTION_COUNT_MAX, N_REPLICATES, 0.05)
            ),
            "pass_probability_at_true_rate_3_percent": float(
                binom.cdf(FALSE_ACTION_COUNT_MAX, N_REPLICATES, 0.03)
            ),
            "pass_probability_at_true_rate_2_5_percent": float(
                binom.cdf(FALSE_ACTION_COUNT_MAX, N_REPLICATES, 0.025)
            ),
            "joint_pass_probability_at_observed_candidate_b_rates_if_independent": float(
                binom.cdf(FALSE_ACTION_COUNT_MAX, N_REPLICATES, 24 / N_REPLICATES)
                * binom.cdf(FALSE_ACTION_COUNT_MAX, N_REPLICATES, 38 / N_REPLICATES)
            ),
        },
        "joint_coverage_acceptance": {
            "replicates_per_mechanism": N_REPLICATES,
            "one_sided_cp_lower_limit": 0.95,
            "minimum_successes": COVERAGE_SUCCESS_MIN,
            "minimum_coverage_lower_bound": COVERAGE_FLOOR,
            "pass_probability_at_true_coverage_92_percent": float(
                binom.sf(COVERAGE_SUCCESS_MIN - 1, N_REPLICATES, 0.92)
            ),
            "pass_probability_at_true_coverage_94_percent": float(
                binom.sf(COVERAGE_SUCCESS_MIN - 1, N_REPLICATES, 0.94)
            ),
        },
        "assumptions": [
            "Each mechanism-specific count is binomial under independent replicate seeds conditional on the fixed covariate population and registered DGP.",
            "The joint false-action probability is illustrative and multiplies the two mechanism-specific pass probabilities; it assumes independence between the two mechanism-level counts.",
            "The six coverage components and two false-action components form an intersection-union acceptance gate; every component must pass separately.",
        ],
    }
    report = {
        "protocol": "phase3_gate2_v2_frozen_acceptance_candidate_b_v1",
        "protocol_version": "1.0.0",
        "status": (
            "frozen_acceptance_shard_complete"
            if len(scenario_results) != 6 or replicate_count != N_REPLICATES
            else "frozen_acceptance_study_complete"
        ),
        "confirmatory": True,
        "decision_grade": False,
        "method_selected": True,
        "candidate_selection_performed": False,
        "frozen_candidate": "candidate_b_conditional_moments",
        "candidate_methods": list(CANDIDATES),
        "candidate_policy_selection_performed": True,
        "validation_generated": False,
        "locked_test_generated": False,
        "acceptance_indices_accessed": True,
        "locked_mechanisms_accessed": False,
        "oracle_training_leakage": False,
        "real_customer_targeting_authorized": False,
        "source_commit_sha": os.environ.get("GITHUB_SHA"),
        "design": {
            "root_seed": ROOT_SEED,
            "covariate_split_seed": SPLIT_SEED,
            "training_replicates_per_mechanism": replicate_count,
            "replicate_indices": [replicate_start, replicate_stop - 1],
            "total_mechanism_replicate_units": len(scenario_results) * replicate_count,
            "evaluation_draws_per_replicate": 1,
            "evaluation_seed_stream_id": EVALUATION_STREAM_ID,
            "wild_bootstrap_draws_per_replicate": BOOTSTRAP_DRAWS,
            "wild_bootstrap_seed_stream_id": None,
            "confidence_level": CONFIDENCE_LEVEL,
            "outcome_horizon_months": 6,
            "baseline_risk_design": "generic",
            "economic_scope": "separate treatment value and treatment cost",
            "policy_family": list(SUPPORTED_LEARNERS),
            "no_action_policy": "exact zero value and lower bound",
            "capacity_fraction": float(PRIMARY_CAPACITY_FRACTION),
            "coverage_lower_limit_floor": COVERAGE_FLOOR,
            "coverage_success_minimum": COVERAGE_SUCCESS_MIN,
            "false_action_rate_screen": FALSE_ACTION_RATE_MAX,
            "false_action_count_maximum_per_null": FALSE_ACTION_COUNT_MAX,
            "development_scenario_ids": list(scenario_results),
            "fixed_between_replicates": [
                "Phase 1 covariate rows and deterministic train/evaluation split",
                "learner family, selected learner configuration, and policy construction",
                "10% capacity and economic assumptions",
                "five learned policy family S/T/X/R/DR and no-action exact zero",
            ],
            "replicate_specific": [
                "training factual data and fitted learner/nuisance/moment models",
                "evaluation treatment assignment and six-month binary churn outcome",
                "candidate-specific variance estimates, bounds, and selector decisions",
            ],
            "seed_partition": (
                "Only reserved acceptance indices 1850-3149 are generated for the six "
                "registered development mechanisms. All four locked mechanisms "
                "remain untouched."
            ),
        },
        "inputs": {
            "covariates_sha256": _sha256_frame(covariate_frame),
            "training_covariates_sha256": _sha256_frame(train_frame),
            "evaluation_covariates_sha256": _sha256_frame(eval_frame),
            "selected_config_sha256": selected_config_sha256,
            "runner_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "candidate_variance_module_sha256": hashlib.sha256(
                Path(__file__).parents[1].joinpath("src", "ecomopti", "phase3", "research", "gate2_v2_variance.py").read_bytes()
            ).hexdigest(),
            "base_policy_module_sha256": hashlib.sha256(
                Path(__file__).parents[1].joinpath("src", "ecomopti", "phase3", "research", "abstention_policy_v1.py").read_bytes()
            ).hexdigest(),
            "nested_diagnostic_module_sha256": hashlib.sha256(
                Path(__file__).parents[1].joinpath("src", "ecomopti", "phase3", "research", "nested_training_eval_gate2_v2_benchmark.py").read_bytes()
            ).hexdigest(),
            "simulator_module_sha256": hashlib.sha256(
                Path(__file__).parents[1].joinpath("src", "ecomopti", "phase3", "research", "simulator_v1.py").read_bytes()
            ).hexdigest(),
            "scenario_registry_module_sha256": hashlib.sha256(
                Path(__file__).parents[1].joinpath("src", "ecomopti", "phase3", "research", "scenario_registry_v1.py").read_bytes()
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
        "scenario_summaries": scenario_results,
        "candidate_screen_summary": overall,
        "operating_characteristics": operating_characteristics,
        "eligible_candidates": eligible,
        "replicate_results": all_rows,
        "integrity": {
            "replicate_units": len(all_rows),
            "expected_replicate_units": len(scenario_results) * replicate_count,
            "all_units_unique": len({
                (row["scenario_id"], row["replicate"]) for row in all_rows
            }) == 6 * N_REPLICATES,
            "training_evaluation_customers_disjoint": True,
            "validation_generated": False,
            "locked_test_generated": False,
            "acceptance_indices_accessed": False,
            "locked_mechanisms_accessed": False,
            "oracle_training_leakage": False,
        },
        "limitations": [
            "This is the frozen Candidate B acceptance study on indices 1850-3149, not evidence from real customers.",
            "It is conditional on the fixed Phase 1 covariate population, deterministic split, six registered mechanisms, and the specified synthetic simulator.",
            "Each replicate has one evaluation draw; the full replicate design captures variation across training, nuisance fitting, policy learning, and evaluation.",
            "Candidate B uses five-fold training-only out-of-fold AIPW residual moments, transported to evaluation residuals formed with full-training nuisance fits; this transport assumption remains material.",
            "Candidate B uses model-based conditional second moments and Student-t/Bonferroni bounds; no wild bootstrap or alternative inference candidate is evaluated.",
            "Passing all registered components supports Gate 2 statistical validation only within the synthetic experiment; it does not authorize real-customer targeting or production use.",
        ],
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--selected-config", type=Path, default=Path("configs/phase3_tuning_selected_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase3/gate2_v2_selection_screen/report.json"))
    parser.add_argument("--replicate-start", type=int, default=TRAINING_REPLICATE_START)
    parser.add_argument("--replicate-stop", type=int, default=TRAINING_REPLICATE_STOP)
    parser.add_argument("--scenario-id", action="append", dest="scenario_ids")
    args = parser.parse_args()
    report = run_acceptance_study(
        pd.read_csv(args.covariates_csv),
        selected_config_path=args.selected_config,
        output_path=args.output,
        replicate_start=args.replicate_start,
        replicate_stop=args.replicate_stop,
        scenario_ids=tuple(args.scenario_ids) if args.scenario_ids else None,
    )
    print(json.dumps({
        "status": report["status"],
        "source_commit_sha": report["source_commit_sha"],
        "acceptance_summary": report["candidate_screen_summary"],
        "eligible_candidates": report["eligible_candidates"],
        "replicate_units": report["integrity"]["replicate_units"],
        "acceptance_indices_accessed": report["acceptance_indices_accessed"],
        "locked_test_generated": report["locked_test_generated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
