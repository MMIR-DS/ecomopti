"""Frozen Candidate B Gate 3 acceptance shard runner v0.2.1.

Uses the exact Gate 2 Phase 1 covariate frame and frozen Candidate B implementation.
Each invocation executes one primary scenario and a fixed replicate slice.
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
from scipy.stats import beta
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info, threadpool_limits

from ecomopti.phase3.research.abstention_policy_v1 import (
    PRIMARY_CAPACITY_FRACTION,
    _fit_policy_nuisance,
    _policy_weights,
    _sha256_frame,
    _summarize_oracle_policy,
    dr_incremental_utility_scores,
    select_policy_with_abstention,
    simultaneous_policy_value_bounds,
)
from ecomopti.phase3.research.estimators import MetaLearner, SUPPORTED_LEARNERS
from ecomopti.phase3.research.gate2_v2_variance import (
    evaluate_conditional_variance_candidates,
    fit_oof_residual_moment_models,
)
from ecomopti.phase3.research.gate3_protocol_v1 import SCENARIOS
from ecomopti.phase3.research.nested_training_eval_gate2_v2_benchmark import (
    SPLIT_SEED,
    _load_learner_overrides,
    _validate_covariates,
)
from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)

PROTOCOL_ID = "phase3_gate3_candidate_b_acceptance_v0_2_1"
PROTOCOL_VERSION = "0.2.1"
REPLICATE_START = 0
REPLICATE_STOP = 1300
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_DRAWS = 0
STREAMS = {
    "training": 101,
    "calibration": 102,
    "nuisance": 103,
    "moment_model": 104,
    "evaluation": 110,
}
LEARNER_STREAM_BASE = 120
ROOT_SEED = 20261219
PRIMARY_SCENARIO_IDS = (
    "dev_randomized_null",
    "dev_randomized_constant",
    "dev_randomized_smooth",
    "dev_observed_null",
    "dev_observed_constant",
    "dev_observed_smooth",
    "gate3_nonlinear_observed_confounding_exact_null",
)


def _mix_seed_u32(value: int) -> int:
    """Apply a bijective 32-bit finalizer so encoded learner coordinates stay unique."""
    value &= 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x85EBCA6B) & 0xFFFFFFFF
    value ^= value >> 13
    value = (value * 0xC2B2AE35) & 0xFFFFFFFF
    value ^= value >> 16
    return value


def derive_gate3_acceptance_seed(scenario_index: int, replicate: int, stream_id: int) -> int:
    """Derive deterministic seeds; learner streams are collision-free over the registered design."""
    coordinates = (ROOT_SEED, scenario_index, replicate, stream_id)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in coordinates):
        raise ValueError("seed coordinates must be non-negative integers")
    if LEARNER_STREAM_BASE <= stream_id < LEARNER_STREAM_BASE + len(SUPPORTED_LEARNERS):
        learner_index = stream_id - LEARNER_STREAM_BASE
        base = int(np.random.SeedSequence([ROOT_SEED, LEARNER_STREAM_BASE]).generate_state(1, dtype="uint32")[0])
        linear_index = (
            (scenario_index * REPLICATE_STOP + replicate) * len(SUPPORTED_LEARNERS)
            + learner_index
        )
        return _mix_seed_u32((base + linear_index) & 0xFFFFFFFF)
    sequence = np.random.SeedSequence(list(coordinates))
    return int(sequence.generate_state(1, dtype="uint32")[0])


GATE3_FREEZE_MANIFEST = Path("configs/phase3_gate3_acceptance_v0_2_1_freeze.json")
GATE2_FREEZE_MANIFEST = Path("configs/phase3_gate2_v2_method_freeze_candidate_b.json")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_frozen_protocol() -> str:
    """Fail closed until the protocol has an explicit, committed freeze manifest."""
    if not GATE3_FREEZE_MANIFEST.is_file():
        raise RuntimeError("Gate 3 acceptance protocol is not frozen; freeze manifest is missing")
    manifest = json.loads(GATE3_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    expected = {
        "protocol": PROTOCOL_ID,
        "protocol_version": PROTOCOL_VERSION,
        "status": "FROZEN",
        "root_seed": ROOT_SEED,
        "primary_scenario_ids": list(PRIMARY_SCENARIO_IDS),
        "replicates_per_scenario": REPLICATE_STOP,
        "candidate": "candidate_b_conditional_moments_frozen_at_gate2_v2",
        "decision_grade": False,
        "real_customer_targeting_authorized": False,
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Gate 3 freeze manifest does not match runner contract: {mismatches}")
    expected_files = {
        "protocol_document_sha256": Path("docs/phase3_gate3_acceptance_protocol_v0_2_1.md"),
        "acceptance_helper_sha256": Path("src/ecomopti/phase3/research/gate3_acceptance_protocol_v0_2.py"),
        "acceptance_runner_sha256": Path(__file__),
        "acceptance_aggregator_sha256": Path("scripts/aggregate_phase3_gate3_acceptance_shards.py"),
        "acceptance_workflow_sha256": Path(".github/workflows/phase3-gate3-v021-acceptance.yml"),
        "gate2_freeze_manifest_sha256": GATE2_FREEZE_MANIFEST,
        "selected_config_sha256": Path("configs/phase3_tuning_selected_v1.json"),
    }
    declared_hashes = manifest.get("file_hashes", {})
    file_mismatches = {
        key: {
            "expected": declared_hashes.get(key),
            "actual": _sha256_file(path) if path.is_file() else None,
        }
        for key, path in expected_files.items()
        if not path.is_file() or declared_hashes.get(key) != _sha256_file(path)
    }
    if file_mismatches:
        raise RuntimeError(f"Gate 3 frozen file hashes do not match: {file_mismatches}")
    return _sha256_file(GATE3_FREEZE_MANIFEST)


def _cp_lower(successes: int, n: int) -> float:
    return 0.0 if successes <= 0 else float(beta.ppf(0.05, successes, n - successes + 1))


def _cp_upper(events: int, n: int) -> float:
    return 1.0 if events >= n else float(beta.ppf(0.95, events + 1, n - events))


def _config(scenario, seed: int) -> SimulatorConfig:
    return SimulatorConfig(
        assignment_regime=scenario.assignment_regime,
        effect_regime=scenario.effect_regime,
        assignment_rate=0.35,
        confounding_strength=1.0,
        overlap_strength=4.0,
        effect_amplitude=0.04,
        treatment_value=100.0,
        treatment_cost=2.0,
        seed=int(seed),
    )


def _coverage_assessable(identification_status: str) -> bool:
    return identification_status.startswith("identified_") or identification_status.startswith("weak_support_")


def _validate_frozen_inputs(covariates: pd.DataFrame, selected_config_path: Path):
    covariate_frame, feature_columns = _validate_covariates(covariates, "customerID")
    train_frame, eval_frame = train_test_split(
        covariate_frame.reset_index(drop=True),
        test_size=0.35,
        random_state=SPLIT_SEED,
        shuffle=True,
    )
    train_frame = train_frame.reset_index(drop=True)
    eval_frame = eval_frame.reset_index(drop=True)
    manifest = json.loads(GATE2_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    expected = manifest["selection_input_hashes"]
    learner_overrides, selected_config_sha256 = _load_learner_overrides(selected_config_path)
    actual = {
        "selected_config_sha256": selected_config_sha256,
        "covariates_sha256": _sha256_frame(covariate_frame),
        "training_covariates_sha256": _sha256_frame(train_frame),
        "evaluation_covariates_sha256": _sha256_frame(eval_frame),
        "candidate_variance_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/gate2_v2_variance.py")),
        "base_policy_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/abstention_policy_v1.py")),
        "nested_diagnostic_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/nested_training_eval_gate2_v2_benchmark.py")),
        "simulator_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/simulator_v1.py")),
        "scenario_registry_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/scenario_registry_v1.py")),
    }
    mismatches = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in actual
        if expected.get(key) != actual[key]
    }
    if mismatches:
        raise RuntimeError(f"Gate 2 frozen input/source hash mismatch: {mismatches}")
    train_ids = set(train_frame["customerID"].astype(str))
    eval_ids = set(eval_frame["customerID"].astype(str))
    if train_ids.intersection(eval_ids):
        raise AssertionError("Gate 3 training/evaluation customer IDs overlap")
    return covariate_frame, feature_columns, train_frame, eval_frame, learner_overrides, selected_config_sha256, actual


def _summarize_scenario(rows: list[dict], scenario) -> dict:
    n = len(rows)
    coverage_count = sum(int(row["joint_covered"]) for row in rows)
    false_count = (
        sum(int(row["false_action"]) for row in rows)
        if scenario.effect_regime == "exact_null" else None
    )
    return {
        "scenario_id": scenario.scenario_id,
        "partition_origin": scenario.partition_origin,
        "exposure_class": scenario.exposure_class,
        "assignment_regime": scenario.assignment_regime,
        "effect_regime": scenario.effect_regime,
        "identification_status": scenario.identification_status,
        "coverage_assessable_under_registered_identification_label": _coverage_assessable(
            scenario.identification_status
        ),
        "replicates": n,
        "joint_coverage_count": int(coverage_count),
        "joint_coverage_rate": float(coverage_count / n),
        "joint_coverage_cp_lower_95_descriptive": _cp_lower(coverage_count, n),
        "joint_coverage_interpretation": (
            "descriptive coverage diagnostic; eligible for identified/weak-support analysis"
            if _coverage_assessable(scenario.identification_status)
            else "not an identification-valid coverage gate; target is not identified from observed covariates"
        ),
        "exact_null_false_action_count": false_count,
        "exact_null_false_action_rate": (
            float(false_count / n) if false_count is not None else None
        ),
        "exact_null_false_action_cp_upper_95_descriptive": (
            _cp_upper(false_count, n) if false_count is not None else None
        ),
        "mean_selected_policy_value_per_eligible": float(np.mean([
            row["selected_policy_true_value_per_eligible"] for row in rows
        ])),
        "mean_oracle_policy_value_per_eligible": float(np.mean([
            row["oracle_policy_true_value_per_eligible"] for row in rows
        ])),
        "mean_regret_vs_oracle_per_eligible": float(np.mean([
            row["regret_vs_oracle_per_eligible"] for row in rows
        ])),
        "mean_selected_fraction": float(np.mean([row["selected_fraction"] for row in rows])),
        "mean_harmful_treatment_fraction_selected": float(np.mean([
            row["harmful_treatment_fraction_selected"] for row in rows
        ])),
        "no_action_fraction": float(np.mean([row["selected_policy"] == "no_action" for row in rows])),
        "policy_level_coverage": {
            kind: float(np.mean([row["policies"][kind]["covered"] for row in rows]))
            for kind in SUPPORTED_LEARNERS
        },
        "policy_level_mean_standard_error": {
            kind: float(np.mean([row["policies"][kind]["standard_error"] for row in rows]))
            for kind in SUPPORTED_LEARNERS
        },
    }


def run_acceptance_shard(
    covariates: pd.DataFrame,
    *,
    selected_config_path: Path,
    output_path: Path,
    scenario_ids: tuple[str, ...] | None = None,
    replicate_start: int = REPLICATE_START,
    replicate_stop: int = REPLICATE_STOP,
) -> dict:
    if not (REPLICATE_START <= replicate_start < replicate_stop <= REPLICATE_STOP):
        raise ValueError("replicate slice must be within the registered 0-1299 Gate 3 acceptance partition")
    requested = set(scenario_ids) if scenario_ids is not None else set(PRIMARY_SCENARIO_IDS)
    known = set(PRIMARY_SCENARIO_IDS)
    if not requested or requested - known:
        raise ValueError(f"scenario_ids must be a non-empty subset of {sorted(known)}")
    if len(requested) != 1:
        raise ValueError("an acceptance shard must contain exactly one primary scenario")
    freeze_manifest_sha256 = _require_frozen_protocol()

    (
        covariate_frame, feature_columns, train_frame, eval_frame,
        learner_overrides, selected_config_sha256, frozen_input_hashes,
    ) = _validate_frozen_inputs(covariates, selected_config_path)
    train_ids = set(train_frame["customerID"].astype(str))
    eval_ids = set(eval_frame["customerID"].astype(str))
    X_eval = eval_frame.loc[:, feature_columns].to_numpy(dtype=float)
    capacity = max(1, int(np.floor(len(X_eval) * PRIMARY_CAPACITY_FRACTION)))
    rows_by_scenario = {}
    seed_sets = {name: set() for name in STREAMS if name != "evaluation"}
    seed_sets["learner"] = set()
    seed_sets["evaluation"] = set()
    all_rows = []

    with threadpool_limits(limits=1):
        active_threadpools = threadpool_info()
        for scenario_index, scenario in enumerate(SCENARIOS):
            if scenario.scenario_id not in requested:
                continue
            scenario_rows = []
            exact_null = scenario.effect_regime == "exact_null"
            for replicate in range(replicate_start, replicate_stop):
                seeds = {
                    name: derive_gate3_acceptance_seed(scenario_index, replicate, stream)
                    for name, stream in STREAMS.items()
                }
                learner_seeds = {
                    kind: derive_gate3_acceptance_seed(
                        scenario_index, replicate, LEARNER_STREAM_BASE + index
                    )
                    for index, kind in enumerate(SUPPORTED_LEARNERS)
                }
                evaluation_seed = seeds["evaluation"]
                for name, value in seeds.items():
                    if name == "evaluation":
                        continue
                    if value in seed_sets[name]:
                        raise AssertionError(f"duplicate {name} seed")
                    seed_sets[name].add(value)
                for value in learner_seeds.values():
                    if value in seed_sets["learner"]:
                        raise AssertionError("duplicate learner seed")
                    seed_sets["learner"].add(value)
                if evaluation_seed in seed_sets["evaluation"]:
                    raise AssertionError("duplicate evaluation seed")
                seed_sets["evaluation"].add(evaluation_seed)

                train_config = _config(scenario, seeds["training"])
                calibration_config = _config(scenario, seeds["calibration"])
                eval_config = _config(scenario, evaluation_seed)
                calibration = fit_simulator_calibration(
                    train_frame, calibration_config, id_column="customerID"
                )
                train_generated = generate_causal_dataset(
                    train_frame, train_config,
                    id_column="customerID", calibration=calibration,
                )
                train_factual = train_generated["factual"]
                if any(str(name).startswith("true_") or name == "hidden_u" for name in train_factual.columns):
                    raise AssertionError("oracle fields leaked into training factual data")
                X_train = train_factual.loc[:, feature_columns].to_numpy(dtype=float)
                A_train = train_factual["A"].to_numpy(dtype=int)
                Y_train = train_factual["Y"].to_numpy(dtype=int)

                models = {}
                for kind in SUPPORTED_LEARNERS:
                    model = MetaLearner(
                        kind,
                        random_state=learner_seeds[kind],
                        learner_params=learner_overrides.get(kind),
                    )
                    model.fit(X_train, A_train, Y_train)
                    models[kind] = model

                randomized_rate = (
                    float(train_config.assignment_rate)
                    if scenario.assignment_regime == "randomized" else None
                )
                nuisance_predict = _fit_policy_nuisance(
                    X_train, A_train, Y_train,
                    randomized_rate=randomized_rate,
                    seed=seeds["nuisance"],
                )
                moment_models = fit_oof_residual_moment_models(
                    X_train, A_train, Y_train,
                    randomized_rate=randomized_rate,
                    seed=seeds["moment_model"],
                    n_splits=5,
                )
                eval_generated = generate_causal_dataset(
                    eval_frame, eval_config,
                    id_column="customerID", calibration=calibration,
                )
                eval_factual = eval_generated["factual"]
                if any(str(name).startswith("true_") or name == "hidden_u" for name in eval_factual.columns):
                    raise AssertionError("oracle fields leaked into evaluation factual data")
                X_eval_current = eval_factual.loc[:, feature_columns].to_numpy(dtype=float)
                if not np.array_equal(X_eval_current, X_eval):
                    raise AssertionError("evaluation feature frame changed across replicates")

                predictions = {
                    kind: np.asarray(model.effect(X_eval_current), dtype=float)
                    for kind, model in models.items()
                }
                e_hat, mu0, mu1 = nuisance_predict(X_eval_current)
                policy_weights = {
                    kind: _policy_weights(
                        predictions[kind], eval_config.treatment_value,
                        eval_config.treatment_cost, capacity,
                    )
                    for kind in SUPPORTED_LEARNERS
                }
                scores = dr_incremental_utility_scores(
                    eval_factual["Y"].to_numpy(dtype=int),
                    eval_factual["A"].to_numpy(dtype=int),
                    e_hat, mu0, mu1,
                    treatment_value=eval_config.treatment_value,
                    treatment_cost=eval_config.treatment_cost,
                )
                weighted_scores = {
                    kind: policy_weights[kind] * scores
                    for kind in SUPPORTED_LEARNERS
                }
                baseline_bounds = simultaneous_policy_value_bounds(
                    weighted_scores, confidence_level=CONFIDENCE_LEVEL
                )
                inference = evaluate_conditional_variance_candidates(
                    y_eval=eval_factual["Y"].to_numpy(dtype=int),
                    treatment_eval=eval_factual["A"].to_numpy(dtype=int),
                    propensity_eval=e_hat,
                    mu0_eval=mu0,
                    mu1_eval=mu1,
                    X_eval=X_eval_current,
                    scores_by_policy=weighted_scores,
                    weights_by_policy=policy_weights,
                    moment_models=moment_models,
                    treatment_value=eval_config.treatment_value,
                    confidence_level=CONFIDENCE_LEVEL,
                    n_bootstrap=BOOTSTRAP_DRAWS,
                    bootstrap_seed=0,
                    include_wild_bootstrap=False,
                )
                bounds = inference["candidate_b_conditional_moments"]
                selected = inference["selected_policy_by_candidate"]["candidate_b_conditional_moments"]
                if selected != select_policy_with_abstention(bounds):
                    raise AssertionError("Candidate B selector differs from the frozen abstention rule")
                for kind in SUPPORTED_LEARNERS:
                    if not np.isclose(
                        bounds[kind]["value_estimate_per_eligible"],
                        baseline_bounds[kind]["value_estimate_per_eligible"],
                        rtol=0.0, atol=1e-12,
                    ):
                        raise AssertionError("Candidate B changed the frozen policy-value point estimate")

                # Oracle is read only after the learner, nuisance, policy weights,
                # Candidate B bounds, and selected policy are fixed.
                oracle = eval_generated["oracle"]
                oracle_metrics = {
                    kind: _summarize_oracle_policy(policy_weights[kind], oracle, eval_config)
                    for kind in SUPPORTED_LEARNERS
                }
                delta = oracle["true_delta_p"].to_numpy(dtype=float)
                oracle_weights = _policy_weights(
                    -delta, eval_config.treatment_value,
                    eval_config.treatment_cost, capacity,
                )
                oracle_policy = _summarize_oracle_policy(
                    oracle_weights, oracle, eval_config
                )
                selected_value = (
                    0.0 if selected == "no_action"
                    else float(oracle_metrics[selected]["true_expected_incremental_value_per_eligible"])
                )
                selected_metrics = (
                    None if selected == "no_action" else oracle_metrics[selected]
                )
                oracle_value = float(
                    oracle_policy["true_expected_incremental_value_per_eligible"]
                )
                best_learner_value = max(
                    float(item["true_expected_incremental_value_per_eligible"])
                    for item in oracle_metrics.values()
                )
                learner_menu_regret = oracle_value - best_learner_value
                candidate_b_selection_penalty = best_learner_value - selected_value
                policy_rows = {}
                for kind in SUPPORTED_LEARNERS:
                    bound = bounds[kind]
                    true_value = float(
                        oracle_metrics[kind]["true_expected_incremental_value_per_eligible"]
                    )
                    policy_rows[kind] = {
                        "estimate": float(bound["value_estimate_per_eligible"]),
                        "standard_error": float(bound["standard_error"]),
                        "lower_bound": float(bound["simultaneous_lcb_per_eligible"]),
                        "true_value": true_value,
                        "covered": bool(bound["simultaneous_lcb_per_eligible"] <= true_value),
                        "regret_vs_oracle": float(
                            oracle_policy["true_expected_incremental_value_per_eligible"] - true_value
                        ),
                        "harmful_fraction_selected": float(
                            oracle_metrics[kind]["harmful_fraction_selected"]
                        ),
                    }
                row = {
                    "scenario_id": scenario.scenario_id,
                    "replicate": int(replicate),
                    "exact_null": bool(exact_null),
                    "identification_status": scenario.identification_status,
                    "selected_policy": selected,
                    "joint_covered": bool(all(v["covered"] for v in policy_rows.values())),
                    "false_action": bool(exact_null and selected != "no_action"),
                    "selected_policy_true_value_per_eligible": selected_value,
                    "oracle_policy_true_value_per_eligible": float(
                        oracle_policy["true_expected_incremental_value_per_eligible"]
                    ),
                    "regret_vs_oracle_per_eligible": float(oracle_value - selected_value),
                    "best_learner_policy_true_value_per_eligible": float(best_learner_value),
                    "learner_menu_regret_per_eligible": float(learner_menu_regret),
                    "candidate_b_selection_penalty_per_eligible": float(candidate_b_selection_penalty),
                    "selected_fraction": (
                        0.0 if selected_metrics is None else float(selected_metrics["selected_fraction"])
                    ),
                    "harmful_treatment_fraction_selected": (
                        0.0 if selected_metrics is None else float(selected_metrics["harmful_fraction_selected"])
                    ),
                    "policies": policy_rows,
                    "training_seed_manifest": {
                        **{k: int(v) for k, v in seeds.items() if k != "evaluation"},
                        "learner_random_states": {
                            k: int(v) for k, v in learner_seeds.items()
                        },
                    },
                    "evaluation_seed": int(evaluation_seed),
                    "training_evaluation_ids_disjoint": bool(train_ids.isdisjoint(eval_ids)),
                    "training_columns": list(train_factual.columns),
                    "oracle_training_leakage": False,
                    "registered_validation_stress_scenario": scenario.partition_origin == "validation",
                    "blind_gate4_holdout_access": False,
                    "wild_bootstrap_draws": 0,
                }
                scenario_rows.append(row)
                all_rows.append(row)
            rows_by_scenario[scenario.scenario_id] = scenario_rows

    scenario_summaries = {
        scenario_id: _summarize_scenario(
            rows, next(s for s in SCENARIOS if s.scenario_id == scenario_id)
        )
        for scenario_id, rows in rows_by_scenario.items()
    }
    report = {
        "protocol": PROTOCOL_ID,
        "protocol_version": PROTOCOL_VERSION,
        "status": "frozen_acceptance_shard_complete",
        "confirmatory": True,
        "decision_grade": False,
        "candidate": "candidate_b_conditional_moments_frozen_at_gate2_v2",
        "candidate_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "gate2_acceptance_data_access": False,
        "acceptance_indices_accessed": True,
        "locked_mechanisms_accessed": False,
        "method_selected": True,
        "frozen_candidate": "candidate_b_conditional_moments",
        "blind_gate4_holdout_access": False,
        "exposed_former_locked_scenarios_used_as_stress_only": False,
        "real_customer_targeting_authorized": False,
        "source_commit_sha": os.environ.get("GITHUB_SHA"),
        "freeze_manifest_sha256": freeze_manifest_sha256,
        "design": {
            "root_seed": ROOT_SEED,
            "replicates_per_scenario": REPLICATE_STOP,
            "shard_size": 100,
            "replicate_indices": [replicate_start, replicate_stop - 1],
            "replicates_per_scenario_in_shard": replicate_stop - replicate_start,
            "scenario_ids": sorted(requested),
            "total_replicate_units": len(all_rows),
            "covariate_population": "exact Gate 2 Phase 1 covariate frame from data/splits/train.csv",
            "covariate_split_seed": SPLIT_SEED,
            "training_fraction": 0.65,
            "evaluation_fraction": 0.35,
            "outcome_horizon_months": 6,
            "baseline_risk_design": "generic",
            "treatment_value": 100.0,
            "treatment_cost": 2.0,
            "capacity_fraction": float(PRIMARY_CAPACITY_FRACTION),
            "policy_family": list(SUPPORTED_LEARNERS),
            "confidence_level": CONFIDENCE_LEVEL,
            "candidate_b_method": "five-fold training-only OOF AIPW residual mean/second-moment models; Student-t Bonferroni across five policies; abstain unless maximum LCB > 0",
            "seed_streams": {**STREAMS, "learner_random_state_base": LEARNER_STREAM_BASE},
            "wild_bootstrap_draws": 0,
        },
        "inputs": {
            **frozen_input_hashes,
            "covariate_frame_sha256": _sha256_frame(covariate_frame),
            "training_covariates_sha256": _sha256_frame(train_frame),
            "evaluation_covariates_sha256": _sha256_frame(eval_frame),
            "gate3_protocol_module_sha256": _sha256_file(Path("src/ecomopti/phase3/research/gate3_protocol_v1.py")),
            "runner_module_sha256": _sha256_file(Path(__file__)),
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
        "replicate_results": all_rows,
        "seed_integrity": {
            name: {"count": len(values), "unique": len(values)}
            for name, values in seed_sets.items()
        },
        "integrity": {
            "replicate_units": len(all_rows),
            "all_scenario_replicate_units_unique": len({
                (row["scenario_id"], row["replicate"]) for row in all_rows
            }) == len(all_rows),
            "training_evaluation_customer_ids_disjoint": bool(train_ids.isdisjoint(eval_ids)),
            "all_oracle_columns_excluded_from_training": all(
                not any(str(name).startswith("true_") or name == "hidden_u" for name in row.get("training_columns", []))
                for row in all_rows
            ),
            "registered_validation_stress_scenarios_generated": any(
                s.partition_origin == "validation" for s in SCENARIOS if s.scenario_id in requested
            ),
            "blind_gate4_holdout_access": False,
            "gate2_acceptance_data_access": False,
            "acceptance_indices_accessed": True,
            "locked_mechanisms_accessed": False,
            "wild_bootstrap_draws": 0,
            "real_customer_targeting_authorized": False,
        },
        "limitations": [
            "Frozen Candidate B Gate 3 acceptance shard; no method selection or tuning is performed.",
            "Only the seven prespecified primary identified mechanisms are generated; Gate 4 remains untouched.",
            "Latent-confounding and structural-nonoverlap scenarios are not identified from observed covariates; coverage values are descriptive and not valid identification gates.",
            "Poor overlap remains a weak-support sensitivity case; low effective sample size is not automatically non-identification.",
            "Results are conditional on the fixed Phase 1 covariate rows and Gate 2 train/evaluation split.",
            "Candidate B's OOF residual-moment transport assumption remains unchanged from Gate 2.",
            "No real-customer causal identification, targeting authorization, or production readiness is established.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--selected-config", type=Path, default=Path("configs/phase3_tuning_selected_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase3/gate3_acceptance_shards/report.json"))
    parser.add_argument("--scenario-id", action="append", dest="scenario_ids")
    parser.add_argument("--replicate-start", type=int, default=REPLICATE_START)
    parser.add_argument("--replicate-stop", type=int, default=REPLICATE_STOP)
    args = parser.parse_args()
    report = run_acceptance_shard(
        pd.read_csv(args.covariates_csv),
        selected_config_path=args.selected_config,
        output_path=args.output,
        scenario_ids=tuple(args.scenario_ids) if args.scenario_ids else None,
        replicate_start=args.replicate_start,
        replicate_stop=args.replicate_stop,
    )
    print(json.dumps({
        "status": report["status"],
        "source_commit_sha": report["source_commit_sha"],
        "scenario_ids": report["design"]["scenario_ids"],
        "replicate_units": report["integrity"]["replicate_units"],
        "scenario_summaries": report["scenario_summaries"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
