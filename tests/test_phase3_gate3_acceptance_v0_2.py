"""Regression tests for the Gate 3 v0.2.1 acceptance runner and aggregator."""
from __future__ import annotations

import json

import pytest

from scripts import run_phase3_gate3_acceptance as runner
from scripts.aggregate_phase3_gate3_acceptance_shards import (
    PRIMARY_SCENARIO_IDS,
    _validate_row,
    expected_shards,
)
from ecomopti.phase3.research.estimators import SUPPORTED_LEARNERS


def test_acceptance_shard_plan_is_91_fixed_100_replicate_shards():
    shards = expected_shards()
    assert len(shards) == 91
    assert all(
        (scenario, start) in shards
        for scenario in PRIMARY_SCENARIO_IDS
        for start in range(0, 1300, 100)
    )


def test_acceptance_seed_namespace_is_deterministic_and_separate_from_pilot():
    first = runner.derive_gate3_acceptance_seed(0, 0, runner.STREAMS["training"])
    second = runner.derive_gate3_acceptance_seed(0, 0, runner.STREAMS["training"])
    pilot = runner.derive_gate3_acceptance_seed(0, 0, runner.STREAMS["evaluation"])
    assert first == second
    assert first != pilot
    assert first != runner.derive_gate3_acceptance_seed(0, 1, runner.STREAMS["training"])


def test_learner_seed_stream_is_unique_across_all_primary_replicates():
    scenario_indices = [
        index for index, scenario in enumerate(runner.SCENARIOS)
        if scenario.scenario_id in PRIMARY_SCENARIO_IDS
    ]
    seeds = [
        runner.derive_gate3_acceptance_seed(
            scenario_index, replicate, runner.LEARNER_STREAM_BASE + learner_index
        )
        for scenario_index in scenario_indices
        for replicate in range(runner.REPLICATE_STOP)
        for learner_index, _ in enumerate(SUPPORTED_LEARNERS)
    ]
    assert len(seeds) == 7 * 1300 * len(SUPPORTED_LEARNERS)
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= seed <= 0xFFFFFFFF for seed in seeds)
    assert runner.derive_gate3_acceptance_seed(5, 409, 121) != runner.derive_gate3_acceptance_seed(5, 464, 120)


def _valid_null_row():
    scenario_id = "dev_randomized_null"
    scenario_index = next(
        i for i, scenario in enumerate(runner.SCENARIOS)
        if scenario.scenario_id == scenario_id
    )
    replicate = 3
    seeds = {
        name: runner.derive_gate3_acceptance_seed(scenario_index, replicate, stream)
        for name, stream in runner.STREAMS.items()
        if name != "evaluation"
    }
    seeds["learner_random_states"] = {
        learner: runner.derive_gate3_acceptance_seed(
            scenario_index, replicate, runner.LEARNER_STREAM_BASE + i
        )
        for i, learner in enumerate(SUPPORTED_LEARNERS)
    }
    return {
        "scenario_id": scenario_id,
        "replicate": replicate,
        "exact_null": True,
        "training_evaluation_ids_disjoint": True,
        "oracle_training_leakage": False,
        "blind_gate4_holdout_access": False,
        "wild_bootstrap_draws": 0,
        "false_action": False,
        "selected_policy": "no_action",
        "selected_policy_true_value_per_eligible": 0.0,
        "oracle_policy_true_value_per_eligible": 0.1,
        "best_learner_policy_true_value_per_eligible": 0.05,
        "learner_menu_regret_per_eligible": 0.05,
        "candidate_b_selection_penalty_per_eligible": 0.05,
        "regret_vs_oracle_per_eligible": 0.1,
        "joint_covered": True,
        "policies": {learner: {} for learner in SUPPORTED_LEARNERS},
        "training_seed_manifest": seeds,
        "evaluation_seed": runner.derive_gate3_acceptance_seed(
            scenario_index, replicate, runner.STREAMS["evaluation"]
        ),
    }


def test_aggregator_accepts_a_well_formed_replicate_and_seed_manifest():
    row = _valid_null_row()
    result = _validate_row(
        row,
        "dev_randomized_null",
        next(i for i, scenario in enumerate(runner.SCENARIOS)
             if scenario.scenario_id == "dev_randomized_null"),
    )
    assert result["replicate"] == 3


def test_aggregator_rejects_a_replicate_with_a_wrong_seed():
    row = _valid_null_row()
    row["training_seed_manifest"]["training"] += 1
    with pytest.raises(AssertionError, match="training seed"):
        _validate_row(
            row,
            "dev_randomized_null",
            next(i for i, scenario in enumerate(runner.SCENARIOS)
                 if scenario.scenario_id == "dev_randomized_null"),
        )


def test_acceptance_runner_fails_closed_without_freeze_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner, "GATE3_FREEZE_MANIFEST",
        tmp_path / "phase3_gate3_acceptance_v0_2_1_freeze.json",
    )
    with pytest.raises(RuntimeError, match="not frozen"):
        runner._require_frozen_protocol()


def test_acceptance_runner_rejects_a_non_frozen_manifest(tmp_path, monkeypatch):
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps({
        "protocol": runner.PROTOCOL_ID,
        "protocol_version": runner.PROTOCOL_VERSION,
        "status": "DRAFT",
        "root_seed": runner.ROOT_SEED,
        "primary_scenario_ids": list(runner.PRIMARY_SCENARIO_IDS),
        "replicates_per_scenario": runner.REPLICATE_STOP,
        "candidate": "candidate_b_conditional_moments_frozen_at_gate2_v2",
        "decision_grade": False,
        "real_customer_targeting_authorized": False,
    }))
    monkeypatch.setattr(runner, "GATE3_FREEZE_MANIFEST", path)
    with pytest.raises(RuntimeError, match="does not match"):
        runner._require_frozen_protocol()



def test_aggregator_accepts_complete_9100_unit_synthetic_fixture():
    from scripts.aggregate_phase3_gate3_acceptance_shards import aggregate_shard_reports

    reports = []
    scenario_indices = {
        scenario.scenario_id: index
        for index, scenario in enumerate(runner.SCENARIOS)
    }
    for scenario_id in PRIMARY_SCENARIO_IDS:
        scenario = next(
            item for item in runner.SCENARIOS if item.scenario_id == scenario_id
        )
        exact_null = scenario.effect_regime == "exact_null"
        positive = scenario_id in {
            "dev_randomized_constant",
            "dev_randomized_smooth",
            "dev_observed_constant",
            "dev_observed_smooth",
        }
        for start in range(0, 1300, 100):
            stop = min(start + 100, 1300)
            rows = []
            for replicate in range(start, stop):
                index = scenario_indices[scenario_id]
                seeds = {
                    name: runner.derive_gate3_acceptance_seed(index, replicate, stream)
                    for name, stream in runner.STREAMS.items()
                    if name != "evaluation"
                }
                seeds["learner_random_states"] = {
                    learner: runner.derive_gate3_acceptance_seed(
                        index, replicate, runner.LEARNER_STREAM_BASE + learner_index
                    )
                    for learner_index, learner in enumerate(SUPPORTED_LEARNERS)
                }
                oracle_value = 0.1 if positive else 0.0
                best_value = 0.05 if positive else 0.0
                rows.append({
                    "scenario_id": scenario_id,
                    "replicate": replicate,
                    "exact_null": exact_null,
                    "identification_status": scenario.identification_status,
                    "selected_policy": "no_action",
                    "joint_covered": True,
                    "false_action": False,
                    "selected_policy_true_value_per_eligible": 0.0,
                    "oracle_policy_true_value_per_eligible": oracle_value,
                    "best_learner_policy_true_value_per_eligible": best_value,
                    "learner_menu_regret_per_eligible": oracle_value - best_value,
                    "candidate_b_selection_penalty_per_eligible": best_value,
                    "regret_vs_oracle_per_eligible": oracle_value,
                    "selected_fraction": 0.0,
                    "harmful_treatment_fraction_selected": 0.0,
                    "policies": {learner: {} for learner in SUPPORTED_LEARNERS},
                    "training_seed_manifest": seeds,
                    "evaluation_seed": runner.derive_gate3_acceptance_seed(
                        index, replicate, runner.STREAMS["evaluation"]
                    ),
                    "training_evaluation_ids_disjoint": True,
                    "training_columns": ["customerID", "A", "Y"],
                    "oracle_training_leakage": False,
                    "registered_validation_stress_scenario": False,
                    "blind_gate4_holdout_access": False,
                    "wild_bootstrap_draws": 0,
                })
            reports.append({
                "protocol": runner.PROTOCOL_ID,
                "protocol_version": runner.PROTOCOL_VERSION,
                "status": "frozen_acceptance_shard_complete",
                "confirmatory": True,
                "decision_grade": False,
                "candidate": "candidate_b_conditional_moments_frozen_at_gate2_v2",
                "method_selected": True,
                "frozen_candidate": "candidate_b_conditional_moments",
                "exposed_former_locked_scenarios_used_as_stress_only": False,
                "candidate_selection_performed": False,
                "hyperparameter_tuning_performed": False,
                "gate2_acceptance_data_access": False,
                "acceptance_indices_accessed": True,
                "locked_mechanisms_accessed": False,
                "blind_gate4_holdout_access": False,
                "real_customer_targeting_authorized": False,
                "source_commit_sha": "synthetic-fixture-commit",
                "freeze_manifest_sha256": "synthetic-fixture-freeze",
                "design": {
                    "scenario_ids": [scenario_id],
                    "replicate_indices": [start, stop - 1],
                    "root_seed": runner.ROOT_SEED,
                    "replicates_per_scenario": 1300,
                    "shard_size": 100,
                    "policy_family": list(SUPPORTED_LEARNERS),
                    "outcome_horizon_months": 6,
                    "baseline_risk_design": "generic",
                    "treatment_value": 100.0,
                    "treatment_cost": 2.0,
                    "capacity_fraction": float(runner.PRIMARY_CAPACITY_FRACTION),
                    "confidence_level": 0.95,
                    "seed_streams": {**runner.STREAMS, "learner_random_state_base": runner.LEARNER_STREAM_BASE},
                    "wild_bootstrap_draws": 0,
                },
                "inputs": {
                    "runner_module_sha256": "runner-hash",
                    "gate3_protocol_module_sha256": "protocol-hash",
                    "covariates_sha256": "covariate-hash",
                },
                "runtime": {
                    "python": "3.11.18",
                    "numpy": "1.26.4",
                    "pandas": "2.2.3",
                    "scipy": "1.13.1",
                    "scikit_learn": "1.5.2",
                },
                "integrity": {
                    "replicate_units": len(rows),
                    "all_scenario_replicate_units_unique": True,
                    "training_evaluation_customer_ids_disjoint": True,
                    "all_oracle_columns_excluded_from_training": True,
                    "registered_validation_stress_scenarios_generated": False,
                    "blind_gate4_holdout_access": False,
                    "gate2_acceptance_data_access": False,
                    "acceptance_indices_accessed": True,
                    "locked_mechanisms_accessed": False,
                    "wild_bootstrap_draws": 0,
                },
                "replicate_results": rows,
            })
    result = aggregate_shard_reports(
        reports,
        expected_source_commit="synthetic-fixture-commit",
        expected_freeze_manifest_sha256="synthetic-fixture-freeze",
    )
    assert result["integrity"]["replicate_units"] == 9100
    assert result["integrity"]["observed_shards"] == 91
    assert result["gate_results"]["G3-A_coverage"] is True
    assert result["gate_results"]["G3-B_false_action_control"] is True
    assert result["gate_results"]["G3-C_integrity"] is True
    assert result["gate_results"]["inference_robustness_pass"] is True
    assert result["gate_results"]["policy_usefulness_all_four_mechanisms"] is False
    assert result["verdict"] == "CALIBRATED_BUT_NOT_DEMONSTRABLY_USEFUL"
    assert result["gate_results"]["policy_usefulness_positive_mechanism_count"] == 0
    randomized_constant = result["scenario_summaries"]["dev_randomized_constant"]
    assert randomized_constant["selected_policy_counts"]["no_action"] == 1300
    assert randomized_constant["mean_learner_menu_regret_per_eligible"] == pytest.approx(0.05)
    assert randomized_constant["mean_candidate_b_selection_penalty_per_eligible"] == pytest.approx(0.05)
    assert len(randomized_constant["no_action_fraction_exact_95_ci"]) == 2
    utility = result["policy_usefulness"]["dev_randomized_constant"]
    assert utility["holm_adjusted_p_value"] == pytest.approx(1.0)
    assert utility["positive_value_demonstrated"] is False
    assert utility["no_action_fraction"] == pytest.approx(1.0)



def test_runtime_contract_normalizes_linux_kernel_and_threadpool_order():
    from scripts.aggregate_phase3_gate3_acceptance_shards import _runtime_contract

    runtime = {
        "python": "3.11.18",
        "numpy": "1.26.4",
        "pandas": "2.2.3",
        "scipy": "1.13.1",
        "scikit_learn": "1.5.2",
        "platform": "Linux-6.8.0-1024-azure-x86_64-with-glibc2.35",
        "threadpools": [
            {
                "user_api": "openmp",
                "internal_api": "openmp",
                "version": "2021.10.0",
                "architecture": "SkylakeX",
                "num_threads": 1,
                "threading_layer": "gnu",
            },
            {
                "user_api": "blas",
                "internal_api": "openblas",
                "version": "0.3.27",
                "architecture": "Haswell",
                "num_threads": 1,
                "threading_layer": "pthreads",
            },
        ],
    }
    result = _runtime_contract(runtime)
    assert result["platform"] == "Linux-x86_64-with-glibc2.35"
    assert result["blas_openmp"][0][0] == "blas"
    assert result["blas_openmp"][1][0] == "openmp"
