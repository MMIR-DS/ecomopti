"""Regression tests for the Gate 3 v0.2 acceptance runner and aggregator."""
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
        tmp_path / "phase3_gate3_acceptance_v0_2_freeze.json",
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
