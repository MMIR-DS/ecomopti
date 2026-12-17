import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


RUNNER = _load_script("run_phase3_gate2_v2_selection_screen.py")
AGGREGATOR = _load_script("aggregate_phase3_gate2_v2_selection_shards.py")


def test_selection_shard_plan_covers_exact_registered_partition():
    ranges = AGGREGATOR.expected_shard_ranges()
    assert len(ranges) == 13
    assert ranges[0] == (550, 650)
    assert ranges[-1] == (1750, 1850)
    assert all(stop - start == 100 for start, stop in ranges)
    assert [value for start, stop in ranges for value in range(start, stop)] == list(range(550, 1850))


def test_selection_runner_rejects_replicates_outside_registered_partition():
    with pytest.raises(ValueError, match="registered 550-1849"):
        RUNNER.run_selection_screen(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=549,
            replicate_stop=550,
        )


def test_selection_runner_rejects_empty_scenario_shard():
    with pytest.raises(ValueError, match="scenario_ids must be non-empty"):
        RUNNER.run_selection_screen(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=550,
            replicate_stop=551,
            scenario_ids=(),
        )


def test_aggregator_rejects_missing_shards():
    with pytest.raises(AssertionError, match="shard coverage incomplete"):
        AGGREGATOR.aggregate_shard_reports([])


def test_aggregator_reconstructs_complete_screen_from_all_78_shards():
    scenarios = AGGREGATOR.EXPECTED_SCENARIOS
    policies = ("s", "t", "x", "r", "dr")
    inputs = {"covariates_sha256": "a" * 64, "selected_config_sha256": "b" * 64}
    runtime = {"python": "3.11.0", "platform": "test"}
    reports = []
    seed = 0
    for scenario in scenarios:
        exact_null = scenario.endswith("_null")
        for start, stop in AGGREGATOR.expected_shard_ranges():
            rows = []
            for replicate in range(start, stop):
                seed += 1
                candidate_result = {
                    "joint_covered": True,
                    "false_action": False,
                    "policies": {
                        policy: {
                            "covered": True,
                            "standard_error": 1.0,
                            "estimate": 1.0,
                            "lower_bound": 0.0,
                        }
                        for policy in policies
                    },
                }
                rows.append({
                    "scenario_id": scenario,
                    "replicate": replicate,
                    "exact_null": exact_null,
                    "bootstrap_draws": 9999,
                    "candidate_policy_selection_performed": True,
                    "evaluation_seed": seed,
                    "bootstrap_seed": seed + 100000,
                    "validation_generated": False,
                    "locked_test_generated": False,
                    "oracle_training_leakage": False,
                    "training_evaluation_ids_disjoint": True,
                    "candidates": {
                        candidate: candidate_result
                        for candidate in AGGREGATOR.CANDIDATES
                    },
                })
            reports.append({
                "status": "development_method_selection_shard_complete",
                "confirmatory": False,
                "decision_grade": False,
                "validation_generated": False,
                "locked_test_generated": False,
                "acceptance_indices_accessed": False,
                "locked_mechanisms_accessed": False,
                "oracle_training_leakage": False,
                "source_commit_sha": "c" * 40,
                "inputs": inputs,
                "runtime": runtime,
                "design": {
                    "replicate_indices": [start, stop - 1],
                    "training_replicates_per_mechanism": stop - start,
                    "wild_bootstrap_draws_per_replicate": 9999,
                    "outcome_horizon_months": 6,
                    "baseline_risk_design": "generic",
                    "economic_scope": "separate treatment value and treatment cost",
                    "policy_family": list(policies),
                },
                "scenario_summaries": {scenario: {}},
                "replicate_results": rows,
            })

    result = AGGREGATOR.aggregate_shard_reports(
        reports, expected_source_commit="c" * 40
    )
    assert result["status"] == "development_method_selection_screen_complete"
    assert result["integrity"]["replicate_units"] == 7800
    assert result["integrity"]["shard_count"] == 78
    assert result["aggregation"]["unique_evaluation_seeds"] == 7800
    assert result["eligible_candidates"] == list(AGGREGATOR.CANDIDATES)


def test_runtime_normalization_ignores_only_ephemeral_azure_kernel_build():
    base = {
        "python": "3.11.18",
        "numpy": "1.26.4",
        "platform": "Linux-6.8.0-1073-azure-x86_64-with-glibc2.35",
        "threadpools": [{"internal_api": "openblas", "version": "0.3.27", "architecture": "Haswell", "num_threads": 1}],
    }
    other_kernel = {**base, "platform": "Linux-6.8.0-1077-azure-x86_64-with-glibc2.35"}
    assert AGGREGATOR._normalized_runtime(base) == AGGREGATOR._normalized_runtime(other_kernel)

    different_libc = {**base, "platform": "Linux-6.8.0-1077-azure-x86_64-with-glibc2.36"}
    assert AGGREGATOR._normalized_runtime(base) != AGGREGATOR._normalized_runtime(different_libc)

    different_blas = {**base, "threadpools": [{"internal_api": "openblas", "version": "0.3.27", "architecture": "SkylakeX", "num_threads": 1}]}
    assert AGGREGATOR._normalized_runtime(base) != AGGREGATOR._normalized_runtime(different_blas)
