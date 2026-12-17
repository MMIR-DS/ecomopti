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


RUNNER = _load_script("run_phase3_gate2_v2_acceptance.py")
AGGREGATOR = _load_script("aggregate_phase3_gate2_v2_acceptance_shards.py")


def test_acceptance_partition_is_exactly_1850_through_3149():
    ranges = AGGREGATOR.expected_shard_ranges()
    assert len(ranges) == 13
    assert ranges[0] == (1850, 1950)
    assert ranges[-1] == (3050, 3150)
    assert all(stop - start == 100 for start, stop in ranges)
    assert [i for start, stop in ranges for i in range(start, stop)] == list(range(1850, 3150))


def test_acceptance_runner_rejects_selection_and_locked_partition_indices():
    with pytest.raises(ValueError, match="1850-3149 acceptance partition"):
        RUNNER.run_acceptance_study(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=1849,
            replicate_stop=1850,
        )
    with pytest.raises(ValueError, match="1850-3149 acceptance partition"):
        RUNNER.run_acceptance_study(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=3149,
            replicate_stop=3151,
        )


def _synthetic_acceptance_reports():
    scenarios = AGGREGATOR.EXPECTED_SCENARIOS
    policies = ("s", "t", "x", "r", "dr")
    inputs = {"covariates_sha256": "a" * 64, "selected_config_sha256": "b" * 64}
    runtime = {
        "python": "3.11.18",
        "numpy": "1.26.4",
        "pandas": "2.2.3",
        "scipy": "1.13.1",
        "scikit_learn": "1.5.2",
        "platform": "Linux-6.8.0-1073-azure-x86_64-with-glibc2.35",
        "threadpools": [
            {"user_api": "blas", "internal_api": "openblas", "version": "0.3.27", "architecture": "Haswell", "num_threads": 1, "threading_layer": "pthreads"}
        ],
    }
    reports = []
    seed = 0
    for scenario in scenarios:
        exact_null = scenario.endswith("_null")
        for start, stop in AGGREGATOR.expected_shard_ranges():
            rows = []
            for replicate in range(start, stop):
                seed += 1
                rows.append({
                    "scenario_id": scenario,
                    "replicate": replicate,
                    "exact_null": exact_null,
                    "bootstrap_draws": 0,
                    "bootstrap_seed": None,
                    "candidate_policy_selection_performed": True,
                    "evaluation_seed": seed,
                    "training_seed_manifest": {"training_seed": seed + 100000},
                    "validation_generated": False,
                    "locked_test_generated": False,
                    "oracle_training_leakage": False,
                    "training_evaluation_ids_disjoint": True,
                    "candidates": {
                        "candidate_b_conditional_moments": {
                            "joint_covered": True,
                            "false_action": False,
                            "selected_policy": "no_action",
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
                    },
                })
            shard_runtime = {**runtime, "threadpools": [dict(pool) for pool in runtime["threadpools"]]}
            shard_runtime["platform"] = (
                "Linux-6.8.0-1073-azure-x86_64-with-glibc2.35"
                if start % 200 == 50 else
                "Linux-6.8.0-1077-azure-x86_64-with-glibc2.35"
            )
            reports.append({
                "status": "frozen_acceptance_shard_complete",
                "confirmatory": True,
                "decision_grade": False,
                "method_selected": True,
                "candidate_selection_performed": False,
                "frozen_candidate": "candidate_b_conditional_moments",
                "candidate_policy_selection_performed": True,
                "validation_generated": False,
                "locked_test_generated": False,
                "acceptance_indices_accessed": True,
                "locked_mechanisms_accessed": False,
                "oracle_training_leakage": False,
                "source_commit_sha": "c" * 40,
                "inputs": inputs,
                "runtime": shard_runtime,
                "design": {
                    "replicate_indices": [start, stop - 1],
                    "training_replicates_per_mechanism": stop - start,
                    "wild_bootstrap_draws_per_replicate": 0,
                    "outcome_horizon_months": 6,
                    "baseline_risk_design": "generic",
                    "economic_scope": "separate treatment value and treatment cost",
                    "policy_family": list(policies),
                },
                "scenario_summaries": {scenario: {}},
                "integrity": {
                    "replicate_units": len(rows),
                    "all_units_unique": True,
                    "training_evaluation_customers_disjoint": True,
                    "acceptance_indices_accessed": True,
                    "locked_mechanisms_accessed": False,
                    "validation_generated": False,
                    "locked_test_generated": False,
                    "oracle_training_leakage": False,
                },
                "replicate_results": rows,
            })
    return reports


def test_acceptance_aggregator_reconstructs_all_7800_units_and_normalizes_kernel_ids():
    reports = _synthetic_acceptance_reports()
    result = AGGREGATOR.aggregate_shard_reports(
        reports, expected_source_commit="c" * 40
    )
    assert result["status"] == "frozen_acceptance_study_complete"
    assert result["confirmatory"] is True
    assert result["candidate_selection_performed"] is False
    assert result["frozen_candidate"] == "candidate_b_conditional_moments"
    assert result["integrity"]["replicate_units"] == 7800
    assert result["integrity"]["shard_count"] == 78
    assert result["integrity"]["unique_evaluation_seeds"] == 7800
    assert result["integrity"]["unique_training_seeds"] == 7800
    assert result["acceptance_indices_accessed"] is True
    assert result["locked_mechanisms_accessed"] is False
    assert result["eligible_candidates"] == ["candidate_b_conditional_moments"]


def test_acceptance_aggregator_rejects_different_blas_architecture():
    reports = _synthetic_acceptance_reports()
    reports[-1]["runtime"]["threadpools"][0]["architecture"] = "SkylakeX"
    with pytest.raises(AssertionError, match="different reproducibility-relevant runtime environments"):
        AGGREGATOR.aggregate_shard_reports(reports, expected_source_commit="c" * 40)


def test_acceptance_aggregator_rejects_any_locked_mechanism_access():
    reports = _synthetic_acceptance_reports()
    reports[0]["locked_mechanisms_accessed"] = True
    with pytest.raises(AssertionError, match="acceptance partition flag or locked-mechanism boundary failed"):
        AGGREGATOR.aggregate_shard_reports(reports, expected_source_commit="c" * 40)
