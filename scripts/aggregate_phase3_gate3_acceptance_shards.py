"""Validate and aggregate the frozen Gate 3 v0.2.1 Candidate B acceptance shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import beta, t

from ecomopti.phase3.research.abstention_policy_v1 import PRIMARY_CAPACITY_FRACTION
from ecomopti.phase3.research.estimators import SUPPORTED_LEARNERS
from ecomopti.phase3.research.gate3_acceptance_protocol_v0_2 import (
    holm_adjusted_positive_mean_tests,
    maximum_false_actions,
    minimum_coverage_successes,
)
from ecomopti.phase3.research.gate3_protocol_v1 import SCENARIOS
ROOT_SEED = 20261219
REPLICATE_STOP = 1300
LEARNER_STREAM_BASE = 120
STREAMS = {
    "training": 101,
    "calibration": 102,
    "nuisance": 103,
    "moment_model": 104,
    "evaluation": 110,
}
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

SHARD_SIZE = 100
NULL_SCENARIOS = (
    "dev_randomized_null",
    "dev_observed_null",
    "gate3_nonlinear_observed_confounding_exact_null",
)
POSITIVE_SCENARIOS = (
    "dev_randomized_constant",
    "dev_randomized_smooth",
    "dev_observed_constant",
    "dev_observed_smooth",
)
EXPECTED_CANDIDATE = "candidate_b_conditional_moments_frozen_at_gate2_v2"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_shards() -> set[tuple[str, int]]:
    return {
        (scenario, start)
        for scenario in PRIMARY_SCENARIO_IDS
        for start in range(0, REPLICATE_STOP, SHARD_SIZE)
    }


def _runtime_contract(runtime: dict) -> dict:
    platform_value = re.sub(
        r"^(Linux)-\d+(?:\.\d+)*-\d+-azure-",
        r"\1-",
        str(runtime.get("platform", "")),
    )
    pools = [
        (
            pool.get("user_api"),
            pool.get("internal_api"),
            pool.get("version"),
            pool.get("architecture"),
            pool.get("num_threads"),
            pool.get("threading_layer"),
        )
        for pool in runtime.get("threadpools", [])
    ]
    pools.sort(
        key=lambda item: tuple("" if value is None else str(value) for value in item)
    )
    return {
        **{
            key: runtime.get(key)
            for key in ("python", "numpy", "pandas", "scipy", "scikit_learn")
        },
        "platform": platform_value,
        "blas_openmp": pools,
    }


def _validate_row(row: dict, scenario_id: str, scenario_index: int) -> dict:
    replicate = int(row["replicate"])
    scenario = next(item for item in SCENARIOS if item.scenario_id == scenario_id)
    exact_null = scenario.effect_regime == "exact_null"
    if row.get("scenario_id") != scenario_id:
        raise AssertionError("replicate scenario ID differs from its shard")
    if bool(row.get("exact_null")) != exact_null:
        raise AssertionError("replicate exact-null flag differs from the registered scenario")
    if row.get("training_evaluation_ids_disjoint") is not True:
        raise AssertionError("training/evaluation customer IDs are not disjoint")
    if row.get("oracle_training_leakage") is not False:
        raise AssertionError("oracle leakage detected or not explicitly ruled out")
    if row.get("blind_gate4_holdout_access") is not False:
        raise AssertionError("Gate 4 blind-holdout boundary was crossed or not recorded")
    if row.get("wild_bootstrap_draws") != 0:
        raise AssertionError("wild bootstrap was unexpectedly used")
    if bool(row.get("false_action")) != bool(exact_null and row.get("selected_policy") != "no_action"):
        raise AssertionError("false-action indicator is inconsistent with exact-null selection")
    if row.get("selected_policy") not in (*SUPPORTED_LEARNERS, "no_action"):
        raise AssertionError("selected policy is outside the frozen policy family")
    policies = row.get("policies", {})
    if set(policies) != set(SUPPORTED_LEARNERS):
        raise AssertionError("replicate does not contain exactly the five frozen policy learners")
    selected_value = float(row["selected_policy_true_value_per_eligible"])
    if not np.isfinite(selected_value):
        raise AssertionError("selected policy true value is not finite")
    if row["selected_policy"] == "no_action" and selected_value != 0.0:
        raise AssertionError("no-action value must be exactly zero")
    if not isinstance(row.get("joint_covered"), bool):
        raise AssertionError("joint coverage result is missing or malformed")
    oracle_value = float(row["oracle_policy_true_value_per_eligible"])
    best_learner_value = float(row["best_learner_policy_true_value_per_eligible"])
    menu_regret = float(row["learner_menu_regret_per_eligible"])
    selection_penalty = float(row["candidate_b_selection_penalty_per_eligible"])
    total_regret = float(row["regret_vs_oracle_per_eligible"])
    if not all(np.isfinite(value) for value in (
        oracle_value, best_learner_value, menu_regret, selection_penalty, total_regret
    )):
        raise AssertionError("policy regret decomposition contains non-finite values")
    if not np.isclose(total_regret, menu_regret + selection_penalty, rtol=0.0, atol=1e-10):
        raise AssertionError("learner-menu regret and Candidate B selection penalty do not sum to total regret")

    seed_manifest = row["training_seed_manifest"]
    for stream_name in ("training", "calibration", "nuisance", "moment_model"):
        expected = derive_gate3_acceptance_seed(
            scenario_index, replicate, STREAMS[stream_name]
        )
        if int(seed_manifest[stream_name]) != expected:
            raise AssertionError(f"{stream_name} seed does not match the registered namespace")
    for learner_index, learner in enumerate(SUPPORTED_LEARNERS):
        expected = derive_gate3_acceptance_seed(
            scenario_index, replicate, LEARNER_STREAM_BASE + learner_index
        )
        if int(seed_manifest["learner_random_states"][learner]) != expected:
            raise AssertionError(f"{learner} learner seed does not match the registered namespace")
    expected_eval = derive_gate3_acceptance_seed(
        scenario_index, replicate, STREAMS["evaluation"]
    )
    if int(row["evaluation_seed"]) != expected_eval:
        raise AssertionError("evaluation seed does not match the registered namespace")
    return {
        "scenario_id": scenario_id,
        "replicate": replicate,
        "training_seed_manifest": seed_manifest,
        "evaluation_seed": int(row["evaluation_seed"]),
    }


def _continuous_summary(values) -> dict:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("continuous Monte Carlo values must be non-empty and finite")
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    mcse = sd / np.sqrt(array.size)
    critical = float(t.ppf(0.975, array.size - 1)) if array.size > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "monte_carlo_standard_error": float(mcse),
        "two_sided_95_mc_lower": float(mean - critical * mcse),
        "two_sided_95_mc_upper": float(mean + critical * mcse),
    }


def _exact_binomial_interval(events: int, n: int) -> tuple[float, float]:
    if not 0 <= events <= n or n <= 0:
        raise ValueError("binomial event count must lie within a positive sample size")
    lower = 0.0 if events == 0 else float(beta.ppf(0.025, events, n - events + 1))
    upper = 1.0 if events == n else float(beta.ppf(0.975, events + 1, n - events))
    return lower, upper


def _scenario_summary(rows: list[dict], scenario_id: str) -> dict:
    n = len(rows)
    coverage_count = sum(bool(row["joint_covered"]) for row in rows)
    coverage_alpha = 0.05 / len(PRIMARY_SCENARIO_IDS)
    coverage_lower = (
        0.0 if coverage_count == 0
        else float(beta.ppf(coverage_alpha, coverage_count, n - coverage_count + 1))
    )
    coverage_threshold, _ = minimum_coverage_successes(
        n, family_size=len(PRIMARY_SCENARIO_IDS)
    )
    exact_null = scenario_id in NULL_SCENARIOS
    false_count = sum(bool(row["false_action"]) for row in rows) if exact_null else None
    if exact_null:
        false_alpha = 0.05 / len(NULL_SCENARIOS)
        false_upper = (
            1.0 if false_count == n
            else float(beta.ppf(1.0 - false_alpha, false_count + 1, n - false_count))
        )
        false_threshold, _ = maximum_false_actions(n, family_size=len(NULL_SCENARIOS))
        false_pass = false_count <= false_threshold
    else:
        false_upper = None
        false_threshold = None
        false_pass = None

    value_stats = _continuous_summary([
        row["selected_policy_true_value_per_eligible"] for row in rows
    ])
    oracle_stats = _continuous_summary([
        row["oracle_policy_true_value_per_eligible"] for row in rows
    ])
    best_learner_stats = _continuous_summary([
        row["best_learner_policy_true_value_per_eligible"] for row in rows
    ])
    regret_stats = _continuous_summary([
        row["regret_vs_oracle_per_eligible"] for row in rows
    ])
    menu_regret_stats = _continuous_summary([
        row["learner_menu_regret_per_eligible"] for row in rows
    ])
    selection_penalty_stats = _continuous_summary([
        row["candidate_b_selection_penalty_per_eligible"] for row in rows
    ])
    selected_fraction_stats = _continuous_summary([
        row["selected_fraction"] for row in rows
    ])
    harmful_fraction_stats = _continuous_summary([
        row["harmful_treatment_fraction_selected"] for row in rows
    ])
    selected_policy_counts = {
        policy: sum(row["selected_policy"] == policy for row in rows)
        for policy in (*SUPPORTED_LEARNERS, "no_action")
    }
    no_action_count = selected_policy_counts["no_action"]
    no_action_lower, no_action_upper = _exact_binomial_interval(no_action_count, n)

    return {
        "replicates": n,
        "joint_coverage_count": int(coverage_count),
        "joint_coverage_rate": float(coverage_count / n),
        "joint_coverage_cp_lower_familywise": coverage_lower,
        "coverage_success_threshold": int(coverage_threshold),
        "coverage_pass": bool(coverage_count >= coverage_threshold),
        "exact_null": exact_null,
        "false_action_count": None if false_count is None else int(false_count),
        "false_action_rate": None if false_count is None else float(false_count / n),
        "false_action_cp_upper_familywise": false_upper,
        "false_action_count_maximum": false_threshold,
        "false_action_pass": false_pass,
        "mean_selected_policy_value_per_eligible": value_stats["mean"],
        "selected_policy_value_sd": value_stats["sd"],
        "selected_policy_value_mcse": value_stats["monte_carlo_standard_error"],
        "selected_policy_value_two_sided_95_mc_interval": [
            value_stats["two_sided_95_mc_lower"],
            value_stats["two_sided_95_mc_upper"],
        ],
        "selected_policy_value_one_sided_95_mc_lower": (
            value_stats["mean"]
            - float(t.ppf(0.95, n - 1)) * value_stats["monte_carlo_standard_error"]
        ),
        "mean_oracle_policy_value_per_eligible": oracle_stats["mean"],
        "oracle_policy_value_mc_summary": oracle_stats,
        "mean_best_learner_policy_true_value_per_eligible": best_learner_stats["mean"],
        "best_learner_policy_value_mc_summary": best_learner_stats,
        "mean_regret_vs_oracle_per_eligible": regret_stats["mean"],
        "regret_vs_oracle_mc_summary": regret_stats,
        "mean_learner_menu_regret_per_eligible": menu_regret_stats["mean"],
        "learner_menu_regret_mc_summary": menu_regret_stats,
        "mean_candidate_b_selection_penalty_per_eligible": selection_penalty_stats["mean"],
        "candidate_b_selection_penalty_mc_summary": selection_penalty_stats,
        "selected_policy_counts": selected_policy_counts,
        "selected_policy_selection_fractions": {
            policy: float(count / n) for policy, count in selected_policy_counts.items()
        },
        "mean_selected_fraction": selected_fraction_stats["mean"],
        "selected_fraction_mc_summary": selected_fraction_stats,
        "no_action_count": int(no_action_count),
        "no_action_fraction": float(no_action_count / n),
        "no_action_fraction_exact_95_ci": [no_action_lower, no_action_upper],
        "mean_harmful_treatment_fraction_selected": harmful_fraction_stats["mean"],
        "harmful_treatment_fraction_mc_summary": harmful_fraction_stats,
    }


def aggregate_shard_reports(
    reports: list[dict],
    *,
    expected_source_commit: str | None = None,
    expected_freeze_manifest_sha256: str | None = None,
) -> dict:
    expected = expected_shards()
    observed: set[tuple[str, int]] = set()
    rows_by_scenario = {scenario: [] for scenario in PRIMARY_SCENARIO_IDS}
    reference = None
    runner_hashes: set[str] = set()
    freeze_hashes: set[str] = set()
    seed_sets = {
        name: set()
        for name in (*STREAMS.keys(), *(f"learner_{name}" for name in SUPPORTED_LEARNERS))
    }

    for report in reports:
        if report.get("protocol") != "phase3_gate3_candidate_b_acceptance_v0_2_1":
            raise AssertionError("shard protocol identifier mismatch")
        if report.get("protocol_version") != "0.2.1":
            raise AssertionError("shard protocol version mismatch")
        if report.get("status") != "frozen_acceptance_shard_complete":
            raise AssertionError("shard is not marked complete")
        if report.get("confirmatory") is not True or report.get("decision_grade") is not False:
            raise AssertionError("shard evidence class is invalid")
        if report.get("candidate") != EXPECTED_CANDIDATE:
            raise AssertionError("shard Candidate B identity mismatch")
        if report.get("candidate_selection_performed") is not False:
            raise AssertionError("candidate selection was performed")
        if report.get("hyperparameter_tuning_performed") is not False:
            raise AssertionError("hyperparameter tuning was performed")
        if report.get("gate2_acceptance_data_access") is not False:
            raise AssertionError("Gate 2 acceptance data were accessed")
        if report.get("acceptance_indices_accessed") is not True:
            raise AssertionError("acceptance partition was not explicitly recorded")
        if report.get("locked_mechanisms_accessed") is not False:
            raise AssertionError("formerly locked mechanisms were accessed")
        if report.get("blind_gate4_holdout_access") is not False:
            raise AssertionError("Gate 4 holdout boundary was crossed")
        if report.get("real_customer_targeting_authorized") is not False:
            raise AssertionError("real-customer targeting authorization must remain false")
        if expected_source_commit and report.get("source_commit_sha") != expected_source_commit:
            raise AssertionError("shard source commit differs from expected commit")
        if expected_freeze_manifest_sha256 and report.get("freeze_manifest_sha256") != expected_freeze_manifest_sha256:
            raise AssertionError("shard freeze-manifest hash differs from expected hash")

        scenario_ids = report["design"]["scenario_ids"]
        if len(scenario_ids) != 1 or scenario_ids[0] not in PRIMARY_SCENARIO_IDS:
            raise AssertionError("shard must contain exactly one registered primary scenario")
        scenario_id = scenario_ids[0]
        design = report["design"]
        expected_design = {
            "root_seed": ROOT_SEED,
            "replicates_per_scenario": REPLICATE_STOP,
            "shard_size": SHARD_SIZE,
            "policy_family": list(SUPPORTED_LEARNERS),
            "outcome_horizon_months": 6,
            "baseline_risk_design": "generic",
            "treatment_value": 100.0,
            "treatment_cost": 2.0,
            "capacity_fraction": float(PRIMARY_CAPACITY_FRACTION),
            "confidence_level": 0.95,
            "seed_streams": {**STREAMS, "learner_random_state_base": LEARNER_STREAM_BASE},
            "wild_bootstrap_draws": 0,
        }
        design_mismatches = {
            key: {"expected": value, "actual": design.get(key)}
            for key, value in expected_design.items()
            if design.get(key) != value
        }
        if design_mismatches:
            raise AssertionError(f"shard design differs from the frozen Gate 3 contract: {design_mismatches}")
        if report.get("method_selected") is not True:
            raise AssertionError("frozen Candidate B method was not recorded")
        if report.get("frozen_candidate") != "candidate_b_conditional_moments":
            raise AssertionError("frozen Candidate B identifier mismatch")
        if report.get("exposed_former_locked_scenarios_used_as_stress_only") is not False:
            raise AssertionError("formerly locked stress scenarios must not be generated in primary acceptance")
        start, last = report["design"]["replicate_indices"]
        stop = last + 1
        if start % SHARD_SIZE != 0 or stop != min(start + SHARD_SIZE, REPLICATE_STOP):
            raise AssertionError("shard replicate interval is not a registered 100-replicate slice")
        key = (scenario_id, int(start))
        if key in observed:
            raise AssertionError("duplicate scenario/shard interval")
        observed.add(key)
        if report["design"]["root_seed"] != ROOT_SEED:
            raise AssertionError("Gate 3 acceptance root seed mismatch")
        if report["design"]["replicates_per_scenario"] != REPLICATE_STOP:
            raise AssertionError("replicate plan mismatch")
        if report["integrity"]["blind_gate4_holdout_access"] is not False:
            raise AssertionError("integrity report indicates Gate 4 access")
        if report["integrity"]["gate2_acceptance_data_access"] is not False:
            raise AssertionError("integrity report indicates Gate 2 acceptance access")
        if report["integrity"]["acceptance_indices_accessed"] is not True:
            raise AssertionError("integrity report omits acceptance partition access")
        if report["integrity"]["locked_mechanisms_accessed"] is not False:
            raise AssertionError("integrity report indicates formerly locked mechanism access")
        if report["integrity"]["wild_bootstrap_draws"] != 0:
            raise AssertionError("wild bootstrap draws must be zero")
        if report["integrity"].get("replicate_units") != len(report.get("replicate_results", [])):
            raise AssertionError("shard integrity replicate count does not match rows")
        if report["integrity"].get("all_scenario_replicate_units_unique") is not True:
            raise AssertionError("shard reports duplicate scenario/replicate units")
        if report["integrity"].get("training_evaluation_customer_ids_disjoint") is not True:
            raise AssertionError("shard integrity does not confirm train/evaluation disjointness")
        if report["integrity"].get("all_oracle_columns_excluded_from_training") is not True:
            raise AssertionError("shard integrity does not confirm oracle-column exclusion")
        if report["integrity"].get("registered_validation_stress_scenarios_generated") is not False:
            raise AssertionError("primary acceptance shard generated validation stress data")

        inputs = report["inputs"]
        runtime = _runtime_contract(report["runtime"])
        runner_hashes.add(inputs["runner_module_sha256"])
        freeze_hashes.add(report["freeze_manifest_sha256"])
        if reference is None:
            reference = {
                "source_commit_sha": report.get("source_commit_sha"),
                "inputs": inputs,
                "runtime": runtime,
                "freeze_manifest_sha256": report.get("freeze_manifest_sha256"),
            }
        else:
            if report.get("source_commit_sha") != reference["source_commit_sha"]:
                raise AssertionError("shards use different source commits")
            if inputs != reference["inputs"]:
                raise AssertionError("shards use different frozen input/source hashes")
            if runtime != reference["runtime"]:
                raise AssertionError("shards use different reproducibility-relevant runtimes")
            if report.get("freeze_manifest_sha256") != reference["freeze_manifest_sha256"]:
                raise AssertionError("shards use different freeze manifests")

        shard_rows = report.get("replicate_results", [])
        if len(shard_rows) != stop - start:
            raise AssertionError("shard row count does not match declared replicate interval")
        for row in shard_rows:
            if not start <= int(row["replicate"]) < stop:
                raise AssertionError("replicate falls outside declared shard interval")
            seed_info = _validate_row(row, scenario_id, list(
                item.scenario_id for item in SCENARIOS
            ).index(scenario_id))
            rows_by_scenario[scenario_id].append(row)
            manifest = seed_info["training_seed_manifest"]
            for stream_name in ("training", "calibration", "nuisance", "moment_model"):
                seed_sets[stream_name].add(int(manifest[stream_name]))
            for learner in SUPPORTED_LEARNERS:
                seed_sets[f"learner_{learner}"].add(int(manifest["learner_random_states"][learner]))
            seed_sets["evaluation"].add(seed_info["evaluation_seed"])

    if observed != expected:
        raise AssertionError(
            f"acceptance shard set incomplete; missing={sorted(expected - observed)[:5]}, "
            f"extra={sorted(observed - expected)[:5]}"
        )

    all_rows = []
    scenario_summaries = {}
    for scenario_id in PRIMARY_SCENARIO_IDS:
        rows = sorted(rows_by_scenario[scenario_id], key=lambda row: row["replicate"])
        expected_replicates = set(range(REPLICATE_STOP))
        actual_replicates = [int(row["replicate"]) for row in rows]
        if len(rows) != REPLICATE_STOP or set(actual_replicates) != expected_replicates:
            raise AssertionError(f"{scenario_id} does not contain exactly 1,300 unique replicates")
        if len(actual_replicates) != len(set(actual_replicates)):
            raise AssertionError(f"{scenario_id} contains duplicate replicate indices")
        scenario_summaries[scenario_id] = _scenario_summary(rows, scenario_id)
        all_rows.extend(rows)

    expected_units = len(PRIMARY_SCENARIO_IDS) * REPLICATE_STOP
    if len(all_rows) != expected_units:
        raise AssertionError("aggregate does not contain exactly 9,100 units")
    for namespace, values in seed_sets.items():
        if len(values) != expected_units:
            raise AssertionError(f"seed namespace {namespace} is not globally unique across 9,100 units")

    coverage_pass = all(scenario_summaries[name]["coverage_pass"] for name in PRIMARY_SCENARIO_IDS)
    false_action_pass = all(scenario_summaries[name]["false_action_pass"] for name in NULL_SCENARIOS)
    integrity_pass = (
        len(observed) == 91
        and len(all_rows) == expected_units
        and all(len(values) == expected_units for values in seed_sets.values())
        and len(runner_hashes) == 1
        and len(freeze_hashes) == 1
        and all(
            row["training_evaluation_ids_disjoint"]
            and not row["oracle_training_leakage"]
            and not row["blind_gate4_holdout_access"]
            and row["wild_bootstrap_draws"] == 0
            for row in all_rows
        )
    )
    utility_samples = [
        [row["selected_policy_true_value_per_eligible"] for row in rows_by_scenario[name]]
        for name in POSITIVE_SCENARIOS
    ]
    utility_tests = holm_adjusted_positive_mean_tests(utility_samples, family_alpha=0.05)
    usefulness = {}
    for scenario_id, test in zip(POSITIVE_SCENARIOS, utility_tests):
        rows = rows_by_scenario[scenario_id]
        n = len(rows)
        lower = float(test["mean"]) - float(t.ppf(0.95, n - 1)) * float(
            test["monte_carlo_standard_error"]
        )
        selected_fraction_stats = _continuous_summary([
            row["selected_fraction"] for row in rows
        ])
        harmful_fraction_stats = _continuous_summary([
            row["harmful_treatment_fraction_selected"] for row in rows
        ])
        regret_stats = _continuous_summary([
            row["regret_vs_oracle_per_eligible"] for row in rows
        ])
        menu_regret_stats = _continuous_summary([
            row["learner_menu_regret_per_eligible"] for row in rows
        ])
        selection_penalty_stats = _continuous_summary([
            row["candidate_b_selection_penalty_per_eligible"] for row in rows
        ])
        no_action_count = sum(row["selected_policy"] == "no_action" for row in rows)
        no_action_lower, no_action_upper = _exact_binomial_interval(no_action_count, n)
        selected_policy_counts = {
            policy: sum(row["selected_policy"] == policy for row in rows)
            for policy in (*SUPPORTED_LEARNERS, "no_action")
        }
        usefulness[scenario_id] = {
            **test,
            "one_sided_95_mc_lower": lower,
            "selected_policy_value_two_sided_95_mc_interval": [
                float(test["mean"]) - float(t.ppf(0.975, n - 1)) * float(test["monte_carlo_standard_error"]),
                float(test["mean"]) + float(t.ppf(0.975, n - 1)) * float(test["monte_carlo_standard_error"]),
            ],
            "selected_policy_counts": selected_policy_counts,
            "selected_fraction_mc_summary": selected_fraction_stats,
            "no_action_count": int(no_action_count),
            "no_action_fraction": float(no_action_count / n),
            "no_action_fraction_exact_95_ci": [no_action_lower, no_action_upper],
            "harmful_treatment_fraction_mc_summary": harmful_fraction_stats,
            "regret_vs_oracle_mc_summary": regret_stats,
            "learner_menu_regret_mc_summary": menu_regret_stats,
            "candidate_b_selection_penalty_mc_summary": selection_penalty_stats,
        }

    inference_pass = bool(coverage_pass and false_action_pass and integrity_pass)
    usefulness_positive_count = sum(
        bool(item["positive_value_demonstrated"]) for item in usefulness.values()
    )
    all_usefulness = usefulness_positive_count == len(POSITIVE_SCENARIOS)
    if not inference_pass:
        verdict = "NO_GO_INFERENCE_ROBUSTNESS_NOT_VALIDATED"
    elif usefulness_positive_count == 0:
        verdict = "CALIBRATED_BUT_NOT_DEMONSTRABLY_USEFUL"
    elif all_usefulness:
        verdict = "INFERENCE_ROBUSTNESS_PASS_AND_SYNTHETIC_USEFULNESS_DEMONSTRATED"
    else:
        verdict = "CALIBRATED_WITH_PARTIAL_SYNTHETIC_USEFULNESS_EVIDENCE"

    result = {
        "protocol": "phase3_gate3_candidate_b_acceptance_v0_2_1",
        "protocol_version": "0.2.1",
        "status": "gate3_acceptance_study_complete",
        "confirmatory": True,
        "decision_grade": False,
        "candidate": EXPECTED_CANDIDATE,
        "source_commit_sha": reference["source_commit_sha"],
        "freeze_manifest_sha256": reference["freeze_manifest_sha256"],
        "inputs": reference["inputs"],
        "runtime": reference["runtime"],
        "design": {
            "root_seed": ROOT_SEED,
            "primary_scenario_ids": list(PRIMARY_SCENARIO_IDS),
            "null_scenario_ids": list(NULL_SCENARIOS),
            "positive_effect_scenario_ids": list(POSITIVE_SCENARIOS),
            "replicates_per_scenario": REPLICATE_STOP,
            "total_primary_units": expected_units,
            "shard_size": SHARD_SIZE,
            "expected_shards": len(expected),
            "policy_family": list(SUPPORTED_LEARNERS),
            "confidence_level": 0.95,
            "coverage_family_alpha": 0.05,
            "false_action_family_alpha": 0.05,
            "usefulness_family_alpha": 0.05,
        },
        "scenario_summaries": scenario_summaries,
        "policy_usefulness": usefulness,
        "gate_results": {
            "G3-A_coverage": bool(coverage_pass),
            "G3-B_false_action_control": bool(false_action_pass),
            "G3-C_integrity": bool(integrity_pass),
            "inference_robustness_pass": inference_pass,
            "policy_usefulness_all_four_mechanisms": bool(all_usefulness),
            "policy_usefulness_positive_mechanism_count": int(usefulness_positive_count),
        },
        "verdict": verdict,
        "integrity": {
            "replicate_units": len(all_rows),
            "expected_replicate_units": expected_units,
            "all_expected_shards_present": len(observed) == len(expected),
            "observed_shards": len(observed),
            "unique_units": len({(row["scenario_id"], row["replicate"]) for row in all_rows}),
            "seed_namespace_unique_counts": {name: len(values) for name, values in seed_sets.items()},
            "all_training_evaluation_ids_disjoint": all(row["training_evaluation_ids_disjoint"] for row in all_rows),
            "oracle_training_leakage": any(row["oracle_training_leakage"] for row in all_rows),
            "gate2_acceptance_data_access": False,
            "blind_gate4_holdout_access": False,
            "locked_mechanisms_accessed": False,
            "wild_bootstrap_draws": 0,
            "real_customer_targeting_authorized": False,
        },
        "interpretation": [
            "All conclusions are conditional on the fixed Phase 1 covariate population, Gate 2 split, frozen Candidate B implementation, and registered synthetic mechanisms.",
            "A Gate 3 statistical pass does not establish real-customer causal identification, ROI, or production readiness.",
            "Policy usefulness is reported separately from inference robustness; failure to demonstrate positive value is not hidden by coverage.",
            "The four formerly locked mechanisms and all other stress-only scenarios remain outside this acceptance study; Gate 4 remains untouched.",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-commit", default=None)
    parser.add_argument("--expected-freeze-manifest-sha256", default=None)
    args = parser.parse_args()
    shard_paths = sorted(args.shards_dir.rglob("report.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in shard_paths]
    aggregate = aggregate_shard_reports(
        reports,
        expected_source_commit=args.expected_source_commit,
        expected_freeze_manifest_sha256=args.expected_freeze_manifest_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": aggregate["status"],
        "source_commit_sha": aggregate["source_commit_sha"],
        "verdict": aggregate["verdict"],
        "gate_results": aggregate["gate_results"],
        "integrity": aggregate["integrity"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
