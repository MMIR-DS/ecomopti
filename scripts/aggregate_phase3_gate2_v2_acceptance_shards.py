"""Aggregate deterministic Gate 2 v2 frozen Candidate B acceptance shards."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from run_phase3_gate2_v2_acceptance import (
    CANDIDATES,
    N_REPLICATES,
    TRAINING_REPLICATE_START,
    TRAINING_REPLICATE_STOP,
    _summarize_mechanism,
)

EXPECTED_SCENARIOS = (
    "dev_randomized_null",
    "dev_randomized_constant",
    "dev_randomized_smooth",
    "dev_observed_null",
    "dev_observed_constant",
    "dev_observed_smooth",
)
SHARD_SIZE = 100


def _normalized_runtime(runtime: dict) -> dict:
    """Normalize ephemeral Azure kernel build IDs, retaining reproducibility-relevant runtime fields."""
    normalized = dict(runtime)
    platform_value = normalized.get("platform")
    if isinstance(platform_value, str):
        normalized["platform"] = re.sub(
            r"^(Linux)-\d+(?:\.\d+)*-\d+-azure-", r"\1-", platform_value
        )
    return normalized


def expected_shard_ranges() -> tuple[tuple[int, int], ...]:
    return tuple(
        (start, min(start + SHARD_SIZE, TRAINING_REPLICATE_STOP))
        for start in range(TRAINING_REPLICATE_START, TRAINING_REPLICATE_STOP, SHARD_SIZE)
    )


def aggregate_shard_reports(
    shard_reports: list[dict], *, expected_source_commit: str | None = None
) -> dict:
    """Validate and aggregate all 78 immutable acceptance scenario/replicate shard reports."""
    expected_shards = {
        (scenario, start, stop)
        for scenario in EXPECTED_SCENARIOS
        for start, stop in expected_shard_ranges()
    }
    observed_shards = set()
    rows_by_scenario = {scenario: [] for scenario in EXPECTED_SCENARIOS}
    reference = None

    for report in shard_reports:
        if report.get("status") != "frozen_acceptance_shard_complete":
            raise AssertionError("unexpected or incomplete acceptance shard status")
        if not report.get("confirmatory") or report.get("decision_grade"):
            raise AssertionError("acceptance shard must be confirmatory and not decision-grade")
        if report.get("validation_generated") or report.get("locked_test_generated"):
            raise AssertionError("a shard accessed a forbidden validation/locked partition")
        if not report.get("acceptance_indices_accessed") or report.get("locked_mechanisms_accessed"):
            raise AssertionError("acceptance partition flag or locked-mechanism boundary failed")
        if report.get("oracle_training_leakage"):
            raise AssertionError("oracle training leakage was reported")
        if report.get("method_selected") is not True or report.get("frozen_candidate") != "candidate_b_conditional_moments":
            raise AssertionError("acceptance shard does not identify the frozen Candidate B method")
        if report.get("candidate_selection_performed") is not False:
            raise AssertionError("acceptance shard must not perform candidate-method selection")
        if expected_source_commit and report.get("source_commit_sha") != expected_source_commit:
            raise AssertionError("shard source commit does not match workflow commit")

        scenario_ids = tuple(report.get("scenario_summaries", {}))
        if len(scenario_ids) != 1 or scenario_ids[0] not in EXPECTED_SCENARIOS:
            raise AssertionError("each shard must contain exactly one registered scenario")
        scenario = scenario_ids[0]
        start, last = report["design"]["replicate_indices"]
        stop = int(last) + 1
        shard_key = (scenario, int(start), stop)
        if shard_key not in expected_shards or shard_key in observed_shards:
            raise AssertionError(f"unexpected or duplicate shard: {shard_key}")
        observed_shards.add(shard_key)

        if report["design"]["training_replicates_per_mechanism"] != stop - start:
            raise AssertionError("acceptance shard replicate count does not match its range")
        if report["design"]["wild_bootstrap_draws_per_replicate"] != 0:
            raise AssertionError("Candidate B acceptance must not execute a wild bootstrap")
        if report["design"]["outcome_horizon_months"] != 6:
            raise AssertionError("shard outcome horizon differs from the frozen six-month target")
        if report["design"]["baseline_risk_design"] != "generic":
            raise AssertionError("shard baseline-risk design differs from Gate 0")
        if report["design"]["economic_scope"] != "separate treatment value and treatment cost":
            raise AssertionError("shard economic scope differs from Gate 0")
        if report["design"]["policy_family"] != ["s", "t", "x", "r", "dr"]:
            raise AssertionError("shard policy family differs from the registered five-policy family")

        if reference is None:
            reference = report
        else:
            if report.get("source_commit_sha") != reference.get("source_commit_sha"):
                raise AssertionError("shards have different source commits")
            if report.get("inputs") != reference.get("inputs"):
                raise AssertionError("shards have different input/configuration hashes")
            if _normalized_runtime(report.get("runtime", {})) != _normalized_runtime(reference.get("runtime", {})):
                raise AssertionError("shards have different reproducibility-relevant runtime environments")

        shard_rows = report.get("replicate_results", [])
        shard_integrity = report.get("integrity", {})
        if shard_integrity.get("replicate_units") != len(shard_rows):
            raise AssertionError("shard integrity replicate count does not match its rows")
        if not shard_integrity.get("all_units_unique"):
            raise AssertionError("shard reports duplicate mechanism/replicate units")
        if not shard_integrity.get("training_evaluation_customers_disjoint"):
            raise AssertionError("shard training/evaluation customer disjointness flag failed")
        if not shard_integrity.get("acceptance_indices_accessed") or shard_integrity.get("locked_mechanisms_accessed"):
            raise AssertionError("shard integrity acceptance/locked boundary flags failed")
        if shard_integrity.get("validation_generated") or shard_integrity.get("locked_test_generated"):
            raise AssertionError("shard integrity validation/locked data flags failed")
        if shard_integrity.get("oracle_training_leakage"):
            raise AssertionError("shard integrity reports oracle training leakage")
        if len(shard_rows) != stop - start:
            raise AssertionError("acceptance shard row count does not match its declared replicate range")
        for row in shard_rows:
            if row.get("scenario_id") != scenario or not start <= row.get("replicate", -1) < stop:
                raise AssertionError("replicate row falls outside its declared shard")
            if row.get("bootstrap_draws") != 0 or row.get("bootstrap_seed") is not None:
                raise AssertionError("Candidate B acceptance row unexpectedly executed or seeded a bootstrap")
            if not row.get("candidate_policy_selection_performed"):
                raise AssertionError("frozen Candidate B policy selection was not performed")
            if set(row.get("candidates", {})) != set(CANDIDATES):
                raise AssertionError("acceptance row must contain only the frozen Candidate B method")
            if row.get("validation_generated") or row.get("locked_test_generated"):
                raise AssertionError("replicate row crossed the development-only boundary")
            if row.get("oracle_training_leakage") or not row.get("training_evaluation_ids_disjoint"):
                raise AssertionError("replicate row failed an integrity flag")
        rows_by_scenario[scenario].extend(shard_rows)

    if observed_shards != expected_shards:
        missing = sorted(expected_shards - observed_shards)
        extra = sorted(observed_shards - expected_shards)
        raise AssertionError(f"shard coverage incomplete; missing={missing[:5]}, extra={extra[:5]}")

    replicate_results = []
    scenario_summaries = {}
    evaluation_seeds = []
    training_seeds = []
    for scenario in EXPECTED_SCENARIOS:
        rows = sorted(rows_by_scenario[scenario], key=lambda row: row["replicate"])
        expected_replicates = set(range(TRAINING_REPLICATE_START, TRAINING_REPLICATE_STOP))
        actual_replicates = {row["replicate"] for row in rows}
        if len(rows) != N_REPLICATES or actual_replicates != expected_replicates:
            raise AssertionError(f"{scenario} does not contain exactly the registered 1,300 replicates")
        if len({row["replicate"] for row in rows}) != len(rows):
            raise AssertionError(f"duplicate replicate in {scenario}")
        exact_null_values = {bool(row["exact_null"]) for row in rows}
        if len(exact_null_values) != 1:
            raise AssertionError(f"inconsistent exact-null flag in {scenario}")
        scenario_summaries[scenario] = _summarize_mechanism(
            rows, scenario, exact_null_values.pop()
        )
        replicate_results.extend(rows)
        evaluation_seeds.extend(row["evaluation_seed"] for row in rows)
        training_seeds.extend(row["training_seed_manifest"]["training_seed"] for row in rows)

    expected_units = len(EXPECTED_SCENARIOS) * N_REPLICATES
    if len(replicate_results) != expected_units:
        raise AssertionError("aggregated replicate count is not 7,800")
    if len(set(evaluation_seeds)) != expected_units:
        raise AssertionError("evaluation seeds are not unique across all shards")
    if len(set(training_seeds)) != expected_units:
        raise AssertionError("training seeds are not unique across all acceptance shards")

    candidate_screen_summary = {}
    for candidate in CANDIDATES:
        coverage_pass = all(
            scenario_summaries[scenario]["candidates"][candidate]["joint_coverage_pass"]
            for scenario in EXPECTED_SCENARIOS
        )
        false_action_pass = all(
            scenario_summaries[scenario]["candidates"][candidate]["exact_null_false_action_pass"]
            for scenario in EXPECTED_SCENARIOS
            if scenario_summaries[scenario]["exact_null"]
        )
        candidate_screen_summary[candidate] = {
            "coverage_pass_all_six_mechanisms": bool(coverage_pass),
            "false_action_pass_both_null_mechanisms": bool(false_action_pass),
            "eligible_to_advance": bool(coverage_pass and false_action_pass),
        }

    first = dict(reference)
    design = dict(first["design"])
    design.update({
        "training_replicates_per_mechanism": N_REPLICATES,
        "replicate_indices": [TRAINING_REPLICATE_START, TRAINING_REPLICATE_STOP - 1],
        "total_mechanism_replicate_units": expected_units,
        "development_scenario_ids": list(EXPECTED_SCENARIOS),
    })
    integrity = {
        "replicate_units": len(replicate_results),
        "expected_replicate_units": expected_units,
        "all_units_unique": len({
            (row["scenario_id"], row["replicate"]) for row in replicate_results
        }) == expected_units,
        "training_evaluation_customers_disjoint": all(
            row["training_evaluation_ids_disjoint"] for row in replicate_results
        ),
        "validation_generated": False,
        "locked_test_generated": False,
        "acceptance_indices_accessed": True,
        "locked_mechanisms_accessed": False,
        "oracle_training_leakage": False,
        "unique_evaluation_seeds": len(set(evaluation_seeds)),
        "unique_training_seeds": len(set(training_seeds)),
        "shard_count": len(observed_shards),
        "all_expected_shards_present": True,
    }
    if not integrity["all_units_unique"]:
        raise AssertionError("aggregated mechanism/replicate units are not unique")

    result = {
        **first,
        "status": "frozen_acceptance_study_complete",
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
        "real_customer_targeting_authorized": False,
        "design": design,
        "scenario_summaries": scenario_summaries,
        "candidate_screen_summary": candidate_screen_summary,
        "eligible_candidates": [
            name for name, summary in candidate_screen_summary.items()
            if summary["eligible_to_advance"]
        ],
        "replicate_results": replicate_results,
        "integrity": integrity,
        "aggregation": {
            "method": "deterministic scenario-by-replicate shard aggregation",
            "shard_size": SHARD_SIZE,
            "expected_shards": len(expected_shards),
            "observed_shards": len(observed_shards),
            "unique_evaluation_seeds": len(set(evaluation_seeds)),
            "unique_training_seeds": len(set(training_seeds)),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-commit", default=None)
    args = parser.parse_args()

    shard_paths = sorted(args.shards_dir.rglob("report.json"))
    if len(shard_paths) != 78:
        raise AssertionError(f"expected 78 shard reports, found {len(shard_paths)}")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in shard_paths]
    aggregate = aggregate_shard_reports(
        reports, expected_source_commit=args.expected_source_commit
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": aggregate["status"],
        "source_commit_sha": aggregate["source_commit_sha"],
        "candidate_screen_summary": aggregate["candidate_screen_summary"],
        "eligible_candidates": aggregate["eligible_candidates"],
        "replicate_units": aggregate["integrity"]["replicate_units"],
        "shards": aggregate["aggregation"]["observed_shards"],
        "acceptance_indices_accessed": aggregate["acceptance_indices_accessed"],
        "locked_test_generated": aggregate["locked_test_generated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
