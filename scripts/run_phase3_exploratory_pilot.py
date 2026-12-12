"""Run a small real-Phase1-row, semi-synthetic Phase 3 pilot.

This is an engineering/exploratory pilot only. Its seed grid, effect amplitude,
and capacity grid are illustrative and are not a preregistered confirmatory
design or approved acceptance thresholds.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.benchmark import run_meta_learner_benchmark_suite
from ecomopti.phase3.research.dgp_v2 import generate_v2_splits
from ecomopti.phase3.research.scenarios import SCENARIOS


ROOT = Path(".")
PHASE1_SPLITS_DIR = ROOT / "data" / "splits"
BASE_OUTPUT_DIR = ROOT / "artifacts" / "phase3" / "exploratory_pilot" / "base"
REPORT_DIR = ROOT / "reports" / "phase3" / "exploratory_pilot"

# Separate model randomness from response-parameter and assignment/outcome
# randomness. This is still an exploratory sensitivity grid, not a
# preregistered inferential design or a source-population uncertainty estimate.
PARAMETER_SEEDS = (101, 202)
RANDOM_SEEDS = (11, 22)
MODEL_SEEDS = (7, 17, 27)
CAPACITY_FRACTIONS = (0.05, 0.10, 0.20)


def main() -> None:
    phase1_splits = {
        name: pd.read_csv(PHASE1_SPLITS_DIR / f"{name}.csv")
        for name in ("train", "val", "test")
    }

    base = generate_v2_splits(
        phase1_splits,
        BASE_OUTPUT_DIR,
        seed=20261210,
        baseline_target=0.18,
        assignment_rate=0.35,
        harmful_fraction=0.35,
        contribution_margin_rate=0.30,
        treatment_cost=5.0,
    )

    suite = run_meta_learner_benchmark_suite(
        base_splits=base["splits"],
        historical_train=phase1_splits["train"],
        feature_names=base["manifest"]["feature_names"],
        scenarios=SCENARIOS,
        parameter_seeds=PARAMETER_SEEDS,
        random_seeds=RANDOM_SEEDS,
        model_seeds=MODEL_SEEDS,
        capacity_fractions=CAPACITY_FRACTIONS,
        output_dir=REPORT_DIR,
        effect_amplitude=0.035,
        sparse_quantile=0.70,
        mechanism_shift=0.50,
        random_policy_replicates=50,
        n_splits=5,
    )

    expected_replicates = (
        len(SCENARIOS)
        * len(PARAMETER_SEEDS)
        * len(RANDOM_SEEDS)
        * len(MODEL_SEEDS)
    )
    if suite["total_replicates"] != expected_replicates:
        raise RuntimeError(
            f"pilot replicate count mismatch: {suite['total_replicates']} != {expected_replicates}"
        )
    if suite["decision_grade"] or suite["confirmatory"]:
        raise RuntimeError("exploratory pilot must never be marked decision-grade or confirmatory")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pilot_manifest = {
        "status": "exploratory_pilot_only",
        "decision_grade": False,
        "confirmatory": False,
        "seed_design": {
            "parameter_seeds": list(PARAMETER_SEEDS),
            "assignment_outcome_seeds": list(RANDOM_SEEDS),
            "model_seeds": list(MODEL_SEEDS),
            "replicates_per_scenario": (
                len(PARAMETER_SEEDS) * len(RANDOM_SEEDS) * len(MODEL_SEEDS)
            ),
            "total_replicates": expected_replicates,
        },
        "evaluation_split": "validation",
        "test_split_evaluated": False,
        "base_dgp_manifest": base["manifest"],
        "suite_report": suite,
        "important_boundary": (
            "Multi-seed conditional Monte Carlo diagnostics on fixed Phase 1 rows. "
            "These do not estimate source-population uncertainty, establish "
            "confirmatory performance, or authorize a GO/NO-GO decision."
        ),
    }
    (REPORT_DIR / "pilot_manifest.json").write_text(
        json.dumps(pilot_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": suite["suite_status"],
        "scenarios": suite["scenario_names"],
        "total_replicates": suite["total_replicates"],
        "seed_design": pilot_manifest["seed_design"],
        "evaluation_split": pilot_manifest["evaluation_split"],
        "test_split_evaluated": pilot_manifest["test_split_evaluated"],
        "summary_file": suite["summary_file"],
        "pilot_manifest": str(REPORT_DIR / "pilot_manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
