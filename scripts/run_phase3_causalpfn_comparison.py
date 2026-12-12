"""Run a matched 6-learner Phase 3 comparison including real pretrained CausalPFN.

This is an exploratory validation-only comparison on the fixed Phase 1
covariate rows. It never evaluates the contaminated Phase 1 test split and
cannot produce a GO/NO-GO or deployment decision.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.comparison import run_meta_and_causalpfn_comparison
from ecomopti.phase3.research.dgp_v2 import generate_v2_splits
from ecomopti.phase3.research.scenarios import SCENARIOS, generate_scenario_splits


PHASE1_SPLITS_DIR = Path("data/splits")
BASE_OUTPUT_DIR = Path("artifacts/phase3/causalpfn_comparison/base")
DEFAULT_OUTPUT_DIR = Path("reports/phase3/causalpfn_comparison/full")


def _mean_std(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    phase1 = {
        name: pd.read_csv(PHASE1_SPLITS_DIR / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    base = generate_v2_splits(
        phase1,
        BASE_OUTPUT_DIR,
        seed=20261212,
        baseline_target=0.18,
        assignment_rate=0.35,
        harmful_fraction=0.35,
        contribution_margin_rate=0.30,
        treatment_cost=5.0,
    )

    scenarios = tuple(SCENARIOS)
    parameter_seeds = (101, 202)
    random_seeds = (11, 22)
    capacity_fractions = (0.05, 0.10, 0.20)
    model_seed = 42
    records = []
    observations: dict = {}

    for scenario in scenarios:
        for parameter_seed in parameter_seeds:
            for random_seed in random_seeds:
                data_dir = (
                    args.output_dir / scenario / f"parameter_seed_{parameter_seed}"
                    / f"random_seed_{random_seed}"
                )
                generated = generate_scenario_splits(
                    base["splits"],
                    data_dir / "scenario",
                    scenario=scenario,
                    random_seed=random_seed,
                    parameter_seed=parameter_seed,
                    effect_amplitude=0.035,
                    sparse_quantile=0.70,
                    mechanism_shift=0.50,
                )
                evaluation_splits = {
                    name: generated["splits"][name] for name in ("train", "val")
                }
                report_path = data_dir / "comparison.json"
                report = run_meta_and_causalpfn_comparison(
                    evaluation_splits,
                    phase1["train"],
                    base["manifest"]["feature_names"],
                    capacity_fractions=capacity_fractions,
                    random_seed=random_seed,
                    model_seed=model_seed,
                    random_policy_replicates=50,
                    n_splits=5,
                    device=args.device,
                    output_path=report_path,
                )
                if report["test_split_evaluated"] or report["decision_grade"] or report["confirmatory"]:
                    raise RuntimeError("Matched comparison violated validation-only evidence boundary")
                expected = ["s", "t", "x", "r", "dr", "causalpfn"]
                if report["comparison_models"] != expected:
                    raise RuntimeError(f"Unexpected learner set: {report['comparison_models']}")

                records.append({
                    "scenario": scenario,
                    "parameter_seed": parameter_seed,
                    "random_seed": random_seed,
                    "model_seed": model_seed,
                    "comparison_file": str(report_path.relative_to(args.output_dir)),
                })
                for learner_name, learner_result in report["learners"].items():
                    learner_obs = observations.setdefault(scenario, {}).setdefault(
                        learner_name, {"effect": {}, "policy": {}}
                    )
                    effect = learner_result["validation"]["effect_metrics"]
                    for metric, value in effect.items():
                        if isinstance(value, (int, float)):
                            learner_obs["effect"].setdefault(metric, []).append(float(value))
                    for capacity, cap_result in learner_result["validation"]["policy_comparison"].items():
                        cap_obs = learner_obs["policy"].setdefault(capacity, {})
                        for policy_name, policy_result in cap_result["policies"].items():
                            for metric, value in policy_result.items():
                                if isinstance(value, (int, float)):
                                    cap_obs.setdefault(policy_name, {}).setdefault(metric, []).append(float(value))

    summary = {}
    for scenario, learner_values in observations.items():
        summary[scenario] = {}
        for learner_name, metrics in learner_values.items():
            summary[scenario][learner_name] = {
                "effect_metrics": {
                    name: _mean_std(values) for name, values in metrics["effect"].items()
                },
                "policy_metrics": {
                    capacity: {
                        policy: {
                            name: _mean_std(values)
                            for name, values in policy_metrics.items()
                        }
                        for policy, policy_metrics in policies.items()
                    }
                    for capacity, policies in metrics["policy"].items()
                },
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "exploratory_validation_only",
        "benchmark_status": "exploratory_validation_only_test_split_contaminated",
        "decision_grade": False,
        "confirmatory": False,
        "test_split_evaluated": False,
        "model_selection_performed": False,
        "comparison_models": ["s", "t", "x", "r", "dr", "causalpfn"],
        "replicate_count": len(records),
        "scenario_count": len(scenarios),
        "parameter_seed_count": len(parameter_seeds),
        "random_seed_count": len(random_seeds),
        "meta_learner_model_seed": model_seed,
        "causalpfn_model_seed_axis": "not_applicable_pretrained_model",
        "replicates": records,
        "scenario_summary": summary,
        "limitations": [
            "Conditional Monte Carlo experiment on fixed Phase 1 covariate rows.",
            "One fixed meta-learner model seed; this comparison is not a model-seed robustness study.",
            "CausalPFN is a pretrained fixed model with no equivalent per-fit model-seed axis.",
            "The original Phase 1 test split is contaminated and is never evaluated.",
            "All treatment effects, outcomes, and economic values are semi-synthetic.",
            "No acceptance thresholds are frozen; no scientific GO verdict is possible.",
        ],
    }
    if result["replicate_count"] != 32 or result["scenario_count"] != 8:
        raise RuntimeError("Matched comparison did not complete all 32 scenario/seed combinations")
    summary_path = args.output_dir / "comparison_suite_summary.json"
    summary_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "replicate_count": result["replicate_count"],
        "comparison_models": result["comparison_models"],
        "summary_file": str(summary_path),
    }, indent=2))


if __name__ == "__main__":
    main()
