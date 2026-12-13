"""Run one frozen baseline-versus-tuned validation mechanism diagnostic.

This script evaluates the already-frozen development-selected configurations once.
It never tunes on validation results and never requests locked-test scenarios.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.cross_family_benchmark_v1 import (
    run_registry_validation_benchmark,
)


DEFAULT_DATA_SEED = 20261213
DEFAULT_MODEL_SEED = 20261214
CAPACITY_FRACTIONS = (0.10,)


def _features(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "customerID" not in frame:
        raise ValueError(f"{path} must contain customerID")
    excluded = [column for column in ("E", "T", "Churn") if column in frame]
    return frame.drop(columns=excluded)


def _learner_overrides(config_path: Path) -> tuple[dict, dict]:
    frozen = json.loads(config_path.read_text(encoding="utf-8"))
    if frozen.get("confirmatory") is not False or frozen.get("decision_grade") is not False:
        raise ValueError("selected configuration manifest must remain explicitly exploratory")
    configurations = frozen["learner_configurations"]
    expected = {"s", "t", "x", "r", "dr"}
    if set(configurations) != expected:
        raise ValueError(f"expected frozen configurations for {sorted(expected)}")

    overrides = {}
    for learner, config in configurations.items():
        params = {}
        if config.get("hist_gradient_boosting") is not None:
            params["hist_gradient_boosting"] = config["hist_gradient_boosting"]
        if config.get("propensity_logistic") is not None:
            params["propensity_logistic"] = config["propensity_logistic"]
        if config.get("propensity_clip") is not None:
            params["propensity_clip"] = config["propensity_clip"]
        if params:
            overrides[learner] = params
    return frozen, overrides


def _paired_summary(baseline: dict, tuned: dict) -> dict:
    if baseline["validation_scenario_ids"] != tuned["validation_scenario_ids"]:
        raise AssertionError("baseline and tuned validation scenario IDs differ")
    if baseline["training"]["development_scenarios"] != tuned["training"]["development_scenarios"]:
        raise AssertionError("baseline and tuned development training draws differ")
    if baseline["validation"]["scenario_manifests"] != tuned["validation"]["scenario_manifests"]:
        raise AssertionError("baseline and tuned validation draws differ")

    rows = []
    for scenario_id in baseline["validation_scenario_ids"]:
        for learner in baseline["learner_kinds"]:
            base = baseline["validation"]["scenario_results"][scenario_id][learner]
            candidate = tuned["validation"]["scenario_results"][scenario_id][learner]
            b_effect = base["effect_metrics"]
            t_effect = candidate["effect_metrics"]
            b_policy = base["policy_metrics"]["0.1"]
            t_policy = candidate["policy_metrics"]["0.1"]
            rows.append({
                "scenario": scenario_id,
                "learner": learner,
                "baseline_pehe": b_effect["cate_rmse_pehe"],
                "tuned_pehe": t_effect["cate_rmse_pehe"],
                "delta_pehe_tuned_minus_baseline": (
                    t_effect["cate_rmse_pehe"] - b_effect["cate_rmse_pehe"]
                ),
                "baseline_rank_correlation": b_effect["spearman_true_vs_predicted_effect"],
                "tuned_rank_correlation": t_effect["spearman_true_vs_predicted_effect"],
                "baseline_policy_net_value_total": (
                    b_policy["predicted_policy"]["true_incremental_net_value_total"]
                ),
                "tuned_policy_net_value_total": (
                    t_policy["predicted_policy"]["true_incremental_net_value_total"]
                ),
                "baseline_harmful_fraction": (
                    b_policy["predicted_policy"]["harmful_treatment_fraction_selected"]
                ),
                "tuned_harmful_fraction": (
                    t_policy["predicted_policy"]["harmful_treatment_fraction_selected"]
                ),
                "baseline_selected_fraction": b_policy["predicted_policy"]["selected_fraction"],
                "tuned_selected_fraction": t_policy["predicted_policy"]["selected_fraction"],
                "no_action_value": 0.0,
            })
    return {"paired_generation_verified": True, "scenario_learner_results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--validation-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/phase3_tuning_selected_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase3/hyperparameter_tuning_v1/validation_comparison.json"),
    )
    args = parser.parse_args()

    development = _features(args.development_csv)
    validation = _features(args.validation_csv)
    frozen_manifest, tuned_overrides = _learner_overrides(args.config)

    common = {
        "id_column": "customerID",
        "capacity_fractions": CAPACITY_FRACTIONS,
        "data_seed": DEFAULT_DATA_SEED,
        "model_seed": DEFAULT_MODEL_SEED,
    }
    baseline = run_registry_validation_benchmark(
        development,
        validation,
        **common,
    )
    tuned = run_registry_validation_benchmark(
        development,
        validation,
        learner_params_by_kind=tuned_overrides,
        **common,
    )
    if baseline["locked_test_generated"] or baseline["locked_test_evaluated"]:
        raise AssertionError("baseline runner accessed locked-test mechanisms")
    if tuned["locked_test_generated"] or tuned["locked_test_evaluated"]:
        raise AssertionError("tuned runner accessed locked-test mechanisms")
    if baseline["validation_scenario_ids"] != ["val_poor_overlap_sparse", "val_nonlinear_piecewise_harm"]:
        raise AssertionError("unexpected validation registry; stop rather than silently changing scope")
    if baseline["model_selection_performed"] or tuned["model_selection_performed"]:
        raise AssertionError("validation runner must not perform model selection")
    if baseline["hyperparameter_tuning_performed"] or tuned["hyperparameter_tuning_performed"]:
        raise AssertionError("validation runner must not tune hyperparameters")

    comparison = _paired_summary(baseline, tuned)
    report = {
        "status": "one_time_frozen_validation_mechanism_diagnostic",
        "decision_grade": False,
        "confirmatory": False,
        "acceptance_thresholds_frozen": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "locked_test_generated": False,
        "locked_test_evaluated": False,
        "oracle_training_leakage": False,
        "prediction_frozen_before_oracle_read": True,
        "data_seed": DEFAULT_DATA_SEED,
        "model_seed": DEFAULT_MODEL_SEED,
        "capacity_fractions": list(CAPACITY_FRACTIONS),
        "selected_configuration_manifest": frozen_manifest,
        "comparison": comparison,
        "baseline_report": baseline,
        "tuned_report": tuned,
        "interpretation_limitations": [
            "This is one fixed-seed assessment on two registered validation mechanisms, not a precision-based confirmatory evaluation.",
            "The selected configurations were chosen using development folds; their internal PEHE scores are selection-optimistic.",
            "Validation results are reported once and must not be used to retune or choose policy thresholds.",
            "The two validation scenarios do not establish generalization to new customer populations or unobserved mechanisms.",
            "No minimum effect of interest, false-action tolerance, harmful-action tolerance, or acceptance thresholds have been approved.",
            "All outcomes and economics are synthetic; no real-customer causal validity or campaign ROI is established.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "validation_scenarios": baseline["validation_scenario_ids"],
        "learner_count": len(baseline["learner_kinds"]),
        "paired_comparisons": len(comparison["scenario_learner_results"]),
        "paired_generation_verified": comparison["paired_generation_verified"],
        "locked_test_generated": report["locked_test_generated"],
        "locked_test_evaluated": report["locked_test_evaluated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
