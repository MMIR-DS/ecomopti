"""Validation-only CausalPFN benchmark using the Phase 3 metric contracts.

CausalPFN is pretrained and does not expose the same per-fit random seed
parameter as EcomOpti's meta-learners. Its replicate axis therefore varies the
DGP parameters and treatment/outcome draw, not an artificial model-seed axis.
"""
from __future__ import annotations

import importlib.metadata
import json
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .benchmark import (
    _effect_metrics,
    _feature_matrix,
    _policy_comparison,
    _risk_only_model,
    _validate_benchmark_inputs,
)
from .foundation import CausalPFNAdapter
from .scenarios import SCENARIOS, generate_scenario_splits


def run_causalpfn_benchmark(
    scenario_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    capacity_fractions: Sequence[float],
    random_seed: int = 20261212,
    risk_model_seed: int = 42,
    random_policy_replicates: int = 50,
    device: str | None = None,
    model_path: str = "vdblm/causalpfn",
    max_context_length: int = 4096,
    max_query_length: int = 4096,
    num_neighbours: int = 1024,
    estimator_factory=None,
    output_path: Path | str | None = None,
) -> dict:
    """Fit CausalPFN on train and evaluate only on validation.

    The same truth, economics, effect metrics, and policy metrics used by the
    S/T/X/R/DR benchmark are reused. Test data are explicitly rejected.
    estimator_factory is a test seam; production callers should leave it unset.
    """
    if random_seed < 0 or risk_model_seed < 0:
        raise ValueError("random_seed and risk_model_seed must be non-negative")
    if random_policy_replicates < 1:
        raise ValueError("random_policy_replicates must be at least 1")

    names = _validate_benchmark_inputs(
        scenario_splits, historical_train, feature_names, capacity_fractions
    )
    train = scenario_splits["train"]
    val = scenario_splits["val"]
    x_train = _feature_matrix(train, names, "train")
    x_val = _feature_matrix(val, names, "val")

    risk_model = _risk_only_model(risk_model_seed)
    risk_model.fit(
        _feature_matrix(historical_train, names, "historical_train"),
        historical_train["E"].to_numpy(dtype=int),
    )
    risk_scores = risk_model.predict_proba(x_val)[:, 1]

    learner = CausalPFNAdapter(
        device=device,
        model_path=model_path,
        max_context_length=max_context_length,
        max_query_length=max_query_length,
        num_neighbours=num_neighbours,
        estimator_factory=estimator_factory,
    )
    started = time.perf_counter()
    learner.fit(
        x_train,
        train["A"].to_numpy(dtype=int),
        train["Y"].to_numpy(dtype=int),
    )
    predictions = learner.effect(x_val)
    runtime_seconds = float(time.perf_counter() - started)

    try:
        package_version = importlib.metadata.version("causalpfn")
    except importlib.metadata.PackageNotFoundError:
        package_version = "injected-test-estimator"

    learner_results = {
        "diagnostics": dict(learner.diagnostics_),
        "runtime_seconds_fit_and_validation_prediction": runtime_seconds,
        "package_version": package_version,
        "validation": {
            "effect_metrics": _effect_metrics(val, predictions),
            "policy_comparison": _policy_comparison(
                val,
                predictions,
                risk_scores,
                capacity_fractions,
                random_seed=random_seed + 100000,
                random_policy_replicates=random_policy_replicates,
            ),
        },
    }
    report = {
        "benchmark_status": "exploratory_validation_only_test_split_contaminated",
        "evaluation_split": "validation",
        "test_split_evaluated": False,
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "model": "CausalPFN",
        "model_source": model_path,
        "model_seed_axis": "not_applicable_pretrained_model",
        "random_seed": int(random_seed),
        "risk_model_seed": int(risk_model_seed),
        "estimand": "tau(x)=E[Y(1)-Y(0)|X=x]; negative means churn reduction",
        "policy_score": "(-predicted_tau) * synthetic_value_at_risk - synthetic_treatment_cost",
        "capacity_fractions": [float(x) for x in capacity_fractions],
        "random_policy_replicates": int(random_policy_replicates),
        "feature_names": list(names),
        "risk_only_baseline": {
            "model": "HistGradientBoostingClassifier",
            "training_label": "historical E",
            "training_scope": "historical_train only; exact customerID match to scenario train split",
            "uses_true_p0": False,
        },
        "limitations": [
            "CausalPFN is pretrained; the upstream estimator does not expose an equivalent per-fit model-seed parameter.",
            "Validation results are exploratory diagnostics, not a confirmatory holdout.",
            "The original Phase 1 test split is contaminated and is not evaluated.",
            "Repeated DGP seeds on fixed Phase 1 covariate rows do not quantify new-population uncertainty.",
            "All outcomes, treatment effects, and economic values are semi-synthetic.",
            "No acceptance thresholds are frozen; this report cannot produce a scientific GO verdict.",
        ],
        "learners": {"causalpfn": learner_results},
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report


def run_causalpfn_benchmark_suite(
    base_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    scenarios: Sequence[str],
    random_seeds: Sequence[int],
    parameter_seeds: Sequence[int],
    capacity_fractions: Sequence[float],
    output_dir: Path | str,
    effect_amplitude: float = 0.02,
    sparse_quantile: float = 0.70,
    mechanism_shift: float = 0.50,
    random_policy_replicates: int = 50,
    device: str | None = None,
) -> dict:
    """Run a scenario × parameter-seed × assignment/outcome-seed grid.

    Unlike the meta-learner pilot, this suite has no model-seed axis because
    CausalPFN is a fixed pretrained estimator rather than a freshly seeded fit.
    """
    scenario_values = tuple(scenarios)
    random_values = tuple(int(x) for x in random_seeds)
    parameter_values = tuple(int(x) for x in parameter_seeds)
    if not scenario_values or len(set(scenario_values)) != len(scenario_values):
        raise ValueError("scenarios must be non-empty and unique")
    unknown = set(scenario_values) - set(SCENARIOS)
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")
    for label, values in (
        ("random_seeds", random_values),
        ("parameter_seeds", parameter_values),
    ):
        if not values or len(set(values)) != len(values) or any(x < 0 for x in values):
            raise ValueError(f"{label} must be non-empty, unique, and non-negative")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    replicates = []
    for scenario in scenario_values:
        for parameter_seed in parameter_values:
            for random_seed in random_values:
                data_dir = (
                    root / scenario / f"parameter_seed_{parameter_seed}"
                    / f"random_seed_{random_seed}"
                )
                generated = generate_scenario_splits(
                    base_splits,
                    data_dir / "scenario",
                    scenario=scenario,
                    random_seed=random_seed,
                    parameter_seed=parameter_seed,
                    effect_amplitude=effect_amplitude,
                    sparse_quantile=sparse_quantile,
                    mechanism_shift=mechanism_shift,
                )
                eval_splits = {
                    split: generated["splits"][split] for split in ("train", "val")
                }
                benchmark_path = data_dir / "benchmark.json"
                report = run_causalpfn_benchmark(
                    eval_splits,
                    historical_train,
                    feature_names,
                    capacity_fractions=capacity_fractions,
                    random_seed=random_seed,
                    risk_model_seed=random_seed,
                    random_policy_replicates=random_policy_replicates,
                    device=device,
                    output_path=benchmark_path,
                )
                replicates.append({
                    "scenario": scenario,
                    "parameter_seed": parameter_seed,
                    "random_seed": random_seed,
                    "benchmark_file": str(benchmark_path.relative_to(root)),
                    "cate_rmse_pehe": report["learners"]["causalpfn"]["validation"]["effect_metrics"]["cate_rmse_pehe"],
                })

    summary = {
        "benchmark_status": "exploratory_validation_only_test_split_contaminated",
        "model": "CausalPFN",
        "decision_grade": False,
        "confirmatory": False,
        "test_split_evaluated": False,
        "replicate_count": len(replicates),
        "scenario_count": len(scenario_values),
        "parameter_seed_count": len(parameter_values),
        "random_seed_count": len(random_values),
        "model_seed_axis": "not_applicable_pretrained_model",
        "replicates": replicates,
        "limitations": [
            "This is a conditional Monte Carlo experiment on fixed Phase 1 covariate rows.",
            "CausalPFN has no per-fit model-seed parameter in the upstream estimator.",
            "No model selection or scientific acceptance decision is performed.",
            "All effects and economics are semi-synthetic; no real campaign impact is established.",
        ],
    }
    summary_path = root / "suite_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    summary["summary_file"] = str(summary_path)
    return summary
