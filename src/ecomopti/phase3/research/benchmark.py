"""Exploratory benchmark runner for the Phase 3 CATE meta-learner suite.

This compares a predeclared fixed set of S/T/X/R/DR learners. Ties at a top-k cutoff use fractional inclusion weights, so policy metrics do not depend on row order. It performs no
hyperparameter tuning, model selection, or acceptance-gate decision. The
risk-only comparator is fitted only on historical training label E; simulator
truth fields are used only after prediction for evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

from .estimators import MetaLearner, SUPPORTED_LEARNERS
from .policy import fractional_top_k_weights
from .scenarios import SCENARIOS, generate_scenario_splits


_NONFEATURE_COLUMNS = {
    "customerID", "E", "T", "A", "Y", "Churn",
    "true_propensity", "true_p0", "true_p1", "true_delta_p",
    "true_effect_y1_minus_y0", "true_incremental_net_value",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
}


def _feature_matrix(frame: pd.DataFrame, feature_names: Sequence[str], label: str) -> np.ndarray:
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"{label}: missing feature columns {missing}")
    values = frame.loc[:, list(feature_names)].to_numpy(dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{label}: model features must be a finite numeric matrix")
    return values


def _validate_benchmark_inputs(
    splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    capacity_fractions: Sequence[float],
) -> tuple[str, ...]:
    if set(splits) != {"train", "val"}:
        raise ValueError("benchmark inputs must contain exactly train and val; test is excluded")
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be non-empty and unique")
    forbidden = {
        name for name in names
        if name in _NONFEATURE_COLUMNS or name.startswith(("true_", "synthetic_"))
    }
    if forbidden:
        raise ValueError(f"forbidden truth, treatment, ID, or outcome features: {sorted(forbidden)}")
    fractions = tuple(float(x) for x in capacity_fractions)
    if not fractions or len(set(fractions)) != len(fractions):
        raise ValueError("capacity_fractions must be non-empty and unique")
    if any(not 0.0 < x <= 1.0 for x in fractions):
        raise ValueError("each capacity fraction must be in (0, 1]")

    if "E" not in historical_train or "customerID" not in historical_train:
        raise ValueError("historical_train must contain customerID and historical churn label E")
    if historical_train["customerID"].isna().any() or historical_train["customerID"].astype(str).duplicated().any():
        raise ValueError("historical_train customerID must be non-null and unique")
    e = historical_train["E"].to_numpy(dtype=float)
    if not np.isfinite(e).all() or not set(np.unique(e)).issubset({0.0, 1.0}) or set(np.unique(e)) != {0.0, 1.0}:
        raise ValueError("historical training E must contain both binary classes")

    if "customerID" not in splits["train"]:
        raise ValueError("scenario train split must contain customerID")
    train_ids = set(splits["train"]["customerID"].astype(str))
    historical_ids = set(historical_train["customerID"].astype(str))
    if train_ids != historical_ids:
        raise ValueError("historical_train IDs must exactly match the scenario train split")
    ordered_ids = sorted(train_ids)
    scenario_x = (
        splits["train"].assign(_id=splits["train"]["customerID"].astype(str))
        .set_index("_id").loc[ordered_ids, list(names)].to_numpy(dtype=float)
    )
    historical_x = (
        historical_train.assign(_id=historical_train["customerID"].astype(str))
        .set_index("_id").loc[ordered_ids, list(names)].to_numpy(dtype=float)
    )
    if not np.allclose(scenario_x, historical_x, rtol=0.0, atol=1e-10):
        raise ValueError("historical_train features do not match scenario train rows by customerID")

    seen_ids = set()
    for split_name in ("train", "val"):
        frame = splits[split_name]
        required = {
            "customerID", "A", "Y", "true_delta_p",
            "true_effect_y1_minus_y0", "true_incremental_net_value",
            "synthetic_value_at_risk", "synthetic_treatment_cost",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{split_name}: missing required columns {sorted(missing)}")
        if frame["customerID"].isna().any() or frame["customerID"].astype(str).duplicated().any():
            raise ValueError(f"{split_name}: customerID must be non-null and unique")
        ids = set(frame["customerID"].astype(str))
        if seen_ids.intersection(ids):
            raise ValueError(f"{split_name}: customerID overlaps another split")
        seen_ids.update(ids)

        treatment = frame["A"].to_numpy()
        outcome = frame["Y"].to_numpy()
        if not set(np.unique(treatment)).issubset({0, 1}) or (split_name == "train" and set(np.unique(treatment)) != {0, 1}):
            raise ValueError(f"{split_name}: A must contain both binary treatment arms in train and be binary elsewhere")
        if not set(np.unique(outcome)).issubset({0, 1}):
            raise ValueError(f"{split_name}: Y must be binary")
        _feature_matrix(frame, names, split_name)
        delta = frame["true_delta_p"].to_numpy(dtype=float)
        tau = frame["true_effect_y1_minus_y0"].to_numpy(dtype=float)
        net_value = frame["true_incremental_net_value"].to_numpy(dtype=float)
        value_at_risk = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
        cost = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
        if not all(np.isfinite(x).all() for x in (delta, tau, net_value, value_at_risk, cost)):
            raise ValueError(f"{split_name}: truth and synthetic economics must be finite")
        if not np.allclose(tau, -delta, atol=1e-10):
            raise ValueError(f"{split_name}: effect sign convention is inconsistent")
        if not np.allclose(net_value, delta * value_at_risk - cost, atol=1e-8):
            raise ValueError(f"{split_name}: synthetic net-value identity is inconsistent")

    _feature_matrix(historical_train, names, "historical_train")
    return names

def _risk_only_model(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=80,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def _effect_metrics(frame: pd.DataFrame, predicted_tau: np.ndarray) -> dict:
    truth = frame["true_effect_y1_minus_y0"].to_numpy(dtype=float)
    prediction = np.asarray(predicted_tau, dtype=float)
    error = prediction - truth
    rank_correlation = None
    if np.ptp(truth) > 1e-12 and np.ptp(prediction) > 1e-12:
        value = float(spearmanr(truth, prediction)[0])
        if np.isfinite(value):
            rank_correlation = value

    value_at_risk = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
    treatment_cost = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    predicted_net_value = (-prediction) * value_at_risk - treatment_cost

    result = {
        "cate_rmse_pehe": float(np.sqrt(np.mean(error ** 2))),
        "cate_mae": float(np.mean(np.abs(error))),
        "cate_bias": float(np.mean(error)),
        "true_effect_mean": float(np.mean(truth)),
        "predicted_effect_mean": float(np.mean(prediction)),
        "true_effect_std": float(np.std(truth)),
        "predicted_effect_std": float(np.std(prediction)),
        "predicted_benefit_fraction_tau_negative": float((prediction < 0.0).mean()),
        "predicted_harm_fraction_tau_positive": float((prediction > 0.0).mean()),
        "true_benefit_fraction_tau_negative": float((truth < 0.0).mean()),
        "true_harm_fraction_tau_positive": float((truth > 0.0).mean()),
        "spearman_true_vs_predicted_effect": rank_correlation,
        "non_negligible_effect_fraction_abs_1pp": float((np.abs(truth) >= 0.01).mean()),
        "predicted_net_value_positive_fraction": float((predicted_net_value > 0.0).mean()),
        "predicted_net_value_mean": float(np.mean(predicted_net_value)),
        "predicted_net_value_std": float(np.std(predicted_net_value)),
    }
    for quantile in (1, 5, 25, 50, 75, 95, 99):
        q = quantile / 100.0
        result[f"predicted_effect_p{quantile:02d}"] = float(np.quantile(prediction, q))
        result[f"predicted_net_value_p{quantile:02d}"] = float(np.quantile(predicted_net_value, q))
    for quantile in (5, 50, 95):
        result[f"true_effect_p{quantile:02d}"] = float(
            np.quantile(truth, quantile / 100.0)
        )
    return result

def _top_weights(scores: np.ndarray, count: int, *, positive_only: bool = False) -> np.ndarray:
    """Return row-order-invariant expected inclusion weights for top-k selection."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("policy scores must be non-empty and finite")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    eligible = values > 0.0 if positive_only else np.ones(len(values), dtype=bool)
    eligible_indices = np.flatnonzero(eligible)
    weights = np.zeros(len(values), dtype=float)
    if len(eligible_indices) == 0:
        return weights
    selected_count = min(int(count), len(eligible_indices))
    weights[eligible_indices] = fractional_top_k_weights(
        values[eligible_indices], selected_count, largest=True
    )
    return weights


def _selection_metrics(frame: pd.DataFrame, weights: np.ndarray) -> dict:
    """Evaluate a deterministic/fractional policy as expected inclusion."""
    n = len(frame)
    inclusion = np.asarray(weights, dtype=float).reshape(-1)
    if inclusion.shape != (n,) or not np.isfinite(inclusion).all():
        raise ValueError("selection weights must be finite and aligned to the frame")
    if ((inclusion < 0.0) | (inclusion > 1.0)).any():
        raise ValueError("selection weights must be within [0, 1]")
    true_value = frame["true_incremental_net_value"].to_numpy(dtype=float)
    true_delta = frame["true_delta_p"].to_numpy(dtype=float)
    expected_count = float(inclusion.sum())
    value = float(np.dot(inclusion, true_value))
    harmful = (
        float(np.dot(inclusion, (true_delta < 0.0).astype(float)) / expected_count)
        if expected_count > 0.0 else 0.0
    )
    return {
        "selected_count": expected_count,
        "selection_fraction": float(expected_count / n),
        "true_incremental_net_value_total": value,
        "true_incremental_net_value_per_eligible": float(value / n),
        "harmful_treatment_fraction_selected": harmful,
    }


def _policy_comparison(
    frame: pd.DataFrame,
    predicted_tau: np.ndarray,
    risk_score: np.ndarray,
    capacity_fractions: Sequence[float],
    *,
    random_seed: int,
    random_policy_replicates: int,
) -> dict:
    n = len(frame)
    value_at_risk = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
    treatment_cost = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    estimated_net_value = (-predicted_tau) * value_at_risk - treatment_cost
    oracle_net_value = frame["true_incremental_net_value"].to_numpy(dtype=float)
    rng = np.random.default_rng(random_seed)
    results = {}

    for fraction in capacity_fractions:
        capacity = min(n, max(1, int(np.floor(n * float(fraction)))))
        cate_weights = _top_weights(estimated_net_value, capacity, positive_only=True)
        risk_weights = _top_weights(risk_score, capacity)
        oracle_weights = _top_weights(oracle_net_value, capacity, positive_only=True)

        random_runs = []
        for _ in range(random_policy_replicates):
            random_idx = rng.choice(n, size=capacity, replace=False)
            random_weights = np.zeros(n, dtype=float)
            random_weights[random_idx] = 1.0
            random_runs.append(_selection_metrics(frame, random_weights))
        random_value = np.array(
            [run["true_incremental_net_value_total"] for run in random_runs],
            dtype=float,
        )
        random_harm = np.array(
            [run["harmful_treatment_fraction_selected"] for run in random_runs],
            dtype=float,
        )

        oracle = _selection_metrics(frame, oracle_weights)
        policies = {
            "no_action": _selection_metrics(frame, np.zeros(n, dtype=float)),
            "random_capacity_limited": {
                "selected_count": int(round(np.mean([x["selected_count"] for x in random_runs]))),
                "selection_fraction": float(np.mean([x["selection_fraction"] for x in random_runs])),
                "true_incremental_net_value_total": float(random_value.mean()),
                "true_incremental_net_value_total_std_across_random_draws": float(random_value.std(ddof=0)),
                "true_incremental_net_value_per_eligible": float(random_value.mean() / n),
                "harmful_treatment_fraction_selected": float(random_harm.mean()),
            },
            "risk_only": _selection_metrics(frame, risk_weights),
            "cate_policy": _selection_metrics(frame, cate_weights),
            "oracle_upper_bound": oracle,
        }
        for policy_name, metrics in policies.items():
            metrics["regret_vs_oracle_total"] = float(
                oracle["true_incremental_net_value_total"]
                - metrics["true_incremental_net_value_total"]
            )
        policies["cate_policy"]["estimated_net_value_selected_min"] = (
            float(estimated_net_value[cate_weights > 0.0].min())
            if np.any(cate_weights > 0.0) else None
        )
        if np.all(frame["true_delta_p"].to_numpy(dtype=float) == 0.0):
            policies["cate_policy"]["exact_null_false_action_fraction"] = float(
                cate_weights.sum() / n
            )
        results[f"{float(fraction):.6f}"] = {
            "capacity_count": int(capacity),
            "policies": policies,
        }
    return results


def run_meta_learner_benchmark(
    scenario_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    capacity_fractions: Sequence[float],
    random_seed: int = 20261211,
    model_seed: int | None = None,
    random_policy_replicates: int = 50,
    n_splits: int = 5,
    output_path: Path | str | None = None,
    scenario_manifest: Mapping | None = None,
) -> dict:
    """Compare the fixed S/T/X/R/DR suite; no tuning or GO/NO-GO gate.

    historical_train.E is the only label used to fit the risk-only comparator.
    True probabilities/effects/economics are used only for post-fit evaluation.
    """
    if model_seed is None:
        model_seed = random_seed
    if random_seed < 0 or model_seed < 0:
        raise ValueError("random_seed and model_seed must be non-negative")
    if random_policy_replicates < 1:
        raise ValueError("random_policy_replicates must be at least 1")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    names = _validate_benchmark_inputs(
        scenario_splits, historical_train, feature_names, capacity_fractions
    )
    train = scenario_splits["train"]
    val = scenario_splits["val"]

    risk_model = _risk_only_model(model_seed)
    risk_model.fit(
        _feature_matrix(historical_train, names, "historical_train"),
        historical_train["E"].to_numpy(dtype=int),
    )
    # The historical Phase 1 test split has already been inspected in
    # exploratory pilot runs. It is contaminated and must never be reused as
    # a holdout. New exploratory runs are validation-only.
    risk_scores = risk_model.predict_proba(
        _feature_matrix(val, names, "val")
    )[:, 1]

    results = {}
    for index, kind in enumerate(SUPPORTED_LEARNERS):
        learner = MetaLearner(
            kind, random_state=model_seed + index * 101, n_splits=n_splits
        ).fit(
            _feature_matrix(train, names, "train"),
            train["A"].to_numpy(dtype=int),
            train["Y"].to_numpy(dtype=int),
        )
        predictions = learner.effect(_feature_matrix(val, names, "val"))
        learner_results = {
            "diagnostics": dict(learner.diagnostics_),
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
        results[kind] = learner_results

    report = {
        "benchmark_status": "exploratory_validation_only_test_split_contaminated",
        "evaluation_split": "validation",
        "test_split_evaluated": False,
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "risk_only_baseline": {
            "model": "HistGradientBoostingClassifier",
            "training_label": "historical E",
            "training_scope": "historical_train only; exact customerID match to scenario train split",
            "uses_true_p0": False,
        },
        "estimand": "tau(x)=E[Y(1)-Y(0)|X=x]; negative means churn reduction",
        "policy_score": "(-predicted_tau) * synthetic_value_at_risk - synthetic_treatment_cost",
        "capacity_fractions": [float(x) for x in capacity_fractions],
        "random_policy_replicates": int(random_policy_replicates),
        "random_seed": int(random_seed),
        "model_seed": int(model_seed),
        "n_splits": int(n_splits),
        "feature_names": list(names),
        "scenario_manifest": dict(scenario_manifest) if scenario_manifest is not None else None,
        "limitations": [
            "All five learners are evaluated as a predeclared fixed suite; this run does not select a winner.",
            "Validation results are diagnostics only; no thresholds or hyperparameters are selected.",
            "The original Phase 1 test split was evaluated in multiple exploratory pilot runs and is contaminated; it is never evaluated by this runner.",
            "This runner evaluates validation only. Validation results are exploratory diagnostics and are not a confirmatory holdout.",
            "Repeated seeds on the same Phase 1 covariate rows do not quantify new-population uncertainty.",
            "All outcomes, treatment effects, and economic values are semi-synthetic; no real campaign impact or ROI is established.",
            "No acceptance thresholds have been frozen; this report cannot produce a scientific GO verdict.",
        ],
        "learners": results,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report



def _summarize_replicate_values(values: Sequence[float]) -> dict:
    finite = np.asarray([float(x) for x in values if x is not None and np.isfinite(float(x))], dtype=float)
    if len(finite) == 0:
        return {"n": 0, "mean": None, "std": None}
    return {
        "n": int(len(finite)),
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
    }


def run_meta_learner_benchmark_suite(
    base_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    scenarios: Sequence[str],
    random_seeds: Sequence[int],
    parameter_seeds: Sequence[int],
    model_seeds: Sequence[int],
    capacity_fractions: Sequence[float],
    output_dir: Path | str,
    effect_amplitude: float = 0.02,
    sparse_quantile: float = 0.70,
    mechanism_shift: float = 0.50,
    random_policy_replicates: int = 50,
    n_splits: int = 5,
) -> dict:
    """Run an explicit scenario × parameter × assignment × model seed grid.

    parameter_seed perturbs response-function coefficients only; random_seed
    redraws treatment/outcome; model_seed controls estimator randomness. The
    scenario data are generated once per parameter/assignment seed pair and
    reused across model seeds. Results are exploratory and conditional on the
    fixed Phase 1 rows; no confirmatory gate or winner selection is performed.
    """
    scenario_values = tuple(scenarios)
    random_values = tuple(int(x) for x in random_seeds)
    parameter_values = tuple(int(x) for x in parameter_seeds)
    model_values = tuple(int(x) for x in model_seeds)
    if not scenario_values or len(set(scenario_values)) != len(scenario_values):
        raise ValueError("scenarios must be non-empty and unique")
    unknown = set(scenario_values) - set(SCENARIOS)
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")
    for label, values in (
        ("random_seeds", random_values),
        ("parameter_seeds", parameter_values),
        ("model_seeds", model_values),
    ):
        if not values or len(set(values)) != len(values) or any(x < 0 for x in values):
            raise ValueError(f"{label} must be non-empty, unique, and non-negative")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    observations = {}
    replicate_files = []
    replicate_count = 0

    for scenario_name in scenario_values:
        for parameter_seed in parameter_values:
            for random_seed in random_values:
                data_dir = (
                    root / scenario_name
                    / f"parameter_seed_{parameter_seed}"
                    / f"random_seed_{random_seed}"
                )
                scenario_dir = data_dir / "scenario"
                generated = generate_scenario_splits(
                    base_splits,
                    scenario_dir,
                    scenario=scenario_name,
                    random_seed=random_seed,
                    parameter_seed=parameter_seed,
                    effect_amplitude=effect_amplitude,
                    sparse_quantile=sparse_quantile,
                    mechanism_shift=mechanism_shift,
                )

                for model_seed in model_values:
                    replicate_count += 1
                    model_dir = data_dir / f"model_seed_{model_seed}"
                    benchmark_path = model_dir / "benchmark.json"
                    evaluation_splits = {
                        name: generated["splits"][name] for name in ("train", "val")
                    }
                    report = run_meta_learner_benchmark(
                        evaluation_splits,
                        historical_train,
                        feature_names,
                        capacity_fractions=capacity_fractions,
                        random_seed=random_seed,
                        model_seed=model_seed,
                        random_policy_replicates=random_policy_replicates,
                        n_splits=n_splits,
                        output_path=benchmark_path,
                        scenario_manifest=generated["manifest"],
                    )
                    replicate_files.append({
                        "scenario": scenario_name,
                        "parameter_seed": parameter_seed,
                        "random_seed": random_seed,
                        "model_seed": model_seed,
                        "benchmark_file": str(benchmark_path.relative_to(root)),
                        "scenario_manifest_file": str((scenario_dir / "manifest.json").relative_to(root)),
                    })

                    scenario_obs = observations.setdefault(scenario_name, {})
                    for learner_name, learner_result in report["learners"].items():
                        learner_obs = scenario_obs.setdefault(learner_name, {
                            "effect_metrics": {},
                            "policy_metrics": {},
                        })
                        for metric, value in learner_result["validation"]["effect_metrics"].items():
                            learner_obs["effect_metrics"].setdefault(metric, []).append(value)
                        for capacity, capacity_result in learner_result["validation"]["policy_comparison"].items():
                            capacity_obs = learner_obs["policy_metrics"].setdefault(capacity, {})
                            for policy_name, policy_result in capacity_result["policies"].items():
                                # These comparators do not depend on model_seed. Count them
                                # once per generated dataset, not once per fitted learner seed.
                                if policy_name in {"no_action", "random_capacity_limited", "oracle_upper_bound"} and model_seed != model_values[0]:
                                    continue
                                policy_obs = capacity_obs.setdefault(policy_name, {})
                                for metric, value in policy_result.items():
                                    if isinstance(value, (int, float, np.integer, np.floating)):
                                        policy_obs.setdefault(metric, []).append(float(value))

    summary = {}
    for scenario_name, learner_values in observations.items():
        summary[scenario_name] = {}
        for learner_name, learner_obs in learner_values.items():
            effect_summary = {
                metric: _summarize_replicate_values(values)
                for metric, values in learner_obs["effect_metrics"].items()
            }
            policy_summary = {}
            for capacity, policies in learner_obs["policy_metrics"].items():
                policy_summary[capacity] = {
                    policy_name: {
                        metric: _summarize_replicate_values(values)
                        for metric, values in metrics.items()
                    }
                    for policy_name, metrics in policies.items()
                }
            summary[scenario_name][learner_name] = {
                "validation_effect_metrics": effect_summary,
                "validation_policy_metrics": policy_summary,
            }

    suite_report = {
        "suite_status": "exploratory_only_not_preregistered",
        "decision_grade": False,
        "confirmatory": False,
        "model_selection_performed": False,
        "acceptance_thresholds_frozen": False,
        "scenario_names": list(scenario_values),
        "seed_design": {
            "parameter_seeds": list(parameter_values),
            "random_assignment_outcome_seeds": list(random_values),
            "model_algorithm_seeds": list(model_values),
        },
        "capacity_fractions": [float(x) for x in capacity_fractions],
        "effect_amplitude": float(effect_amplitude),
        "sparse_quantile": float(sparse_quantile),
        "mechanism_shift": float(mechanism_shift),
        "random_policy_replicates": int(random_policy_replicates),
        "total_replicates": int(replicate_count),
        "replicate_files": replicate_files,
        "summary_across_replicates": summary,
        "evaluation_split": "validation",
        "historical_test_split_status": "contaminated_by_repeated_exploratory_evaluation",
        "interpretation": [
            "Means and standard deviations summarize Monte Carlo variation across the explicitly supplied seed grid.",
            "All runs condition on the same fixed Phase 1 covariate rows; these summaries are not new-population uncertainty intervals.",
            "The parameter coefficient distribution is exploratory and has not been approved as a confirmatory DGP distribution.",
            "No model winner, primary operating point, or scientific GO/NO-GO decision is selected by this suite.",
            "Synthetic policy values do not establish real campaign effects, customer-level ROI, or production readiness.",
        ],
    }
    summary_path = root / "suite_summary.json"
    summary_path.write_text(
        json.dumps(suite_report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    suite_report["summary_file"] = str(summary_path)
    return suite_report
