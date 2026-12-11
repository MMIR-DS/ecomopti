"""Practical, explicitly synthetic Phase 3 retention decision workflow."""
from __future__ import annotations
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from ecomopti.phase3.research.estimators import MetaLearner
from ecomopti.phase3.research.scenarios import generate_scenario_splits
from .policy import evaluate_policy, greedy_budget_selection, synthetic_oracle_selection
from .report import write_portfolio_report

DEFAULT_SCENARIOS = ("exact_null", "constant_benefit", "smooth_heterogeneous", "mixed_benefit_harm")
FORBIDDEN_FEATURES = {
    "customerID", "E", "T", "A", "Y", "Churn", "true_propensity", "true_p0", "true_p1",
    "true_delta_p", "true_effect_y1_minus_y0", "true_incremental_net_value",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
}

def _features(frame: pd.DataFrame, names: Sequence[str], label: str) -> np.ndarray:
    forbidden = {name for name in names if name in FORBIDDEN_FEATURES or name.startswith(("true_", "synthetic_"))}
    if forbidden:
        raise ValueError(f"{label}: forbidden truth, treatment, outcome, or ID features: {sorted(forbidden)}")
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing feature columns: {sorted(missing)}")
    values = frame.loc[:, list(names)].to_numpy(dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{label}: features must be a finite numeric matrix")
    return values

def _validate_inputs(base_splits, historical_train, feature_names):
    if set(base_splits) != {"train", "val", "test"}:
        raise ValueError("base_splits must contain train, val, and test for DGP construction")
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be non-empty and unique")
    train_ids = set(base_splits["train"]["customerID"].astype(str))
    historical_ids = set(historical_train["customerID"].astype(str))
    if train_ids != historical_ids:
        raise ValueError("historical_train IDs must exactly match the DGP train split")
    for split in ("train", "val", "test"):
        _features(base_splits[split], names, split)
    if "E" not in historical_train or set(historical_train["E"].unique()) != {0, 1}:
        raise ValueError("historical_train must contain both classes of historical churn label E")
    return names

def _policy_set(frame, predicted_tau, risk_score, budget, capacity, seed, random_replicates):
    value_at_risk = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
    costs = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    true_net = frame["true_incremental_net_value"].to_numpy(dtype=float)
    true_delta = frame["true_delta_p"].to_numpy(dtype=float)
    estimated_net = (-np.asarray(predicted_tau, dtype=float)) * value_at_risk - costs
    no_action = np.zeros(len(frame), dtype=bool)
    risk = greedy_budget_selection(risk_score, costs, budget, capacity)
    uplift = greedy_budget_selection(estimated_net, costs, budget, capacity, positive_only=True)
    oracle = synthetic_oracle_selection(true_net, costs, budget, capacity)
    rng = np.random.default_rng(seed)
    random_metrics = []
    for _ in range(random_replicates):
        random_priority = rng.random(len(frame)) * costs
        random_selection = greedy_budget_selection(random_priority, costs, budget, capacity)
        random_metrics.append(evaluate_policy(random_selection, costs, budget, true_net, true_delta))
    policies = {
        "no_action": evaluate_policy(no_action, costs, budget, true_net, true_delta),
        "random_budget_and_capacity": {
            **{
                key: float(np.mean([item[key] for item in random_metrics]))
                for key in ("selected_count", "spend", "budget_utilization", "true_expected_incremental_net_value", "harmful_action_share")
            },
            "budget_feasible": all(item["budget_feasible"] for item in random_metrics),
            "estimated_selected_net_value": None,
        },
        "historical_snapshot_churn_risk": evaluate_policy(risk, costs, budget, true_net, true_delta),
        "estimated_uplift_value_greedy": evaluate_policy(uplift, costs, budget, true_net, true_delta, estimated_net),
        "synthetic_oracle_upper_bound": evaluate_policy(oracle, costs, budget, true_net, true_delta),
    }
    oracle_value = policies["synthetic_oracle_upper_bound"]["true_expected_incremental_net_value"]
    for metrics in policies.values():
        metrics["regret_vs_synthetic_oracle"] = float(oracle_value - metrics["true_expected_incremental_net_value"])
    if np.all(true_delta == 0.0):
        policies["estimated_uplift_value_greedy"]["exact_null_false_action_fraction"] = float(uplift.sum() / len(frame))
        policies["estimated_uplift_value_greedy"]["exact_null_false_action_spend"] = float(costs[uplift].sum())
    return policies

def run_portfolio_workflow(
    base_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    output_dir: str | Path,
    scenarios: Sequence[str] = DEFAULT_SCENARIOS,
    random_seed: int = 20261212,
    model_seed: int = 42,
    capacity_fraction: float = 0.10,
    budget_fraction: float = 0.10,
    random_policy_replicates: int = 30,
    effect_amplitude: float = 0.035,
) -> dict:
    """Run the applied portfolio demo; never emits production or causal claims."""
    if not 0.0 < capacity_fraction <= 1.0 or not 0.0 < budget_fraction <= 1.0:
        raise ValueError("capacity_fraction and budget_fraction must be in (0, 1]")
    if random_policy_replicates < 1:
        raise ValueError("random_policy_replicates must be at least one")
    names = _validate_inputs(base_splits, historical_train, feature_names)
    scenario_names = tuple(scenarios)
    if not scenario_names or len(set(scenario_names)) != len(scenario_names):
        raise ValueError("scenarios must be non-empty and unique")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    validation_rows = capacity_count = None
    budget_amount = None
    for scenario_index, scenario_name in enumerate(scenario_names):
        generated = generate_scenario_splits(
            base_splits, root / "scenario_data" / scenario_name,
            scenario=scenario_name, random_seed=random_seed + scenario_index,
            effect_amplitude=effect_amplitude,
        )
        train, validation = generated["splits"]["train"], generated["splits"]["val"]
        validation_rows = len(validation)
        capacity = max(1, int(np.floor(len(validation) * capacity_fraction)))
        costs = validation["synthetic_treatment_cost"].to_numpy(dtype=float)
        budget = float(costs.sum() * budget_fraction)
        capacity_count, budget_amount = capacity, budget
        historical_model = HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=80, max_leaf_nodes=7,
            min_samples_leaf=15, l2_regularization=1.0,
            early_stopping=False, random_state=model_seed,
        )
        historical_model.fit(_features(historical_train, names, "historical_train"), historical_train["E"].to_numpy(dtype=int))
        risk_score = historical_model.predict_proba(_features(validation, names, "validation"))[:, 1]
        results[scenario_name] = {}
        for learner_index, learner_name in enumerate(("s", "t")):
            learner = MetaLearner(learner_name, random_state=model_seed + learner_index * 101).fit(
                _features(train, names, "synthetic_train"),
                train["A"].to_numpy(dtype=int), train["Y"].to_numpy(dtype=int),
            )
            predicted_tau = learner.effect(_features(validation, names, "synthetic_validation"))
            truth_tau = validation["true_effect_y1_minus_y0"].to_numpy(dtype=float)
            correlation = None
            if np.ptp(predicted_tau) > 1e-12 and np.ptp(truth_tau) > 1e-12:
                correlation = float(pd.Series(predicted_tau).corr(pd.Series(truth_tau), method="spearman"))
            results[scenario_name][learner_name] = {
                "estimand": "tau(x)=E[Y(1)-Y(0)|X=x]; negative means churn reduction",
                "validation_effect_rmse": float(np.sqrt(np.mean((predicted_tau - truth_tau) ** 2))),
                "validation_effect_rank_correlation": correlation,
                "policies": _policy_set(
                    validation, predicted_tau, risk_score, budget, capacity,
                    random_seed + scenario_index * 1000 + learner_index, random_policy_replicates,
                ),
            }
    report = {
        "status": "synthetic_portfolio_demonstration_only", "decision_grade": False,
        "confirmatory": False, "real_world_causal_claims_supported": False,
        "phase4_integration": False, "evaluation_split": "illustrative_validation_cohort",
        "historical_test_split_evaluated": False, "validation_rows": int(validation_rows),
        "capacity_fraction": float(capacity_fraction), "capacity_count": int(capacity_count),
        "budget_fraction": float(budget_fraction), "budget_amount_synthetic_units": float(budget_amount),
        "random_policy_replicates": int(random_policy_replicates), "random_seed": int(random_seed),
        "model_seed": int(model_seed), "scenario_names": list(scenario_names),
        "feature_names": list(names), "risk_baseline": "historical snapshot churn-risk ranking trained on E",
        "scenarios": results,
        "limitations": [
            "Treatment assignment, outcomes, effects, costs, and value-at-risk are synthetic.",
            "Historical snapshot churn risk is not prospective churn probability or treatment benefit.",
            "Validation was previously used in exploratory work and is not a pristine confirmatory holdout.",
            "The original Phase 1 test split is not evaluated.",
            "The uplift policy is a greedy value-per-cost heuristic, not an exact optimizer.",
            "The synthetic oracle solves the exact binary budget/capacity problem using simulator truth and is not deployable.",
            "Simulator exchangeability does not establish causal identification in real customer data.",
            "Phase 4 remains isolated and receives no estimated Phase 3 effects.",
        ],
    }
    report["artifacts"] = {
        "json": str(root / "portfolio_report.json"),
        "csv": str(root / "policy_comparison.csv"),
        "markdown": str(root / "README.md"),
    }
    write_portfolio_report(report, root)
    return report
