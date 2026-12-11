"""Tests for the exploratory Phase 3 meta-learner benchmark runner."""
import json

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.benchmark import (
    run_meta_learner_benchmark,
    run_meta_learner_benchmark_suite,
)
from ecomopti.phase3.research.scenarios import generate_scenario_splits


def _base_splits(n=650):
    result = {}
    for split_index, name in enumerate(("train", "val", "test")):
        rng = np.random.default_rng(310 + split_index)
        tenure = rng.uniform(1.0, 72.0, n)
        charges = rng.uniform(20.0, 120.0, n)
        monthly = rng.binomial(1, 0.45, n)
        p0 = 0.08 + 0.20 / (1.0 + np.exp(-(
            -0.8 + 0.018 * (charges - 70.0) - 0.012 * (tenure - 36.0)
        )))
        propensity = 0.15 + 0.55 / (1.0 + np.exp(-(
            -0.3 + 0.012 * (charges - 70.0) + 0.01 * (36.0 - tenure)
        )))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "tenure": tenure,
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "true_propensity": propensity,
            "true_p0": p0,
            "synthetic_value_at_risk": charges * 1.8,
            "synthetic_treatment_cost": np.full(n, 0.5),
        })
    return result


def _historical_train(base):
    train = base["train"].loc[
        :, ["customerID", "tenure", "MonthlyCharges", "Contract_Month-to-month"]
    ].copy()
    logits = (
        -1.0 + 0.025 * (train["MonthlyCharges"] - 70.0)
        - 0.018 * (train["tenure"] - 36.0)
        + 0.25 * train["Contract_Month-to-month"]
    )
    probability = 1.0 / (1.0 + np.exp(-logits))
    rng = np.random.default_rng(771)
    train["E"] = rng.binomial(1, probability)
    assert train["E"].nunique() == 2
    return train


def _evaluation_splits(scenario):
    """The benchmark contract receives no test split at all."""
    return {name: scenario["splits"][name] for name in ("train", "val")}


def test_benchmark_compares_fixed_suite_and_uses_historical_e_only_for_risk(tmp_path):
    base = _base_splits()
    scenario = generate_scenario_splits(
        base, tmp_path / "scenario", scenario="mixed_benefit_harm",
        random_seed=2026,
    )
    output_path = tmp_path / "benchmark.json"
    report = run_meta_learner_benchmark(
        _evaluation_splits(scenario),
        _historical_train(base),
        scenario["manifest"]["source_feature_names"],
        capacity_fractions=(0.05, 0.10),
        random_seed=19,
        random_policy_replicates=4,
        n_splits=3,
        output_path=output_path,
        scenario_manifest=scenario["manifest"],
    )
    assert set(report["learners"]) == {"s", "t", "x", "r", "dr"}
    assert report["decision_grade"] is False
    assert report["confirmatory"] is False
    assert report["model_selection_performed"] is False
    assert report["risk_only_baseline"]["training_label"] == "historical E"
    assert report["risk_only_baseline"]["uses_true_p0"] is False
    assert output_path.exists()
    saved = json.loads(output_path.read_text())
    assert saved["benchmark_status"] == "exploratory_validation_only_test_split_contaminated"
    assert saved["evaluation_split"] == "validation"
    assert saved["test_split_evaluated"] is False

    for learner in report["learners"].values():
        assert "cate_rmse_pehe" in learner["validation"]["effect_metrics"]
        diagnostics = learner["validation"]["effect_metrics"]
        assert diagnostics["predicted_effect_std"] >= 0.0
        assert diagnostics["predicted_effect_p01"] <= diagnostics["predicted_effect_p99"]
        assert 0.0 <= diagnostics["predicted_net_value_positive_fraction"] <= 1.0
        capacity = learner["validation"]["policy_comparison"]["0.050000"]
        assert capacity["capacity_count"] >= 1
        assert set(capacity["policies"]) == {
            "no_action", "random_capacity_limited", "risk_only", "cate_policy",
            "oracle_upper_bound",
        }
        assert capacity["policies"]["no_action"]["true_incremental_net_value_total"] == 0.0
        assert capacity["policies"]["oracle_upper_bound"]["true_incremental_net_value_total"] >= -1e-10


def test_exact_null_reports_false_action_rate_and_oracle_no_action(tmp_path):
    base = _base_splits()
    scenario = generate_scenario_splits(
        base, tmp_path / "null", scenario="exact_null", random_seed=5
    )
    report = run_meta_learner_benchmark(
        _evaluation_splits(scenario), _historical_train(base),
        scenario["manifest"]["source_feature_names"],
        capacity_fractions=(0.10,),
        random_seed=3,
        random_policy_replicates=3,
        n_splits=3,
    )
    for learner in report["learners"].values():
        policies = learner["validation"]["policy_comparison"]["0.100000"]["policies"]
        assert policies["oracle_upper_bound"]["selected_count"] == 0
        assert "exact_null_false_action_fraction" in policies["cate_policy"]
        effect_diagnostics = learner["validation"]["effect_metrics"]
        assert effect_diagnostics["true_effect_std"] == 0.0
        assert effect_diagnostics["predicted_effect_std"] >= 0.0


def test_benchmark_rejects_any_test_split_input(tmp_path):
    base = _base_splits()
    scenario = generate_scenario_splits(
        base, tmp_path / "scenario", scenario="constant_benefit", random_seed=12
    )
    with pytest.raises(ValueError, match="test is excluded"):
        run_meta_learner_benchmark(
            scenario["splits"],
            _historical_train(base),
            scenario["manifest"]["source_feature_names"],
            capacity_fractions=(0.1,),
            n_splits=3,
        )


def test_benchmark_rejects_truth_features_and_misaligned_risk_training_ids(tmp_path):
    base = _base_splits()
    scenario = generate_scenario_splits(
        base, tmp_path / "scenario", scenario="constant_benefit", random_seed=12
    )
    historical = _historical_train(base)
    with pytest.raises(ValueError, match="forbidden"):
        run_meta_learner_benchmark(
            _evaluation_splits(scenario), historical,
            [*scenario["manifest"]["source_feature_names"], "true_p0"],
            capacity_fractions=(0.1,),
            n_splits=3,
        )
    wrong_ids = historical.copy()
    wrong_ids.loc[0, "customerID"] = "not-a-train-customer"
    with pytest.raises(ValueError, match="IDs must exactly match"):
        run_meta_learner_benchmark(
            _evaluation_splits(scenario), wrong_ids,
            scenario["manifest"]["source_feature_names"],
            capacity_fractions=(0.1,),
            n_splits=3,
        )

def test_multiseed_suite_keeps_seed_axes_and_writes_replicate_reports(tmp_path):
    base = _base_splits(n=360)
    report = run_meta_learner_benchmark_suite(
        base,
        _historical_train(base),
        ["tenure", "MonthlyCharges", "Contract_Month-to-month"],
        scenarios=("smooth_heterogeneous",),
        random_seeds=(5, 6),
        parameter_seeds=(7,),
        model_seeds=(11,),
        capacity_fractions=(0.10,),
        output_dir=tmp_path / "suite",
        random_policy_replicates=2,
        n_splits=3,
    )
    assert report["decision_grade"] is False
    assert report["confirmatory"] is False
    assert report["total_replicates"] == 2
    assert report["seed_design"]["random_assignment_outcome_seeds"] == [5, 6]
    assert report["seed_design"]["parameter_seeds"] == [7]
    assert report["seed_design"]["model_algorithm_seeds"] == [11]
    assert len(report["replicate_files"]) == 2
    for replicate in report["replicate_files"]:
        assert (tmp_path / "suite" / replicate["benchmark_file"]).exists()
        assert (tmp_path / "suite" / replicate["scenario_manifest_file"]).exists()
    summary = report["summary_across_replicates"]["smooth_heterogeneous"]["s"]
    assert summary["validation_effect_metrics"]["cate_rmse_pehe"]["n"] == 2
    assert (tmp_path / "suite" / "suite_summary.json").exists()


from ecomopti.phase3.portfolio.policy import evaluate_policy, greedy_budget_selection, synthetic_oracle_selection


def test_portfolio_policy_enforces_budget_capacity_and_oracle_bound():
    costs = np.array([4.0, 3.0, 2.0, 5.0])
    values = np.array([8.0, 6.0, 3.0, -1.0])
    budget, capacity = 7.0, 2
    greedy = greedy_budget_selection(values, costs, budget, capacity, positive_only=True)
    oracle = synthetic_oracle_selection(values, costs, budget, capacity)
    assert greedy.sum() <= capacity
    assert costs[greedy].sum() <= budget + 1e-8
    assert oracle.sum() <= capacity
    assert costs[oracle].sum() <= budget + 1e-8
    assert values[oracle].sum() >= values[greedy].sum() - 1e-8


def test_portfolio_policy_exact_null_metrics():
    costs = np.array([2.0, 2.0, 2.0])
    selected = greedy_budget_selection(np.array([0.5, 0.1, -0.1]), costs, 4.0, 2, positive_only=True)
    metrics = evaluate_policy(selected, costs, 4.0, np.zeros(3), np.zeros(3), np.zeros(3))
    assert metrics["budget_feasible"]
    assert metrics["true_expected_incremental_net_value"] == 0.0
    assert metrics["spend"] == 4.0
    assert selected.sum() == 2


def test_portfolio_runner_rejects_truth_leakage():
    from ecomopti.phase3.portfolio.runner import _features
    frame = pd.DataFrame({"tenure": [1.0, 2.0], "true_p0": [0.1, 0.2]})
    with pytest.raises(ValueError, match="forbidden"):
        _features(frame, ["tenure", "true_p0"], "test")


def test_portfolio_runner_writes_caveated_reports_and_respects_both_constraints(tmp_path):
    from ecomopti.phase3.portfolio import run_portfolio_workflow

    base = _base_splits(n=360)
    historical = _historical_train(base)
    report = run_portfolio_workflow(
        base,
        historical,
        ["tenure", "MonthlyCharges", "Contract_Month-to-month"],
        output_dir=tmp_path / "portfolio",
        scenarios=("exact_null",),
        random_seed=27,
        model_seed=13,
        capacity_fraction=0.10,
        budget_fraction=0.10,
        random_policy_replicates=2,
    )
    assert report["decision_grade"] is False
    assert report["confirmatory"] is False
    assert report["historical_test_split_evaluated"] is False
    for learner in ("s", "t"):
        policies = report["scenarios"]["exact_null"][learner]["policies"]
        assert policies["synthetic_oracle_upper_bound"]["selected_count"] == 0
        assert policies["estimated_uplift_value_greedy"]["exact_null_false_action_fraction"] >= 0
        assert policies["estimated_uplift_value_greedy"]["budget_feasible"]
        assert policies["historical_snapshot_churn_risk"]["budget_feasible"]
    assert (tmp_path / "portfolio" / "portfolio_report.json").exists()
    assert (tmp_path / "portfolio" / "policy_comparison.csv").exists()
    assert (tmp_path / "portfolio" / "README.md").exists()
