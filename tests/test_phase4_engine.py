"""Integration and optimizer tests for the contract-first Phase 4 engine."""
import hashlib
from itertools import product

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase4 import engine
from ecomopti.phase4.engine import (
    Phase4Error,
    evaluate_random_baseline,
    greedy_optimize,
    ilp_optimize,
    risk_only_baseline,
    load_economic_population,
    run_phase4,
)
from ecomopti.phase4.economics import (
    EXPECTED_NET_VALUE,
    TREATMENT_COST,
    GROSS_RETAINED_CONTRIBUTION,
)


def _population():
    return pd.DataFrame(
        {
            "customerID": ["A", "B", "C", "D"],
            TREATMENT_COST: [4.0, 5.0, 2.0, 3.0],
            GROSS_RETAINED_CONTRIBUTION: [12.0, 11.0, 1.0, 7.0],
            EXPECTED_NET_VALUE: [8.0, 6.0, -1.0, 4.0],
        }
    )


def test_greedy_respects_budget_and_capacity_and_excludes_negative_net_value():
    selected, metrics = greedy_optimize(_population(), budget=8.0, max_customers=2)
    assert selected["customerID"].tolist() == ["A", "D"]
    assert metrics["total_cost"] == pytest.approx(7.0)
    assert metrics["expected_net_value"] == pytest.approx(12.0)
    assert metrics["budget_feasible"] is True
    assert metrics["optimality_proven"] is False
    assert metrics["solver_status"] == "APPROXIMATE"


def test_greedy_keeps_zero_and_negative_rows_in_input_but_does_not_select_them():
    data = _population()
    selected, _ = greedy_optimize(data, budget=100.0)
    assert len(data) == 4
    assert "C" not in selected["customerID"].tolist()


def test_optimizer_rejects_invalid_budget_and_duplicate_ids():
    with pytest.raises(Phase4Error, match="budget"):
        greedy_optimize(_population(), budget=-1)
    data = _population()
    data.loc[1, "customerID"] = "A"
    with pytest.raises(Phase4Error, match="unique"):
        greedy_optimize(data, budget=10)


def test_optimizer_rejects_inconsistent_gross_and_net_values():
    data = _population()
    data.loc[0, EXPECTED_NET_VALUE] += 1.0
    with pytest.raises(Phase4Error, match="must equal gross_expected_retained_contribution"):
        greedy_optimize(data, budget=10.0)


def test_ilp_proves_optimum_and_respects_constraints():
    pytest.importorskip("pulp")
    selected, metrics = ilp_optimize(_population(), budget=8.0, max_customers=2)
    assert set(selected["customerID"]) == {"A", "D"}
    assert metrics["optimality_proven"] is True
    assert metrics["solver_status"] == "Optimal"
    assert metrics["solver_solution_status"] == "Optimal Solution Found"
    assert metrics["relative_gap_tolerance_requested"] == 0.0
    assert metrics["expected_net_value"] == pytest.approx(12.0)


def test_ilp_matches_exhaustive_enumeration_on_small_random_instances():
    pytest.importorskip("pulp")
    rng = np.random.default_rng(20261211)
    for n in range(4, 8):
        for _ in range(3):
            costs = rng.integers(1, 9, size=n).astype(float)
            gross_values = rng.integers(0, 20, size=n).astype(float)
            net_values = gross_values - costs
            budget = float(rng.integers(4, 18))
            max_customers = int(rng.integers(1, n + 1))
            data = pd.DataFrame({
                "customerID": ["S{}".format(i) for i in range(n)],
                TREATMENT_COST: costs,
                GROSS_RETAINED_CONTRIBUTION: gross_values,
                EXPECTED_NET_VALUE: net_values,
            })

            selected, exact = ilp_optimize(
                data, budget=budget, max_customers=max_customers
            )
            feasible_values = [
                float(sum(net_values[i] * choice[i] for i in range(n)))
                for choice in product((0, 1), repeat=n)
                if sum(costs[i] * choice[i] for i in range(n)) <= budget + 1e-8
                and sum(choice) <= max_customers
            ]
            exhaustive_optimum = max(feasible_values)
            assert exact["optimality_proven"] is True
            assert exact["expected_net_value"] == pytest.approx(exhaustive_optimum)
            assert exact["budget_feasible"] is True
            assert len(selected) <= max_customers

            greedy, approximation = greedy_optimize(
                data, budget=budget, max_customers=max_customers
            )
            assert approximation["budget_feasible"] is True
            assert approximation["expected_net_value"] <= exhaustive_optimum + 1e-8
            assert len(greedy) <= max_customers


def test_random_baseline_is_reproducible_and_feasible():
    first = evaluate_random_baseline(_population(), budget=8.0, repetitions=25, seed=7)
    second = evaluate_random_baseline(_population(), budget=8.0, repetitions=25, seed=7)
    assert first == second
    assert first["repetitions"] == 25


def _write_artifact(path, ids):
    return pd.DataFrame(
        {
            "customerID": ids,
            "base_churn_probability": [0.3, 0.2],
            "treated_churn_probability": [0.2, 0.25],
            "treatment_cost": [4.0, 3.0],
            "artifact_type": ["synthetic_six_month_p0_p1"] * 2,
            "estimand": ["six_month_churn_probability"] * 2,
            "horizon_months": [6, 6],
            "split": ["val", "val"],
            "source_commit": ["abc123"] * 2,
            "truth_status": ["known_synthetic_truth"] * 2,
        }
    ).to_csv(path, index=False)


def test_loader_joins_by_id_and_rejects_phase3_legacy_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SPLITS_DIR", tmp_path)
    pd.DataFrame(
        {"customerID": ["C1", "C2"], "MonthlyCharges": [100.0, 50.0]}
    ).to_csv(tmp_path / "val.csv", index=False)
    artifact = tmp_path / "predictions.csv"
    _write_artifact(artifact, ["C2", "C1"])
    population = load_economic_population(str(artifact), "val", 0.25)
    rows = population.set_index("customerID")
    assert rows.loc["C1", "base_churn_probability"] == pytest.approx(0.2)
    assert rows.loc["C2", "base_churn_probability"] == pytest.approx(0.3)
    assert rows.loc["C1", EXPECTED_NET_VALUE] == pytest.approx(-10.5)

    legacy = tmp_path / "legacy.csv"
    pd.DataFrame({"customerID": ["C1"], "tau_hat": [0.2]}).to_csv(legacy, index=False)
    with pytest.raises(Phase4Error, match="missing required fields"):
        load_economic_population(str(legacy), "val", 0.25)


def test_loader_rejects_wrong_split_and_missing_customer_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SPLITS_DIR", tmp_path)
    pd.DataFrame(
        {"customerID": ["C1", "C2"], "MonthlyCharges": [100.0, 50.0]}
    ).to_csv(tmp_path / "val.csv", index=False)
    artifact = tmp_path / "predictions.csv"
    _write_artifact(artifact, ["C1", "C3"])
    with pytest.raises(ValueError, match="coverage mismatch"):
        load_economic_population(str(artifact), "val", 0.25)


def test_phase4_workflow_fails_closed_without_explicit_prediction_artifact():
    from ecomopti.phase4.build import run_optimization_workflow
    with pytest.raises(ValueError, match="requires --predictions-artifact"):
        run_optimization_workflow(split="val", budget=100.0, margin_rate=0.25)


def test_full_phase4_run_writes_selection_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SPLITS_DIR", tmp_path / "splits")
    monkeypatch.setattr(engine, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(engine, "REPORTS_DIR", tmp_path / "reports")
    engine.SPLITS_DIR.mkdir()
    pd.DataFrame(
        {"customerID": ["C1", "C2"], "MonthlyCharges": [100.0, 50.0]}
    ).to_csv(engine.SPLITS_DIR / "val.csv", index=False)
    artifact = tmp_path / "predictions.csv"
    _write_artifact(artifact, ["C1", "C2"])
    report = run_phase4(str(artifact), "val", 100.0, 0.25, random_repetitions=10)
    assert report["status"] == "ENGINEERING_SIMULATION_COMPLETE"
    assert report["decision_grade"] is False
    assert report["phase3_policy_status"] == "NO_GO"
    assert report["source_commit"] == "abc123"
    assert report["prediction_artifact_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert report["oracle_upper_bound"]["method"] == "oracle_upper_bound"
    assert report["oracle_upper_bound"]["optimality_proven"] is True
    assert (tmp_path / "data" / "selected_val_oracle_upper_bound.csv").is_file()
    assert (tmp_path / "reports" / "economic_optimization_val.json").is_file()



def test_risk_only_baseline_uses_base_risk_and_remains_budget_feasible():
    data = _population()
    data["base_churn_probability"] = [0.10, 0.90, 0.80, 0.70]
    selected, metrics = risk_only_baseline(data, budget=5.0)
    assert selected["customerID"].tolist() == ["B"]
    assert metrics["budget_feasible"] is True
    assert metrics["method"] == "risk_only"



def test_random_baseline_respects_optional_customer_capacity():
    data = _population()
    result = evaluate_random_baseline(
        data, budget=100.0, repetitions=20, seed=11, max_customers=1
    )
    # Every randomized feasible allocation can contain at most one item;
    # the average value cannot exceed the maximum single-row net value.
    assert result["mean_expected_net_value"] <= data[EXPECTED_NET_VALUE].max()



def test_optimizer_rejects_nonfinite_economic_values():
    data = _population()
    data.loc[0, EXPECTED_NET_VALUE] = float("nan")
    with pytest.raises(Phase4Error, match="finite numeric"):
        greedy_optimize(data, budget=10.0)


def test_ilp_nonoptimal_solver_status_fails_without_greedy_fallback(monkeypatch):
    pulp = pytest.importorskip("pulp")
    monkeypatch.setattr(
        pulp.LpProblem,
        "solve",
        lambda self, solver=None: pulp.LpStatusNotSolved,
    )
    with pytest.raises(Phase4Error, match="No fallback was performed"):
        ilp_optimize(_population(), budget=8.0)


def test_ilp_feasible_but_unproven_solution_is_not_reported_as_optimal(monkeypatch):
    pulp = pytest.importorskip("pulp")

    def feasible_incumbent_without_proof(problem, solver=None):
        # Reproduce the PuLP 2.x distinction: problem status can say Optimal
        # while the solution status only identifies an integer-feasible incumbent.
        problem.sol_status = pulp.LpSolutionIntegerFeasible
        for variable in problem.variables():
            variable.varValue = 0
        return pulp.LpStatusOptimal

    monkeypatch.setattr(pulp.LpProblem, "solve", feasible_incumbent_without_proof)
    with pytest.raises(Phase4Error, match="did not prove optimality"):
        ilp_optimize(_population(), budget=8.0)


def test_risk_only_baseline_rejects_invalid_baseline_probabilities():
    data = _population()
    data["base_churn_probability"] = [0.1, 1.2, 0.3, 0.4]
    with pytest.raises(Phase4Error, match="within"):
        risk_only_baseline(data, budget=10.0)



def test_phase4_rejects_legacy_model_and_scenario_options():
    from ecomopti.phase4.build import run_optimization_workflow
    with pytest.raises(ValueError, match="model_hint"):
        run_optimization_workflow(
            split="val", model_hint="ensemble", budget=10, margin_rate=0.25,
            prediction_artifact="truth.csv"
        )
    with pytest.raises(ValueError, match="scenario flags"):
        run_optimization_workflow(
            split="val", budget=10, margin_rate=0.25,
            prediction_artifact="truth.csv", run_scenarios=True
        )


def test_budget_sweep_requires_explicit_budget_values():
    from ecomopti.phase4.evaluator import run_budget_sweep
    with pytest.raises(Phase4Error, match="explicit non-empty budget list"):
        run_budget_sweep(_population())



def test_greedy_handles_zero_cost_positive_value_without_division_warning():
    data = _population()
    data.loc[0, TREATMENT_COST] = 0.0
    data.loc[0, GROSS_RETAINED_CONTRIBUTION] = data.loc[0, EXPECTED_NET_VALUE]
    selected, metrics = greedy_optimize(data, budget=0.0)
    assert selected["customerID"].tolist() == ["A"]
    assert metrics["total_cost"] == 0.0
    assert metrics["expected_net_value"] == 8.0
