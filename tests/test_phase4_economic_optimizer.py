"""Tests for the Stage D synthetic economic optimization contract."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase4.economic_optimizer import (
    BASELINE_RISK,
    CONTRIBUTION_AT_RISK,
    CUSTOMER_ID,
    ESTIMATED_REDUCTION,
    GROSS_VALUE,
    NET_VALUE,
    RISK_SCORE,
    TREATMENT_COST,
    TRUE_NET_VALUE,
    TRUE_REDUCTION,
    EconomicOptimizationError,
    build_economic_candidates,
    greedy_optimizer,
    ilp_optimizer,
    risk_priority_optimizer,
)


def _customers():
    return pd.DataFrame(
        {
            CUSTOMER_ID: ["C1", "C2", "C3", "C4"],
            BASELINE_RISK: [0.20, 0.50, 0.10, 0.30],
            ESTIMATED_REDUCTION: [0.10, 0.01, -0.02, 0.04],
            TRUE_REDUCTION: [0.08, 0.02, -0.01, 0.03],
            "MonthlyCharges": [100.0, 50.0, 200.0, 80.0],
            TREATMENT_COST: [5.0, 2.0, 3.0, 4.0],
        }
    )


def test_economic_formula_and_signed_effects_are_preserved():
    result = build_economic_candidates(_customers(), margin_rate=0.30)
    assert result.loc[0, CONTRIBUTION_AT_RISK] == pytest.approx(180.0)
    assert result.loc[0, GROSS_VALUE] == pytest.approx(18.0)
    assert result.loc[0, NET_VALUE] == pytest.approx(13.0)
    assert result.loc[2, ESTIMATED_REDUCTION] == pytest.approx(-0.02)
    assert result.loc[2, NET_VALUE] < 0
    assert result.loc[2, TRUE_NET_VALUE] < 0
    assert result.attrs["economic_contract"]["value_unit"] == "synthetic_value_units"
    assert result.attrs["economic_contract"]["true_effect_used_for_selection"] is False


def test_true_effect_is_evaluation_only_and_does_not_change_selection_values():
    original = _customers()
    first = build_economic_candidates(original, margin_rate=0.30)
    altered = original.copy()
    altered[TRUE_REDUCTION] = [-0.02, 0.03, 0.01, -0.01]
    second = build_economic_candidates(altered, margin_rate=0.30)
    np.testing.assert_allclose(first[NET_VALUE], second[NET_VALUE])
    assert not np.allclose(first[TRUE_NET_VALUE], second[TRUE_NET_VALUE])


def test_direct_contribution_at_risk_does_not_accept_margin_rate_too():
    frame = _customers().drop(columns=["MonthlyCharges"])
    frame[CONTRIBUTION_AT_RISK] = [180.0, 90.0, 360.0, 144.0]
    result = build_economic_candidates(frame)
    assert result[CONTRIBUTION_AT_RISK].tolist() == [180.0, 90.0, 360.0, 144.0]
    with pytest.raises(EconomicOptimizationError, match="Do not provide margin_rate"):
        build_economic_candidates(frame, margin_rate=0.3)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda d: d.assign(customerID=["C1", "C1", "C3", "C4"]), "unique"),
        (lambda d: d.assign(customerID=["C1", None, "C3", "C4"]), "null"),
        (lambda d: d.assign(baseline_churn_probability=[0.0, 0.5, 0.1, 0.3]), "strictly"),
        (lambda d: d.assign(estimated_absolute_churn_reduction=[0.2, 0.01, -0.02, 0.04]), "invalid treated"),
        (lambda d: d.assign(treatment_cost=[5.0, -2.0, 3.0, 4.0]), "cannot be negative"),
        (lambda d: d.assign(MonthlyCharges=[100.0, np.nan, 200.0, 80.0]), "finite numeric"),
    ],
)
def test_invalid_customer_inputs_fail_closed(mutator, message):
    with pytest.raises(EconomicOptimizationError, match=message):
        build_economic_candidates(mutator(_customers()), margin_rate=0.3)


def test_input_dataframe_is_not_mutated():
    source = _customers()
    before = source.copy(deep=True)
    build_economic_candidates(source, margin_rate=0.3)
    pd.testing.assert_frame_equal(source, before)


def test_greedy_respects_budget_and_customer_cap_and_never_claims_optimality():
    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    selected, metrics = greedy_optimizer(candidates, budget=9.0, max_customers=1)
    assert len(selected) <= 1
    assert selected[TREATMENT_COST].sum() <= 9.0
    assert metrics["budget_slack"] >= -1e-9
    assert metrics["optimality_proven"] is False
    assert metrics["value_unit"] == "synthetic_value_units"


def test_risk_priority_is_independent_of_estimated_treatment_effect():
    first = build_economic_candidates(_customers(), margin_rate=0.3)
    altered = _customers()
    altered[ESTIMATED_REDUCTION] = [0.01, 0.10, -0.01, -0.02]
    second = build_economic_candidates(altered, margin_rate=0.3)
    selected_a, _ = risk_priority_optimizer(first, budget=7.0, max_customers=1)
    selected_b, _ = risk_priority_optimizer(second, budget=7.0, max_customers=1)
    assert selected_a[CUSTOMER_ID].tolist() == selected_b[CUSTOMER_ID].tolist()
    assert selected_a[CUSTOMER_ID].tolist() == ["C2"]


def test_ilp_matches_exhaustive_enumeration_on_small_instance():
    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    budget = 9.0
    cap = 2
    selected, metrics = ilp_optimizer(candidates, budget=budget, max_customers=cap)
    best = 0.0
    for size in range(cap + 1):
        for indices in itertools.combinations(range(len(candidates)), size):
            subset = candidates.iloc[list(indices)]
            if subset[TREATMENT_COST].sum() <= budget + 1e-9:
                best = max(best, float(subset[NET_VALUE].sum()))
    assert metrics["solver_status"] == "Optimal"
    assert metrics["optimality_proven"] is True
    assert metrics["feasible_solution_available"] is True
    assert metrics["predicted_incremental_net_value"] == pytest.approx(best)
    assert selected[TREATMENT_COST].sum() <= budget + 1e-9
    assert len(selected) <= cap


def test_ilp_can_choose_no_action_when_all_candidates_have_negative_value():
    frame = _customers()
    frame[ESTIMATED_REDUCTION] = [-0.01, -0.02, -0.03, -0.01]
    candidates = build_economic_candidates(frame, margin_rate=0.3)
    selected, metrics = ilp_optimizer(candidates, budget=100.0)
    assert selected.empty
    assert metrics["solver_status"] == "Optimal"
    assert metrics["optimality_proven"] is True
    assert metrics["predicted_incremental_net_value"] == pytest.approx(0.0)


def test_budget_and_capacity_arguments_are_validated():
    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    with pytest.raises(EconomicOptimizationError, match="budget"):
        greedy_optimizer(candidates, budget=-1)
    with pytest.raises(EconomicOptimizationError, match="max_customers"):
        greedy_optimizer(candidates, budget=10, max_customers=-1)


def test_policy_benchmark_compares_risk_random_and_oracle_without_uplift_connection():
    from ecomopti.phase4.economic_optimizer import compare_policy_benchmarks

    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    first = compare_policy_benchmarks(
        candidates, budget=9.0, max_customers=2, random_draws=1000, seed=91
    )
    second = compare_policy_benchmarks(
        candidates, budget=9.0, max_customers=2, random_draws=1000, seed=91
    )
    assert first["protocol"]["uplift_policy_status"] == (
        "disconnected_pending_validated_prediction_artifact"
    )
    assert first["oracle"]["optimality_proven"] is True
    assert first["oracle"]["is_proven_upper_bound"] is True
    assert first["oracle"]["true_synthetic_net_value"] >= (
        first["risk_priority"]["true_synthetic_net_value"]
    )
    assert first["oracle"]["true_synthetic_net_value"] >= (
        first["random_feasible"]["max_true_synthetic_net_value"]
    )
    assert first["random_feasible"] == second["random_feasible"]
    assert first["random_feasible"]["distribution_interval_95_percentile"][0] <= (
        first["random_feasible"]["distribution_interval_95_percentile"][1]
    )


def test_policy_benchmark_rejects_fewer_than_one_thousand_random_draws():
    from ecomopti.phase4.economic_optimizer import compare_policy_benchmarks

    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    with pytest.raises(EconomicOptimizationError, match="at least 1000"):
        compare_policy_benchmarks(candidates, budget=9.0, random_draws=999)


def test_risk_priority_tie_break_does_not_consult_uplift_estimates():
    frame = pd.DataFrame(
        {
            CUSTOMER_ID: ["C1", "C2"],
            BASELINE_RISK: [0.50, 0.50],
            ESTIMATED_REDUCTION: [0.10, 0.01],
            TRUE_REDUCTION: [0.05, 0.02],
            "MonthlyCharges": [50.0, 50.0],
            TREATMENT_COST: [2.0, 2.0],
        }
    )
    first = build_economic_candidates(frame, margin_rate=0.3)
    changed = frame.copy()
    changed[ESTIMATED_REDUCTION] = [0.01, 0.10]
    second = build_economic_candidates(changed, margin_rate=0.3)
    selected_a, _ = risk_priority_optimizer(first, budget=2.0, max_customers=1)
    selected_b, _ = risk_priority_optimizer(second, budget=2.0, max_customers=1)
    assert selected_a[CUSTOMER_ID].tolist() == ["C1"]
    assert selected_b[CUSTOMER_ID].tolist() == ["C1"]


def test_greedy_selection_preserves_customer_alignment_with_nondefault_index():
    candidates = build_economic_candidates(_customers(), margin_rate=0.3)
    candidates.index = [101, 205, 309, 413]
    selected, _ = greedy_optimizer(candidates, budget=9.0, max_customers=2)
    assert set(selected[CUSTOMER_ID]).issubset(set(candidates[CUSTOMER_ID]))
    assert selected[CUSTOMER_ID].is_unique
