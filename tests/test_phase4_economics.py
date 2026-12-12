"""Tests for the approved Phase 4 six-month synthetic economics contract."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase4.economics import (
    ABSOLUTE_CHURN_REDUCTION,
    BREAK_EVEN_CHURN_REDUCTION,
    POSITIVE_NET_VALUE_ELIGIBLE,
    BASE_CHURN,
    EXPECTED_NET_VALUE,
    GROSS_RETAINED_CONTRIBUTION,
    MONTHLY_CHARGES,
    TREATED_CHURN,
    TREATMENT_COST,
    VALUE_AT_RISK,
    EconomicContractError,
    compute_synthetic_economics,
    summarize_synthetic_eligibility,
)


def _customers():
    return pd.DataFrame(
        {
            "customerID": ["C1", "C2", "C3"],
            BASE_CHURN: [0.30, 0.20, 0.10],
            TREATED_CHURN: [0.20, 0.20, 0.15],
            MONTHLY_CHARGES: [100.0, 80.0, 50.0],
            TREATMENT_COST: [10.0, 5.0, 2.0],
        }
    )


def test_six_month_economics_uses_approved_equations_and_cost_once():
    result = compute_synthetic_economics(_customers(), margin_rate=0.25)

    # M = MonthlyCharges * 6 * 0.25
    np.testing.assert_allclose(result[VALUE_AT_RISK], [150.0, 120.0, 75.0])
    np.testing.assert_allclose(result[ABSOLUTE_CHURN_REDUCTION], [0.10, 0.0, -0.05])
    np.testing.assert_allclose(result[GROSS_RETAINED_CONTRIBUTION], [15.0, 0.0, -3.75])
    np.testing.assert_allclose(result[EXPECTED_NET_VALUE], [5.0, -5.0, -5.75])
    assert result.attrs["synthetic_value_unit"] == "synthetic_value_unit"
    assert result.attrs["horizon_months"] == 6


def test_harmful_and_null_effects_are_preserved_without_clipping_or_filtering():
    result = compute_synthetic_economics(_customers(), margin_rate=0.25)
    assert len(result) == 3
    assert result.loc[1, ABSOLUTE_CHURN_REDUCTION] == pytest.approx(0.0)
    assert result.loc[2, ABSOLUTE_CHURN_REDUCTION] == pytest.approx(-0.05)
    assert result.loc[2, GROSS_RETAINED_CONTRIBUTION] < 0


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"customerID": ["C1", "C1", "C3"]}, "customer IDs"),
        ({BASE_CHURN: [1.1, 0.2, 0.1]}, "within"),
        ({TREATED_CHURN: [-0.1, 0.2, 0.15]}, "within"),
        ({MONTHLY_CHARGES: [100.0, np.nan, 50.0]}, "finite"),
        ({TREATMENT_COST: [10.0, -1.0, 2.0]}, "cannot be negative"),
    ],
)
def test_invalid_inputs_fail_explicitly(changes, message):
    data = _customers()
    for column, values in changes.items():
        data[column] = values
    with pytest.raises(EconomicContractError, match=message):
        compute_synthetic_economics(data, margin_rate=0.25)


def test_missing_columns_fail_instead_of_being_filled():
    data = _customers().drop(columns=[TREATMENT_COST])
    with pytest.raises(EconomicContractError, match="missing required"):
        compute_synthetic_economics(data, margin_rate=0.25)


@pytest.mark.parametrize("margin", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_margin_assumption_fails(margin):
    with pytest.raises(EconomicContractError, match="margin_rate"):
        compute_synthetic_economics(_customers(), margin_rate=margin)


def test_only_approved_six_month_horizon_is_accepted():
    with pytest.raises(EconomicContractError, match="exactly six"):
        compute_synthetic_economics(_customers(), margin_rate=0.25, horizon_months=12)


def test_input_frame_is_not_mutated():
    data = _customers()
    original = data.copy(deep=True)
    compute_synthetic_economics(data, margin_rate=0.25)
    pd.testing.assert_frame_equal(data, original)



def test_prediction_rows_are_joined_by_customer_id_not_position():
    from ecomopti.phase4.economics import merge_economic_inputs

    base = pd.DataFrame(
        {"customerID": ["C1", "C2"], MONTHLY_CHARGES: [100.0, 50.0]}
    )
    predictions = pd.DataFrame(
        {
            "customerID": ["C2", "C1"],
            BASE_CHURN: [0.2, 0.3],
            TREATED_CHURN: [0.1, 0.25],
            TREATMENT_COST: [4.0, 3.0],
        }
    )
    merged = merge_economic_inputs(base, predictions)
    values = merged.set_index("customerID")
    assert values.loc["C1", BASE_CHURN] == pytest.approx(0.3)
    assert values.loc["C2", BASE_CHURN] == pytest.approx(0.2)


def test_prediction_id_coverage_must_be_exact():
    from ecomopti.phase4.economics import merge_economic_inputs

    base = pd.DataFrame(
        {"customerID": ["C1", "C2"], MONTHLY_CHARGES: [100.0, 50.0]}
    )
    predictions = pd.DataFrame(
        {
            "customerID": ["C1", "C3"],
            BASE_CHURN: [0.3, 0.2],
            TREATED_CHURN: [0.2, 0.1],
            TREATMENT_COST: [3.0, 4.0],
        }
    )
    with pytest.raises(EconomicContractError, match="coverage mismatch"):
        merge_economic_inputs(base, predictions)


def test_prediction_ids_must_be_unique():
    from ecomopti.phase4.economics import merge_economic_inputs

    base = pd.DataFrame(
        {"customerID": ["C1", "C2"], MONTHLY_CHARGES: [100.0, 50.0]}
    )
    predictions = pd.DataFrame(
        {
            "customerID": ["C1", "C1"],
            BASE_CHURN: [0.3, 0.2],
            TREATED_CHURN: [0.2, 0.1],
            TREATMENT_COST: [3.0, 4.0],
        }
    )
    with pytest.raises(EconomicContractError, match="invalid customer IDs"):
        merge_economic_inputs(base, predictions)



def test_break_even_and_positive_net_value_eligibility_are_explicit():
    result = compute_synthetic_economics(_customers(), margin_rate=0.50)
    np.testing.assert_allclose(
        result[BREAK_EVEN_CHURN_REDUCTION],
        [10.0 / 300.0, 5.0 / 240.0, 2.0 / 150.0],
    )
    assert result[POSITIVE_NET_VALUE_ELIGIBLE].tolist() == [True, False, False]
    summary = summarize_synthetic_eligibility(result)
    assert summary["positive_net_value_eligible_count"] == 1
    assert summary["positive_net_value_eligible_share"] == pytest.approx(1 / 3)
    assert summary["break_even_churn_reduction_median"] == pytest.approx(5 / 240)
    assert summary["interpretation"].startswith("Synthetic per-customer hurdle")
