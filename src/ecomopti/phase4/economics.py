"""Canonical six-month synthetic economics contract for Phase 4.

All value outputs are synthetic value units, not observed currency, revenue,
margin, profit, CLV, or ROI.
"""
import numpy as np
import pandas as pd

from ecomopti.contracts import validate_customer_ids


CUSTOMER_ID = "customerID"
BASE_CHURN = "base_churn_probability"
TREATED_CHURN = "treated_churn_probability"
MONTHLY_CHARGES = "MonthlyCharges"
TREATMENT_COST = "treatment_cost"

ABSOLUTE_CHURN_REDUCTION = "absolute_churn_reduction"
VALUE_AT_RISK = "synthetic_six_month_contribution_at_risk"
GROSS_RETAINED_CONTRIBUTION = "gross_expected_retained_contribution"
EXPECTED_NET_VALUE = "expected_net_value"
BREAK_EVEN_CHURN_REDUCTION = "break_even_absolute_churn_reduction"
POSITIVE_NET_VALUE_ELIGIBLE = "positive_net_value_eligible"
VALUE_UNIT = "synthetic_value_unit"
HORIZON_MONTHS = 6


class EconomicContractError(ValueError):
    """Raised when inputs do not satisfy the approved economic contract."""


def merge_economic_inputs(
    base_customers: pd.DataFrame,
    prediction_artifact: pd.DataFrame,
) -> pd.DataFrame:
    """Join customer context and p0/p1 predictions by exact customer ID.

    Both inputs must contain unique IDs and exactly the same ID set. Prediction
    row order is irrelevant; positional alignment is never used.
    """
    if not isinstance(base_customers, pd.DataFrame) or not isinstance(prediction_artifact, pd.DataFrame):
        raise EconomicContractError("both inputs must be pandas DataFrames")
    if base_customers.empty or prediction_artifact.empty:
        raise EconomicContractError("both inputs must contain at least one row")
    if CUSTOMER_ID not in base_customers.columns or MONTHLY_CHARGES not in base_customers.columns:
        raise EconomicContractError("base customer data must contain customerID and MonthlyCharges")

    prediction_columns = [CUSTOMER_ID, BASE_CHURN, TREATED_CHURN, TREATMENT_COST]
    missing = [column for column in prediction_columns if column not in prediction_artifact.columns]
    if missing:
        raise EconomicContractError("prediction artifact missing required columns: {}".format(missing))

    try:
        base_ids = validate_customer_ids(base_customers[CUSTOMER_ID].tolist())
        prediction_ids = validate_customer_ids(prediction_artifact[CUSTOMER_ID].tolist())
    except (TypeError, ValueError) as exc:
        raise EconomicContractError("invalid customer IDs: {}".format(exc))

    missing_ids = sorted(set(base_ids) - set(prediction_ids))
    extra_ids = sorted(set(prediction_ids) - set(base_ids))
    if missing_ids or extra_ids:
        raise EconomicContractError(
            "customer ID coverage mismatch: {} missing predictions, {} unexpected predictions".format(
                len(missing_ids), len(extra_ids)
            )
        )

    base = base_customers[[CUSTOMER_ID, MONTHLY_CHARGES]].copy()
    predictions = prediction_artifact[prediction_columns].copy()
    base[CUSTOMER_ID] = list(base_ids)
    predictions[CUSTOMER_ID] = list(prediction_ids)
    try:
        merged = base.merge(
            predictions,
            on=CUSTOMER_ID,
            how="left",
            validate="one_to_one",
            sort=False,
            indicator=True,
        )
    except (ValueError, pd.errors.MergeError) as exc:
        raise EconomicContractError("customer-level economic join failed: {}".format(exc))
    if not merged["_merge"].eq("both").all():
        raise EconomicContractError("customer-level economic join is incomplete")
    return merged.drop(columns=["_merge"])


def compute_synthetic_economics(
    customers: pd.DataFrame,
    margin_rate: float,
    horizon_months: int = HORIZON_MONTHS,
) -> pd.DataFrame:
    """Calculate signed six-month synthetic expected retained contribution.

    Definitions:
      p0: churn probability without intervention.
      p1: churn probability with intervention.
      delta_p = p0 - p1; positive values are beneficial.
      M = MonthlyCharges * 6 * margin_rate (synthetic contribution at risk).
      gross = delta_p * M.
      net = gross - treatment_cost.

    This proxy assumes all six monthly contribution periods are at risk when
    churn probability is reduced. A static six-month churn probability does
    not identify churn timing or the number of contribution months retained.
    Outputs are synthetic value units, not observed profit, CLV, or ROI.

    The function deliberately preserves null and harmful effects. It does not
    filter customers, clip effects, infer missing values, or assign defaults.
    """
    if not isinstance(customers, pd.DataFrame):
        raise EconomicContractError("customers must be a pandas DataFrame")
    if customers.empty:
        raise EconomicContractError("customers must contain at least one row")
    if horizon_months != HORIZON_MONTHS:
        raise EconomicContractError("the approved economic horizon is exactly six months")

    try:
        margin = float(margin_rate)
    except (TypeError, ValueError):
        raise EconomicContractError("margin_rate must be a finite synthetic assumption")
    if not np.isfinite(margin) or not 0.0 <= margin <= 1.0:
        raise EconomicContractError("margin_rate must be finite and between 0 and 1")

    required = [
        CUSTOMER_ID,
        BASE_CHURN,
        TREATED_CHURN,
        MONTHLY_CHARGES,
        TREATMENT_COST,
    ]
    missing = [column for column in required if column not in customers.columns]
    if missing:
        raise EconomicContractError("missing required economic columns: {}".format(missing))

    try:
        validate_customer_ids(customers[CUSTOMER_ID].tolist())
    except (TypeError, ValueError) as exc:
        raise EconomicContractError("invalid customer IDs: {}".format(exc))

    result = customers.copy()
    numeric_columns = [BASE_CHURN, TREATED_CHURN, MONTHLY_CHARGES, TREATMENT_COST]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise EconomicContractError("{} must contain only finite numeric values".format(column))

    for column in (BASE_CHURN, TREATED_CHURN):
        if not result[column].between(0.0, 1.0, inclusive="both").all():
            raise EconomicContractError("{} must be within [0, 1]".format(column))

    if (result[MONTHLY_CHARGES] < 0).any():
        raise EconomicContractError("MonthlyCharges cannot be negative")
    if (result[TREATMENT_COST] < 0).any():
        raise EconomicContractError("treatment_cost cannot be negative")

    result[ABSOLUTE_CHURN_REDUCTION] = result[BASE_CHURN] - result[TREATED_CHURN]
    result[VALUE_AT_RISK] = result[MONTHLY_CHARGES] * HORIZON_MONTHS * margin
    result[GROSS_RETAINED_CONTRIBUTION] = (
        result[ABSOLUTE_CHURN_REDUCTION] * result[VALUE_AT_RISK]
    )
    result[EXPECTED_NET_VALUE] = (
        result[GROSS_RETAINED_CONTRIBUTION] - result[TREATMENT_COST]
    )
    contribution = result[VALUE_AT_RISK].to_numpy(dtype=float)
    costs = result[TREATMENT_COST].to_numpy(dtype=float)
    break_even = np.full(len(result), np.inf, dtype=float)
    np.divide(costs, contribution, out=break_even, where=contribution > 0)
    break_even[(contribution == 0) & (costs == 0)] = 0.0
    result[BREAK_EVEN_CHURN_REDUCTION] = break_even
    result[POSITIVE_NET_VALUE_ELIGIBLE] = result[EXPECTED_NET_VALUE] > 0
    result.attrs[VALUE_UNIT] = "synthetic_value_unit"
    result.attrs["horizon_months"] = HORIZON_MONTHS
    result.attrs["margin_rate_assumption"] = margin
    result.attrs["economic_interpretation"] = (
        "Synthetic proxy: MonthlyCharges * 6 * margin_rate assumes all six "
        "monthly contribution periods are at risk; churn timing is not modeled."
    )
    result.attrs["observed_profit_or_clv"] = False
    return result



def summarize_synthetic_eligibility(customers: pd.DataFrame) -> dict:
    """Summarize break-even hurdles and eligible count under supplied assumptions."""
    if not isinstance(customers, pd.DataFrame) or customers.empty:
        raise EconomicContractError("customers must be a non-empty pandas DataFrame")
    required = [BREAK_EVEN_CHURN_REDUCTION, POSITIVE_NET_VALUE_ELIGIBLE]
    missing = [column for column in required if column not in customers.columns]
    if missing:
        raise EconomicContractError("missing eligibility columns: {}".format(missing))
    eligible = customers[POSITIVE_NET_VALUE_ELIGIBLE].astype(bool)
    thresholds = pd.to_numeric(
        customers[BREAK_EVEN_CHURN_REDUCTION], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "positive_net_value_eligible_count": int(eligible.sum()),
        "positive_net_value_eligible_share": float(eligible.mean()),
        "break_even_churn_reduction_median": (
            float(thresholds.median()) if not thresholds.empty else None
        ),
        "break_even_churn_reduction_p90": (
            float(thresholds.quantile(0.90)) if not thresholds.empty else None
        ),
        "interpretation": (
            "Synthetic per-customer hurdle: treatment_cost divided by six-month "
            "contribution at risk; not observed profit, CLV, or ROI."
        ),
    }
