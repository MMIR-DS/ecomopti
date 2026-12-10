"""Canonical six-month synthetic economics contract for Phase 4.

All value outputs are synthetic value units, not observed currency, revenue,
margin, profit, CLV, or ROI.
"""
from typing import Any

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
VALUE_UNIT = "synthetic_value_unit"
HORIZON_MONTHS = 6


class EconomicContractError(ValueError):
    """Raised when inputs do not satisfy the approved economic contract."""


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
    result.attrs[VALUE_UNIT] = "synthetic_value_unit"
    result.attrs["horizon_months"] = HORIZON_MONTHS
    result.attrs["margin_rate_assumption"] = margin
    return result
