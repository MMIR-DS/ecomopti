"""Phase 4 economic metric compatibility facade.

Legacy uplift×CLV, ROI and synthetic-uncertainty calculations are disabled.
"""
from .engine import Phase4Error
from .economics import (
    EXPECTED_NET_VALUE,
    TREATMENT_COST,
    GROSS_RETAINED_CONTRIBUTION,
)


def compute_risk_adjusted_uplift(*args, **kwargs):
    raise Phase4Error(
        "Risk-adjusted uplift is unavailable: Phase 3 remains NO-GO and no generic "
        "standard error or confidence bound may be synthesized."
    )


def compute_scenario_net_value(*args, **kwargs):
    raise Phase4Error(
        "Legacy uplift×CLV scenario calculations are disabled. Rebuild scenarios "
        "from the canonical six-month p0/p1 economic inputs."
    )


def calculate_roi_metrics(selected_df):
    if not {EXPECTED_NET_VALUE, TREATMENT_COST, GROSS_RETAINED_CONTRIBUTION}.issubset(
        selected_df.columns
    ):
        raise Phase4Error("Expected canonical Phase 4 economic columns.")
    return {
        "selected_count": int(len(selected_df)),
        "total_cost": float(selected_df[TREATMENT_COST].sum()),
        "gross_expected_retained_contribution": float(
            selected_df[GROSS_RETAINED_CONTRIBUTION].sum()
        ),
        "expected_net_value": float(selected_df[EXPECTED_NET_VALUE].sum()),
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
    }
