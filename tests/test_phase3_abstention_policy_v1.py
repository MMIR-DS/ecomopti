from __future__ import annotations

import numpy as np
import pytest

from ecomopti.phase3.research.abstention_policy_v1 import (
    dr_incremental_utility_scores,
    simultaneous_policy_value_bounds,
    select_policy_with_abstention,
)


def test_dr_incremental_utility_score_uses_churn_reduction_sign_and_cost():
    y = np.array([0, 1, 0, 1])
    a = np.array([0, 1, 1, 0])
    e = np.full(4, 0.5)
    mu0 = np.full(4, 0.4)
    mu1 = np.full(4, 0.3)
    scores = dr_incremental_utility_scores(
        y, a, e, mu0, mu1, treatment_value=100, treatment_cost=2
    )
    assert scores.shape == (4,)
    # The score is finite and subtracts the treatment cost from benefit units.
    assert np.isfinite(scores).all()
    assert np.allclose(scores, [-72.0, -132.0, 68.0, 128.0])


def test_simultaneous_bounds_use_bonferroni_family_size():
    scores = {
        "s": np.array([1.0, 1.1, 0.9, 1.0, 1.2]),
        "t": np.array([0.5, 0.6, 0.4, 0.5, 0.6]),
    }
    bounds = simultaneous_policy_value_bounds(scores, confidence_level=0.95)
    assert bounds["s"]["family_size_nonzero_policies"] == 2
    assert bounds["s"]["confidence_level"] == 0.95
    assert bounds["s"]["simultaneous_lcb_per_eligible"] < bounds["s"]["value_estimate_per_eligible"]


@pytest.mark.parametrize("bad_level", [0.5, 1.0, 95])
def test_simultaneous_bounds_reject_invalid_confidence_levels(bad_level):
    with pytest.raises(ValueError):
        simultaneous_policy_value_bounds(
            {"s": np.array([0.1, 0.2, 0.3])},
            confidence_level=bad_level,
        )


def test_dr_scores_reject_misaligned_inputs():
    with pytest.raises(ValueError):
        dr_incremental_utility_scores(
            [0, 1], [0, 1], [0.5], [0.4, 0.4], [0.3, 0.3],
            treatment_value=100, treatment_cost=2,
        )



def test_policy_selection_abstains_when_all_simultaneous_bounds_are_nonpositive():
    bounds = {
        "s": {"simultaneous_lcb_per_eligible": -0.01},
        "t": {"simultaneous_lcb_per_eligible": 0.0},
    }
    assert select_policy_with_abstention(bounds) == "no_action"


def test_policy_selection_chooses_largest_positive_simultaneous_bound():
    bounds = {
        "s": {"simultaneous_lcb_per_eligible": 0.01},
        "t": {"simultaneous_lcb_per_eligible": 0.03},
    }
    assert select_policy_with_abstention(bounds) == "t"
