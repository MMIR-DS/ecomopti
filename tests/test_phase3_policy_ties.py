"""Regression tests for row-order-invariant benchmark policy ties."""
import numpy as np
import pandas as pd

from ecomopti.phase3.research.benchmark import _selection_metrics, _top_weights


def test_fractional_cutoff_ties_are_row_order_invariant():
    frame = pd.DataFrame({
        "customerID": ["a", "b", "c", "d", "e"],
        "true_incremental_net_value": [10.0, 20.0, -5.0, 40.0, 50.0],
        "true_delta_p": [0.1, -0.2, 0.3, -0.4, 0.5],
    })
    scores = np.array([10.0, 9.0, 9.0, 9.0, 8.0])

    weights = _top_weights(scores, 2)
    assert np.allclose(weights, [1.0, 1 / 3, 1 / 3, 1 / 3, 0.0])
    assert np.isclose(weights.sum(), 2.0)

    original = _selection_metrics(frame, weights)
    order = np.array([4, 2, 0, 3, 1])
    permuted_frame = frame.iloc[order].reset_index(drop=True)
    permuted_weights = _top_weights(scores[order], 2)
    permuted = _selection_metrics(permuted_frame, permuted_weights)

    for key in (
        "selected_count",
        "selection_fraction",
        "true_incremental_net_value_total",
        "true_incremental_net_value_per_eligible",
        "harmful_treatment_fraction_selected",
    ):
        assert np.isclose(original[key], permuted[key])


def test_positive_only_tie_policy_can_abstain_completely():
    assert np.array_equal(_top_weights(np.array([-3.0, 0.0, -1.0]), 2, positive_only=True), np.zeros(3))
    tied = _top_weights(np.array([2.0, 2.0, 2.0, 2.0]), 2, positive_only=True)
    assert np.allclose(tied, np.full(4, 0.5))
    assert np.isclose(tied.sum(), 2.0)
