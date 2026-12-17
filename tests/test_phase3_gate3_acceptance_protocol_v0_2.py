import pytest

from ecomopti.phase3.research.gate3_acceptance_protocol_v0_2 import (
    holm_adjusted_positive_mean_tests,
    maximum_false_actions,
    minimum_coverage_successes,
)


def test_gate3_1300_replicate_coverage_threshold():
    successes, lower = minimum_coverage_successes(1300, family_size=7)
    assert successes == 1197
    assert lower >= 0.90


def test_gate3_1300_replicate_false_action_threshold():
    events, upper = maximum_false_actions(1300, family_size=3)
    assert events == 48
    assert upper <= 0.05


def test_coverage_threshold_is_minimal():
    successes, _ = minimum_coverage_successes(1300, family_size=7)
    _, previous_lower = minimum_coverage_successes(
        1300, family_size=7, lower_bound_floor=0.9005
    )
    assert successes == 1197
    assert previous_lower >= 0.9005


def test_holm_adjustment_preserves_input_order_and_controls_family():
    result = holm_adjusted_positive_mean_tests(
        [[1.0, 1.1, 0.9, 1.2], [0.1, -0.1, 0.0, 0.05],
         [0.8, 0.9, 1.0, 1.1], [-1.0, -0.9, -1.1, -1.2]]
    )
    assert len(result) == 4
    assert result[0]["positive_value_demonstrated"] is True
    assert result[1]["positive_value_demonstrated"] is False
    assert result[2]["positive_value_demonstrated"] is True
    assert result[3]["positive_value_demonstrated"] is False
    assert all(
        result[i]["holm_adjusted_p_value"] >= result[i]["one_sided_p_value"]
        for i in range(4)
    )


def test_holm_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        holm_adjusted_positive_mean_tests([[1.0, float("nan")]])
