"""Unit tests for independent Stage C3 capacity confirmation."""
import pytest

from ecomopti.phase3.stage_c3_confirmation import (
    primary_policy_rule_pass,
    select_capacity_from_validation,
    student_t_interval,
)


def _summary(lower, upper):
    return {"model_minus_risk": {"ci95_student_t": [lower, upper]}}


def test_student_t_interval_is_finite_and_uses_seed_sample():
    result = student_t_interval([-0.10, -0.12, -0.09, -0.11, -0.13])
    assert result["n_seeds"] == 5
    assert result["ci95_student_t"][0] < result["mean"] < result["ci95_student_t"][1]
    assert result["ci95_student_t"][1] < 0


def test_capacity_selection_uses_validation_mean_and_deterministic_tie_break():
    rows = []
    values = {
        7: [-0.01, -0.02, -0.03],
        15: [-0.02, -0.02, -0.02],
        31: [0.01, 0.02, 0.03],
    }
    for capacity, deltas in values.items():
        for seed, delta in enumerate(deltas):
            rows.append({
                "capacity": capacity,
                "seed": seed,
                "model_minus_risk": delta,
            })
    selected, means = select_capacity_from_validation(rows)
    assert selected == 7
    assert means[7] == pytest.approx(-0.02)


def test_capacity_selection_rejects_unpaired_seed_sets():
    rows = [
        {"capacity": 7, "seed": 1, "model_minus_risk": -0.1},
        {"capacity": 7, "seed": 2, "model_minus_risk": -0.2},
        {"capacity": 15, "seed": 1, "model_minus_risk": -0.1},
        {"capacity": 31, "seed": 1, "model_minus_risk": -0.1},
    ]
    with pytest.raises(ValueError, match="same selection seeds"):
        select_capacity_from_validation(rows)


def test_primary_policy_rule_requires_both_validation_and_test():
    assert primary_policy_rule_pass(
        _summary(-0.003, -0.001),
        _summary(-0.004, -0.002),
    )
    assert not primary_policy_rule_pass(
        _summary(-0.003, -0.001),
        _summary(-0.002, 0.001),
    )
    assert not primary_policy_rule_pass(
        _summary(-0.002, 0.001),
        _summary(-0.004, -0.002),
    )
