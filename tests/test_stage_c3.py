"""Pure-function and small-sample tests for Stage C3 research experiments."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.stage_c3_experiments import (
    diagnose_dr_nuisance,
    evaluate_policy_budgets,
    rescale_relative_effect,
    set_risk_response_rank_correlation,
)


def test_effect_strength_zero_removes_heterogeneity_and_preserves_mean():
    effect = np.array([0.1, 0.2, 0.3, 0.4])
    flat = rescale_relative_effect(effect, 0.0)
    np.testing.assert_allclose(flat, np.full(4, effect.mean()))
    assert flat.mean() == pytest.approx(effect.mean())


def test_effect_strength_sweep_is_finite_and_bounded():
    effect = np.array([0.05, 0.10, 0.20, 0.30])
    for multiplier in (0.0, 0.5, 1.0, 1.5, 2.0):
        result = rescale_relative_effect(effect, multiplier)
        assert np.isfinite(result).all()
        assert (result >= 0).all() and (result <= .80).all()


def test_rank_correlation_ablation_preserves_marginal_effect_distribution():
    p0 = np.array([.08, .12, .15, .20, .24, .30, .35, .39])
    relative = np.array([.12, .42, .22, .51, .18, .35, .28, .47])
    changed, achieved = set_risk_response_rank_correlation(p0, relative, .5)
    np.testing.assert_allclose(np.sort(changed), np.sort(relative))
    assert np.isfinite(achieved)
    assert -1 <= achieved <= 1


def test_policy_budget_evaluation_reports_all_baselines_and_fixed_budget():
    p0 = np.full(4, .20)
    p1 = np.array([.10, .15, .19, .20])
    prediction = p1 - p0
    result = evaluate_policy_budgets(prediction, p0, p1, budgets=(.25, .50))
    assert len(result) == 2
    assert result[0]["budget_realized"] == pytest.approx(.25)
    assert result[0]["model_expected_churn"] == pytest.approx(.175)
    assert result[0]["oracle_expected_churn"] == pytest.approx(.175)
    assert result[0]["risk_only_expected_churn"] == pytest.approx(.19)
    assert result[0]["model_minus_risk"] < 0


def test_policy_budget_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="aligned"):
        evaluate_policy_budgets(np.array([0.]), np.array([.2, .3]), np.array([.1, .2]))
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_policy_budgets(np.array([0.]), np.array([1.1]), np.array([.2]))


def test_dr_diagnostics_capture_raw_propensity_weights_and_residual_terms():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(400, 3))
    e = .25 + .5 / (1 + np.exp(-x[:, 0]))
    a = rng.binomial(1, e)
    p0 = .15 + .03 / (1 + np.exp(-x[:, 1]))
    p1 = p0 - .03 - .01 / (1 + np.exp(-x[:, 2]))
    y = rng.binomial(1, np.where(a == 1, p1, p0))
    frame = pd.DataFrame({
        "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
        "A": a, "Y": y, "true_propensity": e,
        "p0_churn": p0, "p1_churn": p1,
    })
    _, diagnostics = diagnose_dr_nuisance(frame, ["x0", "x1", "x2"], 8, n_splits=3)
    assert diagnostics["dr_pseudo_outcome"]["finite"]
    assert diagnostics["raw_estimated_propensity"]["min"] >= 0
    assert diagnostics["raw_estimated_propensity"]["max"] <= 1
    assert "quantiles" in diagnostics["inverse_probability_weights"]
    assert "treated_residual_correction" in diagnostics
    assert "control_residual_correction" in diagnostics
    assert len(diagnostics["fold_diagnostics"]) == 3
