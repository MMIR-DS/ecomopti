import numpy as np
import pytest

from ecomopti.phase3.research.gate2_v2_variance import (
    aipw_residual_component,
    _mammen_multipliers,
    _wild_bootstrap_critical_values,
    evaluate_conditional_variance_candidates,
    fit_oof_residual_moment_models,
)
from ecomopti.phase3.research.abstention_policy_v1 import (
    deployed_aipw_conditional_policy_standard_error,
    variance_only_policy_value_bounds,
)


def test_aipw_residual_component_matches_deployed_sign_and_clipping():
    y = np.array([1, 0, 1, 0], dtype=int)
    a = np.array([0, 0, 1, 1], dtype=int)
    e = np.array([0.001, 0.4, 0.8, 0.999])
    m0 = np.array([0.2, 0.3, 0.4, 0.5])
    m1 = np.array([0.1, 0.2, 0.3, 0.4])
    clipped = np.clip(e, 0.025, 0.975)
    expected = (1 - a) * (y - m0) / (1 - clipped) - a * (y - m1) / clipped
    np.testing.assert_allclose(
        aipw_residual_component(y, a, e, m0, m1), expected, rtol=0, atol=1e-12
    )


def test_aipw_residual_rejects_misaligned_or_nonbinary_inputs():
    with pytest.raises(ValueError):
        aipw_residual_component([0, 1], [0], [0.5, 0.5], [0.2, 0.2], [0.1, 0.1])
    with pytest.raises(ValueError):
        aipw_residual_component([0, 2], [0, 1], [0.5, 0.5], [0.2, 0.2], [0.1, 0.1])


def test_mammen_multiplier_has_required_first_three_moments():
    rng = np.random.default_rng(73)
    values = _mammen_multipliers(rng, (200_000,))
    assert abs(float(values.mean())) < 0.01
    assert abs(float(np.mean(values**2)) - 1.0) < 0.01
    assert abs(float(np.mean(values**3)) - 1.0) < 0.02


def test_wild_bootstrap_uses_common_seed_and_handles_zero_policy():
    residual = np.linspace(-1.0, 1.0, 80)
    weights = {
        "S": np.linspace(0.0, 1.0, 80),
        "T": np.zeros(80),
    }
    first = _wild_bootstrap_critical_values(
        residual, weights, n_bootstrap=1200, seed=991
    )
    second = _wild_bootstrap_critical_values(
        residual, weights, n_bootstrap=1200, seed=991
    )
    assert first == second
    assert first["S"] > 0.0
    assert first["T"] == 0.0


class _ConstantModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def test_candidate_bounds_preserve_point_estimates_and_candidate_specific_selector():
    n = 100
    y = np.tile([0, 1], n // 2)
    a = np.tile([0, 1], n // 2)
    e = np.full(n, 0.5)
    m0 = np.full(n, 0.2)
    m1 = np.full(n, 0.15)
    X = np.column_stack([np.linspace(0, 1, n), np.ones(n)])
    score = np.linspace(-0.2, 0.3, n)
    weights = {
        "S": np.r_[np.ones(10), np.zeros(n - 10)],
        "T": np.zeros(n),
    }
    models = {
        "mean_model": _ConstantModel(0.0),
        "second_moment_model": _ConstantModel(0.4),
        "training_oof_residual_mean": 0.0,
        "training_oof_residual_second_moment": 0.4,
    }
    result = evaluate_conditional_variance_candidates(
        y_eval=y, treatment_eval=a, propensity_eval=e, mu0_eval=m0, mu1_eval=m1,
        X_eval=X,
        scores_by_policy={"S": score * weights["S"], "T": np.zeros(n)},
        weights_by_policy=weights,
        moment_models=models,
        treatment_value=1.0,
        n_bootstrap=1200,
        bootstrap_seed=18,
    )
    for method in (
        "candidate_a_hc0", "candidate_a_wild_bootstrap", "candidate_b_conditional_moments"
    ):
        assert result[method]["S"]["value_estimate_per_eligible"] == pytest.approx(
            float(np.mean(score * weights["S"]))
        )
        assert result[method]["T"]["value_estimate_per_eligible"] == 0.0
        assert result[method]["T"]["simultaneous_lcb_per_eligible"] == 0.0
    assert result["diagnostics"]["fraction_variance_truncated_at_zero"] == 0.0



def test_disabled_wild_bootstrap_is_reported_as_not_executed():
    n = 100
    X = np.zeros((n, 2))
    weights = {"S": np.r_[np.ones(10), np.zeros(n - 10)]}
    models = {
        "mean_model": _ConstantModel(0.0),
        "second_moment_model": _ConstantModel(0.4),
        "training_oof_residual_mean": 0.0,
        "training_oof_residual_second_moment": 0.4,
    }
    result = evaluate_conditional_variance_candidates(
        y_eval=np.tile([0, 1], n // 2),
        treatment_eval=np.tile([0, 1], n // 2),
        propensity_eval=np.full(n, 0.5),
        mu0_eval=np.full(n, 0.2),
        mu1_eval=np.full(n, 0.15),
        X_eval=X,
        scores_by_policy={"S": np.zeros(n)},
        weights_by_policy=weights,
        moment_models=models,
        treatment_value=1.0,
        n_bootstrap=1200,
        include_wild_bootstrap=False,
    )
    assert result["candidate_a_wild_bootstrap"] is None
    assert "candidate_a_wild_bootstrap" not in result["selected_policy_by_candidate"]
    assert result["diagnostics"]["wild_bootstrap_executed"] is False
    assert result["diagnostics"]["wild_bootstrap_draws"] == 0
    assert result["diagnostics"]["wild_bootstrap_seed"] is None

def test_oof_moment_models_are_training_only_and_predict_finite_values():
    rng = np.random.default_rng(41)
    n = 600
    X = rng.normal(size=(n, 3))
    e = 1.0 / (1.0 + np.exp(-0.3 * X[:, 0]))
    a = rng.binomial(1, e)
    p = np.clip(0.25 + 0.05 * X[:, 1] - 0.04 * a, 0.05, 0.8)
    y = rng.binomial(1, p)
    fitted = fit_oof_residual_moment_models(
        X, a, y, randomized_rate=None, seed=91, n_splits=5
    )
    pred_mean = fitted["mean_model"].predict(X[:25])
    pred_m2 = fitted["second_moment_model"].predict(X[:25])
    assert np.isfinite(pred_mean).all()
    assert np.isfinite(pred_m2).all()
    assert fitted["training_rows"] == n
    assert fitted["n_splits"] == 5
    assert "transport" in fitted["evaluation_nuisance_transport_assumption"]


def test_nested_benchmark_is_confined_to_selection_seed_partition():
    from ecomopti.phase3.research.nested_training_eval_gate2_v2_benchmark import (
        TRAINING_REPLICATE_START,
        N_TRAINING_DRAWS,
        N_EVALUATION_DRAWS,
        derive_nested_seed,
    )

    assert TRAINING_REPLICATE_START == 550
    assert N_TRAINING_DRAWS == 20
    assert N_EVALUATION_DRAWS == 200
    assert TRAINING_REPLICATE_START + N_TRAINING_DRAWS - 1 == 569
    assert TRAINING_REPLICATE_START + N_TRAINING_DRAWS - 1 <= 1849
    seeds = {
        derive_nested_seed(20261215, scenario, replicate, draw, 1)
        for scenario in range(6)
        for replicate in range(TRAINING_REPLICATE_START, TRAINING_REPLICATE_START + N_TRAINING_DRAWS)
        for draw in range(N_EVALUATION_DRAWS)
    }
    assert len(seeds) == 6 * N_TRAINING_DRAWS * N_EVALUATION_DRAWS


def test_oracle_conditional_se_matches_hand_calculation():
    weights = np.array([1.0, 0.5])
    e = np.array([0.4, 0.6])
    m0 = np.array([0.2, 0.3])
    m1 = np.array([0.1, 0.25])
    p0 = np.array([0.3, 0.4])
    p1 = np.array([0.2, 0.1])
    ehat = np.array([0.4, 0.6])
    q0 = p0 * (1 - m0) ** 2 + (1 - p0) * m0**2
    q1 = p1 * (1 - m1) ** 2 + (1 - p1) * m1**2
    mean = (1 - e) * (p0 - m0) / (1 - ehat) - e * (p1 - m1) / ehat
    second = (1 - e) * q0 / (1 - ehat) ** 2 + e * q1 / ehat**2
    variance = np.maximum(second - mean**2, 0)
    expected = np.sqrt(np.sum(weights**2 * variance) / 4)
    actual = deployed_aipw_conditional_policy_standard_error(
        weights, e, ehat, p0, p1, m0, m1, treatment_value=1.0
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_variance_only_bounds_preserve_estimates_and_no_action():
    scores = {"S": np.array([0.1, -0.1, 0.2]), "T": np.zeros(3)}
    weights = {"S": np.array([1.0, 0.0, 1.0]), "T": np.zeros(3)}
    e = np.full(3, 0.5)
    p0 = np.full(3, 0.3)
    p1 = np.full(3, 0.2)
    mu0 = np.full(3, 0.25)
    mu1 = np.full(3, 0.15)
    result = variance_only_policy_value_bounds(
        scores, weights, e, e, p0, p1, mu0, mu1, treatment_value=1.0
    )
    assert result["S"]["value_estimate_per_eligible"] == pytest.approx(
        float(np.mean(scores["S"]))
    )
    assert result["T"]["value_estimate_per_eligible"] == 0.0
    assert result["T"]["standard_error"] == 0.0
    assert result["T"]["simultaneous_lcb_per_eligible"] == 0.0


def test_oracle_conditional_se_rejects_invalid_propensity_and_shapes():
    with pytest.raises(ValueError):
        deployed_aipw_conditional_policy_standard_error(
            [1.0, 1.0], [0.5, 0.5], [0.5], [0.2, 0.2], [0.1, 0.1],
            [0.2, 0.2], [0.1, 0.1], treatment_value=1.0
        )
    with pytest.raises(ValueError):
        deployed_aipw_conditional_policy_standard_error(
            [1.0, 1.0], [0.0, 0.5], [0.5, 0.5], [0.2, 0.2], [0.1, 0.1],
            [0.2, 0.2], [0.1, 0.1], treatment_value=1.0
        )
