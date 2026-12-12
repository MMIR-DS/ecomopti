"""Tests for S/T/X/R/DR learners under a controlled semi-synthetic DGP."""
import numpy as np
import pytest

from ecomopti.phase3.research.estimators import (
    HIST_GRADIENT_BOOSTING_PARAMS,
    PROPENSITY_LOGISTIC_PARAMS,
    MetaLearner,
    SUPPORTED_LEARNERS,
    learner_configuration_manifest,
)


def _data(seed=19, n=1800):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    propensity = 1.0 / (1.0 + np.exp(-(-0.25 + 0.45 * x[:, 0] - 0.25 * x[:, 1])))
    treatment = rng.binomial(1, propensity)
    p0 = 1.0 / (1.0 + np.exp(-(-1.15 + 0.45 * x[:, 0] + 0.20 * x[:, 2])))
    # Negative Y(1)-Y(0) means treatment reduces churn.
    tau = -0.14 + 0.025 * x[:, 1]
    p1 = np.clip(p0 + tau, 0.01, 0.95)
    observed_risk = np.where(treatment == 1, p1, p0)
    outcome = rng.binomial(1, observed_risk)
    return x, treatment, outcome, tau


@pytest.mark.parametrize("kind", SUPPORTED_LEARNERS)
def test_meta_learners_fit_predict_and_preserve_churn_effect_sign(kind):
    x, a, y, true_tau = _data()
    learner = MetaLearner(kind, random_state=23, n_splits=3).fit(x, a, y)
    prediction = learner.effect(x[:250])
    assert prediction.shape == (250,)
    assert np.isfinite(prediction).all()
    assert prediction.mean() < 0.0
    assert learner.diagnostics_["n_control"] + learner.diagnostics_["n_treated"] == len(x)


def test_r_and_dr_learners_report_cross_fitted_nuisance_diagnostics():
    x, a, y, _ = _data()
    for kind in ("r", "dr"):
        learner = MetaLearner(kind, random_state=7, n_splits=3).fit(x, a, y)
        assert 0.0 <= learner.diagnostics_["propensity_clipped_fraction"] <= 1.0
        assert 0.0 < learner.diagnostics_["raw_propensity_min"] < 1.0
        assert 0.0 < learner.diagnostics_["raw_propensity_max"] < 1.0
    assert "r_loss_effective_sample_size" in MetaLearner(
        "r", random_state=7, n_splits=3
    ).fit(x, a, y).diagnostics_
    assert "dr_pseudo_outcome_std" in MetaLearner(
        "dr", random_state=7, n_splits=3
    ).fit(x, a, y).diagnostics_


def test_fit_rejects_invalid_inputs_and_unknown_learner():
    x, a, y, _ = _data(n=500)
    with pytest.raises(ValueError, match="kind"):
        MetaLearner("causal_forest")
    with pytest.raises(ValueError, match="aligned"):
        MetaLearner("t").fit(x, a[:-1], y)
    with pytest.raises(ValueError, match="both binary"):
        MetaLearner("t").fit(x, np.zeros(len(x)), y)
    bad_x = x.copy()
    bad_x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        MetaLearner("s").fit(bad_x, a, y)
    with pytest.raises(ValueError, match="n_splits"):
        MetaLearner("r", n_splits=1)


def test_prediction_rejects_wrong_feature_count_and_unfitted_model():
    x, a, y, _ = _data(n=500)
    learner = MetaLearner("t")
    with pytest.raises(RuntimeError, match="fit"):
        learner.effect(x)
    learner.fit(x, a, y)
    with pytest.raises(ValueError, match="feature count"):
        learner.effect(x[:, :2])



@pytest.mark.parametrize("kind", ("s", "t"))
def test_s_and_t_learners_predict_bounded_outcome_probabilities(kind):
    x, a, y, _ = _data()
    learner = MetaLearner(kind, random_state=31, n_splits=3).fit(x, a, y)
    p0 = learner.predict_outcome(x[:250], treatment=0)
    p1 = learner.predict_outcome(x[:250], treatment=1)
    effect = learner.effect(x[:250])
    assert np.isfinite(p0).all() and np.isfinite(p1).all()
    assert ((p0 >= 0.0) & (p0 <= 1.0)).all()
    assert ((p1 >= 0.0) & (p1 <= 1.0)).all()
    np.testing.assert_allclose(effect, p1 - p0)



@pytest.mark.parametrize("kind", SUPPORTED_LEARNERS)
def test_learner_configuration_manifest_is_explicit_and_reproducible(kind):
    config = learner_configuration_manifest(kind, random_state=123, n_splits=5)
    assert config["learner"] == kind
    assert config["random_state"] == 123
    assert config["estimator_config_version"] == "1.0.0"
    assert config["base_estimator"]["parameters"] == HIST_GRADIENT_BOOSTING_PARAMS
    if kind in {"x", "r", "dr"}:
        assert config["propensity_estimator"]["parameters"] == PROPENSITY_LOGISTIC_PARAMS
        assert config["propensity_clip"] == [0.05, 0.95]
    if kind in {"r", "dr"}:
        assert config["n_splits"] == 5
