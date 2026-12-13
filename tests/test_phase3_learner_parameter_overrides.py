"""Tests for explicit per-fit causal learner hyperparameter overrides."""
import numpy as np
import pytest

from ecomopti.phase3.research.estimators import (
    HIST_GRADIENT_BOOSTING_PARAMS,
    PROPENSITY_LOGISTIC_PARAMS,
    MetaLearner,
    learner_configuration_manifest,
)


def test_default_configuration_is_unchanged_and_manifested():
    learner = MetaLearner("s", random_state=17)
    assert learner.hist_gradient_boosting_params_ == HIST_GRADIENT_BOOSTING_PARAMS
    assert learner.propensity_logistic_params_ == PROPENSITY_LOGISTIC_PARAMS
    assert learner.propensity_clip_ == (0.05, 0.95)

    manifest = learner_configuration_manifest("dr", random_state=17)
    assert manifest["base_estimator"]["parameters"] == HIST_GRADIENT_BOOSTING_PARAMS
    assert manifest["propensity_estimator"]["parameters"] == PROPENSITY_LOGISTIC_PARAMS
    assert manifest["propensity_clip"] == [0.05, 0.95]


def test_per_fit_overrides_are_applied_and_recorded():
    params = {
        "hist_gradient_boosting": {
            "learning_rate": 0.10,
            "max_iter": 40,
            "max_leaf_nodes": 3,
            "min_samples_leaf": 20,
        },
        "propensity_logistic": {"C": 0.25},
        "propensity_clip": [0.025, 0.975],
    }
    learner = MetaLearner("dr", random_state=19, n_splits=3, learner_params=params)
    assert learner.hist_gradient_boosting_params_["learning_rate"] == 0.10
    assert learner.hist_gradient_boosting_params_["max_iter"] == 40
    assert learner.propensity_logistic_params_["C"] == 0.25
    assert learner.propensity_clip_ == (0.025, 0.975)

    manifest = learner_configuration_manifest(
        "dr", random_state=19, n_splits=3, learner_params=params
    )
    assert manifest["base_estimator"]["parameters"]["learning_rate"] == 0.10
    assert manifest["base_estimator"]["parameters"]["max_iter"] == 40
    assert manifest["propensity_estimator"]["parameters"]["C"] == 0.25
    assert manifest["propensity_clip"] == [0.025, 0.975]


@pytest.mark.parametrize(
    "params",
    [
        {"unknown_group": {"x": 1}},
        {"hist_gradient_boosting": {"not_a_parameter": 1}},
        {"propensity_logistic": {"not_a_parameter": 1}},
        {"propensity_clip": [0.95, 0.05]},
        {"propensity_clip": [0.0, 0.95]},
        {"propensity_clip": [0.05, 1.0]},
    ],
)
def test_invalid_learner_overrides_are_rejected(params):
    with pytest.raises(ValueError):
        MetaLearner("s", learner_params=params)


def test_overridden_s_learner_fits_using_the_supplied_hgb_parameters():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(500, 4))
    a = rng.binomial(1, 0.5, size=len(x))
    probability = 1.0 / (1.0 + np.exp(-(-0.8 + 0.3 * x[:, 0] - 0.1 * a)))
    y = rng.binomial(1, probability)
    learner = MetaLearner(
        "s",
        random_state=29,
        learner_params={
            "hist_gradient_boosting": {
                "learning_rate": 0.08,
                "max_iter": 35,
                "max_leaf_nodes": 5,
                "min_samples_leaf": 12,
            }
        },
    ).fit(x, a, y)
    assert learner.model_.max_iter == 35
    assert learner.model_.max_leaf_nodes == 5
    assert np.isfinite(learner.effect(x[:20])).all()
