from __future__ import annotations

import numpy as np
import pytest

from ecomopti.phase3.research.nested_training_eval_plugin_variance_benchmark_v1 import (
    plugin_model_based_policy_value_bounds,
)
from ecomopti.phase3.research.abstention_policy_v1 import (
    NUISANCE_PROPENSITY_CLIP,
    simultaneous_policy_value_bounds,
)


def _inputs():
    weights = {
        "s": np.array([1.0, 0.5, 0.0, 0.25]),
        "t": np.array([0.0, 0.25, 1.0, 0.5]),
    }
    scores = {
        "s": np.array([1.0, 2.0, -1.0, 0.5]),
        "t": np.array([-0.5, 0.25, 1.5, 1.0]),
    }
    propensity = np.array([0.20, 0.40, 0.60, 0.80])
    mu0 = np.array([0.20, 0.35, 0.50, 0.65])
    mu1 = np.array([0.10, 0.30, 0.45, 0.55])
    return scores, weights, propensity, mu0, mu1


def test_plugin_bounds_match_fitted_bernoulli_conditional_variance_and_preserve_inference_contract():
    scores, weights, propensity, mu0, mu1 = _inputs()
    result = plugin_model_based_policy_value_bounds(
        scores, weights, propensity, mu0, mu1, treatment_value=80.0,
        confidence_level=0.95,
    )
    baseline = simultaneous_policy_value_bounds(scores, confidence_level=0.95)
    clipped = np.clip(propensity, *NUISANCE_PROPENSITY_CLIP)
    n = len(propensity)
    for name in scores:
        variance = (
            mu0 * (1.0 - mu0) / (1.0 - clipped)
            + mu1 * (1.0 - mu1) / clipped
        )
        expected_se = np.sqrt(
            80.0 ** 2 * np.sum(weights[name] ** 2 * variance) / n ** 2
        )
        assert result[name]["standard_error"] == pytest.approx(expected_se)
        assert result[name]["value_estimate_per_eligible"] == baseline[name]["value_estimate_per_eligible"]
        assert result[name]["critical_value_bonferroni_one_sided"] == baseline[name]["critical_value_bonferroni_one_sided"]
        assert result[name]["simultaneous_lcb_per_eligible"] == pytest.approx(
            baseline[name]["value_estimate_per_eligible"]
            - baseline[name]["critical_value_bonferroni_one_sided"] * expected_se
        )
        assert result[name]["method"] == "plugin_model_based_conditional_variance"
        assert result[name]["variance_inputs"] == ["estimated_propensity", "fitted_mu0", "fitted_mu1"]


def test_plugin_bounds_apply_the_same_propensity_clip_as_the_deployed_aipw_score():
    scores, weights, _, mu0, mu1 = _inputs()
    raw = np.array([0.0, 0.01, 0.99, 1.0])
    clipped = np.clip(raw, *NUISANCE_PROPENSITY_CLIP)
    raw_result = plugin_model_based_policy_value_bounds(
        scores, weights, raw, mu0, mu1, treatment_value=100.0,
    )
    clipped_result = plugin_model_based_policy_value_bounds(
        scores, weights, clipped, mu0, mu1, treatment_value=100.0,
    )
    for name in scores:
        assert raw_result[name]["standard_error"] == pytest.approx(
            clipped_result[name]["standard_error"]
        )


def test_plugin_variance_is_independent_of_fixed_treatment_cost_in_score_mean():
    scores, weights, propensity, mu0, mu1 = _inputs()
    shifted_scores = {name: values - 7.5 * weights[name] for name, values in scores.items()}
    first = plugin_model_based_policy_value_bounds(
        scores, weights, propensity, mu0, mu1, treatment_value=100.0,
    )
    shifted = plugin_model_based_policy_value_bounds(
        shifted_scores, weights, propensity, mu0, mu1, treatment_value=100.0,
    )
    for name in scores:
        assert shifted[name]["standard_error"] == pytest.approx(first[name]["standard_error"])
        assert shifted[name]["value_estimate_per_eligible"] != first[name]["value_estimate_per_eligible"]


def test_plugin_bounds_reject_misaligned_fitted_nuisance_vectors():
    scores, weights, propensity, mu0, mu1 = _inputs()
    with pytest.raises(ValueError, match="align"):
        plugin_model_based_policy_value_bounds(
            scores, weights, propensity[:-1], mu0, mu1, treatment_value=100.0,
        )
