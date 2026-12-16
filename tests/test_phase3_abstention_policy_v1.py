from __future__ import annotations

# Development-only abstention pilot regression tests.

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.abstention_policy_v1 import (
    _derive_seed,
    _summarize_oracle_policy,
    conditional_randomization_max_t_test,
    dr_incremental_utility_scores,
    deployed_aipw_conditional_policy_standard_error,
    variance_only_policy_value_bounds,
    model_based_conditional_policy_standard_error,
    oracle_conditional_policy_standard_error,
    residual_ipw_second_moment_policy_standard_error,
    simultaneous_policy_value_bounds,
    simultaneous_policy_value_bounds_multiplier,
    select_policy_with_abstention,
)
from ecomopti.phase3.research import abstention_policy_v1 as pilot
from ecomopti.phase3.research.estimators import MetaLearner, SUPPORTED_LEARNERS
from threadpoolctl import threadpool_limits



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



def test_multiplier_max_t_bounds_are_reproducible_and_simultaneous():
    scores = {
        "s": np.array([0.4, 0.2, 0.7, -0.1, 0.5, 0.3]),
        "t": np.array([0.1, 0.3, 0.2, 0.0, 0.4, 0.2]),
        "x": np.array([0.2, 0.1, 0.6, -0.2, 0.3, 0.4]),
    }
    first = simultaneous_policy_value_bounds_multiplier(
        scores, confidence_levels=(0.90, 0.95), n_bootstrap=2000, random_state=123
    )
    second = simultaneous_policy_value_bounds_multiplier(
        scores, confidence_levels=(0.90, 0.95), n_bootstrap=2000, random_state=123
    )
    assert first == second
    assert first["metadata"]["method"] == "gaussian_multiplier_max_t"
    assert first["metadata"]["shared_multipliers_across_policies"] is True
    assert first["metadata"]["n_bootstrap"] == 2000
    for level in ("0.9", "0.95"):
        assert set(first["bounds_by_confidence"][level]) == {"s", "t", "x"}
        assert (
            first["bounds_by_confidence"][level]["s"]["family_size_nonzero_policies"]
            == 3
        )
        assert (
            first["bounds_by_confidence"][level]["s"]["simultaneous_lcb_per_eligible"]
            <= first["bounds_by_confidence"][level]["s"]["value_estimate_per_eligible"]
        )


def test_multiplier_max_t_handles_zero_variance_policy_scores():
    scores = {
        "no_effect": np.zeros(20, dtype=float),
        "variable": np.linspace(-1.0, 1.0, 20),
    }
    result = simultaneous_policy_value_bounds_multiplier(
        scores, confidence_levels=(0.95,), n_bootstrap=1000, random_state=321
    )
    bound = result["bounds_by_confidence"]["0.95"]["no_effect"]
    assert bound["zero_variance"] is True
    assert bound["standard_error"] == 0.0
    assert bound["simultaneous_lcb_per_eligible"] == 0.0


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



def test_development_pilot_is_sample_split_and_drops_phase1_targets(
    tmp_path, monkeypatch
):
    covariates = pd.DataFrame({
        "customerID": [f"customer-{i}" for i in range(80)],
        "E": np.zeros(80, dtype=int),
        "T": np.ones(80, dtype=int),
        "Churn": ["No"] * 80,
        "feature_a": np.linspace(-1.0, 1.0, 80),
        "feature_b": np.linspace(1.0, -1.0, 80),
    })
    config_path = tmp_path / "selected.json"
    learner_configurations = {
        kind: {
            "hist_gradient_boosting": None,
            "propensity_logistic": None,
            "propensity_clip": None,
        }
        for kind in ("s", "t", "x", "r", "dr")
    }
    config_path.write_text(
        __import__("json").dumps({
            "confirmatory": False,
            "decision_grade": False,
            "learner_configurations": learner_configurations,
        }),
        encoding="utf-8",
    )
    calibration_columns = []

    def fake_calibration(features, config, *, id_column):
        calibration_columns.append(tuple(features.columns))
        assert not {"E", "T", "Churn"}.intersection(features.columns)
        from types import SimpleNamespace
        return SimpleNamespace(
            source_feature_sha256="calibration-feature-hash",
            feature_mean=np.zeros(2),
            feature_scale=np.ones(2),
            assignment_intercept=None,
        )

    def fake_generate(features, config, *, id_column, calibration):
        assert not {"E", "T", "Churn"}.intersection(features.columns)
        rng = np.random.default_rng(config.seed)
        n = len(features)
        factual = features.drop(columns=[id_column]).reset_index(drop=True).copy()
        factual.insert(0, "unit_id", features[id_column].astype(str).to_numpy())
        factual["A"] = rng.binomial(1, 0.35, size=n)
        factual["Y"] = rng.binomial(1, 0.35, size=n)
        delta = (
            np.zeros(n, dtype=float)
            if config.effect_regime == "exact_null"
            else np.full(n, 0.03, dtype=float)
        )
        p0 = np.full(n, 0.35, dtype=float)
        p1 = p0 - delta
        oracle = pd.DataFrame({
            "true_propensity": np.full(n, 0.35, dtype=float),
            "true_p0": p0,
            "true_p1": p1,
            "true_delta_p": delta,
            "hidden_u": np.zeros(n, dtype=float),
            "true_incremental_net_value": delta * config.treatment_value - config.treatment_cost,
        })
        return {
            "factual": factual,
            "oracle": oracle,
            "manifest": {
                "factual_sha256": f"factual-{config.seed}",
                "oracle_sha256": f"oracle-{config.seed}",
            },
        }

    class FakeLearner:
        def __init__(self, kind, random_state=42, learner_params=None):
            self.kind = kind

        def fit(self, X, A, Y):
            assert X.shape[0] == len(A) == len(Y)
            return self

        def effect(self, X):
            return np.full(len(X), -0.05, dtype=float)

    def fake_nuisance(X, A, Y, *, randomized_rate, seed):
        def predict(X_eval):
            e = np.full(len(X_eval), randomized_rate or 0.35, dtype=float)
            return e, np.full(len(X_eval), 0.35), np.full(len(X_eval), 0.30)
        return predict

    monkeypatch.setattr(pilot, "fit_simulator_calibration", fake_calibration)
    monkeypatch.setattr(pilot, "generate_causal_dataset", fake_generate)
    monkeypatch.setattr(pilot, "MetaLearner", FakeLearner)
    monkeypatch.setattr(pilot, "_fit_policy_nuisance", fake_nuisance)

    output_path = tmp_path / "pilot.json"
    report = pilot.run_abstention_policy_pilot(
        covariates,
        id_column="customerID",
        selected_config_path=config_path,
        replicates=2,
        replicate_start=50,
        confidence_levels=(0.95,),
        output_path=output_path,
    )
    assert len(calibration_columns) == 12
    assert all("customerID" in columns for columns in calibration_columns)
    assert report["protocol_version"] == "1.9.1"
    assert report["replicate_index_start"] == 50
    assert report["replicate_index_stop_exclusive"] == 52
    assert report["seed_design"]["replicate_index_start"] == 50
    assert report["seed_design"]["replicate_index_stop_exclusive"] == 52
    assert {row["replicate"] for row in report["replicate_results"]} == {50, 51}
    assert report["seed_design"]["parameter_axis"] == "fixed_by_scenario_registry"
    assert report["seed_design"]["parameter_uncertainty_assessed"] is False
    assert "cpu_feature_controls" in report["runtime_versions"]
    assert report["primary_confidence_level"] == 0.95
    assert report["primary_null_replicates"] == 4
    assert report["exact_null_conditional_randomization"]["replicates"] == 4
    assert report["exact_null_conditional_randomization"]["n_draws_per_replicate"] == 1999
    assert (
        report["multiplier_bootstrap_settings"]["method"]
        == "gaussian_multiplier_max_t"
    )
    assert report["multiplier_bootstrap_settings"]["n_bootstrap"] == 9999
    assert len(report["replicate_results"]) == 6 * 2
    assert report["validation_generated"] is False
    assert report["locked_test_generated"] is False
    assert all(row["training_evaluation_ids_disjoint"] for row in report["replicate_results"])
    assert all(
        row["nuisance_diagnostics"]["used_for_policy_selection"] is False
        for row in report["replicate_results"]
    )
    assert all(
        set(row["nuisance_calibration_diagnostics"]) == {
            "propensity",
            "outcome_control",
            "outcome_treated",
            "outcome_oracle_reliability",
        }
        and set(row["policy_score_diagnostics"]) == set(SUPPORTED_LEARNERS)
        and all(
            "score_skewness" in row["policy_score_diagnostics"][kind]
            and "top_1pct_squared_deviation_share" in row["policy_score_diagnostics"][kind]
            and "sample_to_oracle_conditional_se_ratio" in row["policy_score_diagnostics"][kind]
            for kind in SUPPORTED_LEARNERS
        )
        for row in report["replicate_results"]
    )
    assert all(
        (row["conditional_randomization_test"] is not None)
        == bool(row["exact_null"])
        for row in report["replicate_results"]
    )
    assert all(
        "negative_net_value_fraction_selected" in row["selected_policy_oracle"]
        and "oracle_conditional_variance_diagnostics" in row["nuisance_diagnostics"]
        for row in report["replicate_results"]
    )
    assert all(
        row["reproducibility_hashes"]["policy_predictions_sha256"]
        and row["reproducibility_hashes"]["calibration_parameters_sha256"]
        and row["reproducibility_hashes"]["nuisance_predictions_sha256"]
        and row["reproducibility_hashes"]["calibration_config_sha256"]
        and row["reproducibility_hashes"]["seed_manifest_sha256"]
        for row in report["replicate_results"]
    )
    assert "oracle_nuisance_lower_bound_coverage_by_confidence_and_scenario" in report
    assert "multiplier_lower_bound_coverage_by_confidence_and_scenario" in report
    assert "joint_lower_bound_coverage_by_confidence_and_scenario" in report
    assert "multiplier_joint_lower_bound_coverage_by_confidence_and_scenario" in report
    assert report["conditional_variance_method_names"] == [
        "model_based_plugin",
        "residual_ipw_second_moment",
        "oracle_conditional_benchmark",
    ]
    assert "conditional_variance_method_summary_by_confidence_and_scenario" in report
    assert all(
        row["reproducibility_hashes"]["multiplier_max_t_sha256"]
        and row["reproducibility_hashes"]["conditional_variance_standard_errors_sha256"]
        and row["candidate_policy_bounds_multiplier"]
        and set(row["candidate_policy_bounds_conditional_variance"]) == {
            "model_based_plugin",
            "residual_ipw_second_moment",
            "oracle_conditional_benchmark",
        }
        and all(
            set(bounds) == set(SUPPORTED_LEARNERS)
            for bounds in row["candidate_policy_bounds_conditional_variance"].values()
        )
        and row["selected_policy"] == select_policy_with_abstention(
            row["candidate_policy_bounds"]
        )
        and row["selected_policy_multiplier"] in {"no_action", *SUPPORTED_LEARNERS}
        and row["seed_manifest"]["training_data_seed"]
        != row["seed_manifest"]["evaluation_data_seed"]
        for row in report["replicate_results"]
    )
    assert output_path.is_file()






def test_model_based_conditional_policy_standard_error_matches_formula():
    weights = np.array([1.0, 0.5])
    propensity = np.array([0.25, 0.5])
    mu0 = np.array([0.2, 0.4])
    mu1 = np.array([0.3, 0.5])
    variance_delta = (
        mu0 * (1 - mu0) / (1 - propensity)
        + mu1 * (1 - mu1) / propensity
    )
    expected = np.sqrt(np.sum(weights ** 2 * 100.0 ** 2 * variance_delta) / 4)
    observed = model_based_conditional_policy_standard_error(
        weights, propensity, mu0, mu1, treatment_value=100.0
    )
    assert observed == pytest.approx(expected)


def test_residual_ipw_second_moment_policy_standard_error_matches_formula():
    weights = np.array([1.0, 0.5])
    treatment = np.array([0, 1])
    outcome = np.array([1, 0])
    propensity = np.array([0.25, 0.5])
    mu0 = np.array([0.2, 0.4])
    mu1 = np.array([0.3, 0.5])
    residual_second_moment = (
        (1 - treatment) * (outcome - mu0) ** 2 / (1 - propensity) ** 2
        + treatment * (outcome - mu1) ** 2 / propensity ** 2
    )
    expected = np.sqrt(
        np.sum(weights ** 2 * 100.0 ** 2 * residual_second_moment) / 4
    )
    observed = residual_ipw_second_moment_policy_standard_error(
        weights, treatment, outcome, propensity, mu0, mu1,
        treatment_value=100.0,
    )
    assert observed == pytest.approx(expected)


def test_exact_null_conditional_randomization_max_t_is_reproducible():
    rng = np.random.default_rng(7021)
    n = 240
    propensity = 0.15 + 0.65 * rng.uniform(size=n)
    p0 = 0.25 + 0.2 * rng.uniform(size=n)
    outcome = rng.binomial(1, p0)
    treatment = rng.binomial(1, propensity)
    weights = {
        "policy_a": np.r_[np.ones(24), np.zeros(n - 24)],
        "policy_b": np.r_[np.zeros(n - 24), np.ones(24)],
    }
    first = conditional_randomization_max_t_test(
        outcome, treatment, propensity, p0, p0, weights,
        treatment_value=100.0, treatment_cost=2.0,
        n_draws=999, random_state=77,
    )
    second = conditional_randomization_max_t_test(
        outcome, treatment, propensity, p0, p0, weights,
        treatment_value=100.0, treatment_cost=2.0,
        n_draws=999, random_state=77,
    )
    assert first == second
    assert first["null_hypothesis"] == "sharp_no_effect"
    assert first["variance_source"] == "exact_conditional_randomization_variance_given_X_and_Y"
    assert first["active_policy_count"] == 2
    assert 0.0 <= first["p_value"] <= 1.0
    assert len(first["max_t_sha256"]) == 64


def test_conditional_randomization_rejects_non_null_oracle_means():
    with pytest.raises(ValueError, match="sharp no-effect"):
        conditional_randomization_max_t_test(
            [0, 1, 0], [0, 1, 0], [0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4], [0.1, 0.2, 0.3],
            {"policy": [1.0, 0.0, 0.0]},
            treatment_value=100.0, treatment_cost=2.0,
            n_draws=999, random_state=1,
        )


def test_oracle_conditional_policy_standard_error_matches_formula():
    weights = np.array([1.0, 0.5])
    propensity = np.array([0.25, 0.5])
    p0 = np.array([0.2, 0.4])
    p1 = np.array([0.2, 0.4])
    variance_delta = p0 * (1 - p0) / (1 - propensity) + p1 * (1 - p1) / propensity
    expected = np.sqrt(np.sum(weights ** 2 * 100.0 ** 2 * variance_delta) / 4)
    observed = oracle_conditional_policy_standard_error(
        weights, propensity, p0, p1, treatment_value=100.0
    )
    assert observed == pytest.approx(expected)


def test_oracle_policy_reports_economic_loss_separately_from_effect_harm():
    from types import SimpleNamespace

    oracle = pd.DataFrame({
        "true_delta_p": [0.0, 0.0, 0.02],
        "true_incremental_net_value": [-2.0, -2.0, 0.0],
    })
    result = _summarize_oracle_policy(
        np.array([1.0, 1.0, 0.0]), oracle, SimpleNamespace()
    )
    assert result["harmful_fraction_selected"] == 0.0
    assert result["negative_net_value_fraction_selected"] == 1.0
    assert result["true_expected_incremental_value_total"] == -4.0


def test_seed_derivation_is_deterministic_and_stream_separated():
    stream_ids = (0, 1, 2, 3, 100, 101, 102, 103, 104, 200, 201)
    first = [
        _derive_seed(20261215, 2, 7, stream_id)
        for stream_id in stream_ids
    ]
    second = [
        _derive_seed(20261215, 2, 7, stream_id)
        for stream_id in stream_ids
    ]
    assert first == second
    assert len(set(first)) == len(stream_ids)


def test_meta_learners_reproduce_predictions_with_fixed_seed():
    rng = np.random.default_rng(20261213)
    X = rng.normal(size=(360, 4))
    A = rng.binomial(1, 0.4, size=360)
    logits = -0.3 + 0.5 * X[:, 0] + A * (-0.2 + 0.1 * X[:, 1])
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    Y = rng.binomial(1, probabilities)

    with threadpool_limits(limits=1):
        for kind in SUPPORTED_LEARNERS:
            first = MetaLearner(kind, random_state=12345)
            second = MetaLearner(kind, random_state=12345)
            first.fit(X, A, Y)
            second.fit(X, A, Y)
            first_predictions = first.effect(X)
            second_predictions = second.effect(X)
            assert np.array_equal(first_predictions, second_predictions), kind


def test_probability_diagnostics_include_factual_scores_and_oracle_calibration():
    predicted = np.array([0.1, 0.2, 0.8, 0.9])
    observed = np.array([0, 0, 1, 1])
    reference = np.array([0.15, 0.25, 0.75, 0.85])
    result = pilot._binary_probability_diagnostics(predicted, observed, reference)
    assert result["n"] == 4
    assert result["brier_score_factual"] == pytest.approx(0.025)
    assert result["log_loss_factual"] > 0.0
    assert result["oracle_mae"] == pytest.approx(0.05)
    assert result["oracle_rmse"] == pytest.approx(0.05)
    assert len(result["oracle_reliability_bins"]) == 4
    assert len(result["factual_reliability_bins"]) == 4


def test_policy_score_diagnostics_measure_tail_concentration_and_se_ratios():
    result = pilot._policy_score_distribution_diagnostics(
        np.array([-1.0, 1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0, 0.0]),
        true_value=-0.5,
        plugin_se=0.5,
        residual_second_moment_se=0.6,
        oracle_conditional_se=0.4,
    )
    assert result["effective_selected_sample_size"] == pytest.approx(2.0)
    assert result["score_skewness"] == pytest.approx(0.0)
    assert result["top_1pct_squared_deviation_share"] == pytest.approx(0.5)
    # A row's contribution to the sample mean is centered_i / n.
    # Standardize it by the SE of the mean, not by the SE alone.
    expected = 1.0 / (len(np.array([-1.0, 1.0, 0.0, 0.0])) * result["score_sample_standard_error"])
    assert result["max_absolute_standardized_contribution"] == pytest.approx(expected)
    assert result["sample_to_plugin_se_ratio"] == pytest.approx(
        result["score_sample_standard_error"] / 0.5
    )
    assert result["sample_to_oracle_conditional_se_ratio"] == pytest.approx(
        result["score_sample_standard_error"] / 0.4
    )


def test_deployed_aipw_variance_uses_joint_residual_covariance_and_preserves_point_estimate():
    base_weights = np.array([0.8, 0.3, 1.0, 0.0])
    e_true = np.array([0.20, 0.40, 0.65, 0.80])
    e_hat = np.array([0.25, 0.35, 0.55, 0.75])
    p0 = np.array([0.30, 0.40, 0.50, 0.60])
    p1 = np.array([0.20, 0.35, 0.55, 0.45])
    mu0 = np.array([0.25, 0.48, 0.42, 0.55])
    mu1 = np.array([0.22, 0.31, 0.50, 0.52])
    treatment_value = 80.0
    outcome = np.array([0, 1, 1, 0])
    treatment = np.array([0, 1, 0, 1])
    dr_scores = dr_incremental_utility_scores(
        outcome, treatment, e_hat, mu0, mu1,
        treatment_value=treatment_value, treatment_cost=3.5,
    )
    policy_weights = {
        name: base_weights * factor
        for name, factor in zip(("s", "t", "x", "r", "dr"), (1.0, 0.9, 0.8, 0.7, 0.6))
    }
    weighted_scores = {
        name: weights * dr_scores for name, weights in policy_weights.items()
    }
    original_bounds = simultaneous_policy_value_bounds(
        weighted_scores, confidence_level=0.95
    )

    q0 = p0 * (1.0 - mu0) ** 2 + (1.0 - p0) * mu0 ** 2
    q1 = p1 * (1.0 - mu1) ** 2 + (1.0 - p1) * mu1 ** 2
    residual_mean = (
        (1.0 - e_true) * (p0 - mu0) / (1.0 - e_hat)
        - e_true * (p1 - mu1) / e_hat
    )
    residual_second_moment = (
        (1.0 - e_true) * q0 / (1.0 - e_hat) ** 2
        + e_true * q1 / e_hat ** 2
    )
    exact_variance = residual_second_moment - residual_mean ** 2
    expected_se = np.sqrt(
        treatment_value ** 2
        * np.sum(policy_weights["s"] ** 2 * exact_variance)
        / len(base_weights) ** 2
    )

    benchmark_bounds = variance_only_policy_value_bounds(
        weighted_scores,
        policy_weights,
        e_true,
        e_hat,
        p0,
        p1,
        mu0,
        mu1,
        treatment_value=treatment_value,
        confidence_level=0.95,
    )

    for name in weighted_scores:
        assert benchmark_bounds[name]["value_estimate_per_eligible"] == (
            original_bounds[name]["value_estimate_per_eligible"]
        )
        assert benchmark_bounds[name]["critical_value_bonferroni_one_sided"] == (
            original_bounds[name]["critical_value_bonferroni_one_sided"]
        )
        assert benchmark_bounds[name]["family_size_nonzero_policies"] == 5
    assert benchmark_bounds["s"]["standard_error"] == pytest.approx(expected_se)
    assert benchmark_bounds["s"]["simultaneous_lcb_per_eligible"] == pytest.approx(
        original_bounds["s"]["value_estimate_per_eligible"]
        - original_bounds["s"]["critical_value_bonferroni_one_sided"] * expected_se
    )


def test_deployed_aipw_variance_does_not_mutate_nuisance_predictions_or_hashes():
    weights = np.array([1.0, 0.5, 0.0])
    e_true = np.array([0.3, 0.5, 0.7])
    e_hat = np.array([0.25, 0.45, 0.75])
    mu0 = np.array([0.2, 0.4, 0.6])
    mu1 = np.array([0.1, 0.3, 0.5])
    nuisance = [e_hat, mu0, mu1]
    before = [value.copy() for value in nuisance]
    hashes_before = [pilot._sha256_array(value) for value in nuisance]

    deployed_aipw_conditional_policy_standard_error(
        weights, e_true, e_hat, e_true, e_true - 0.05, mu0, mu1,
        treatment_value=100.0,
    )

    assert all(np.array_equal(actual, expected) for actual, expected in zip(nuisance, before))
    assert [pilot._sha256_array(value) for value in nuisance] == hashes_before


def test_deployed_aipw_variance_reduces_to_existing_oracle_variance_when_nuisances_are_oracle():
    weights = np.array([1.0, 0.5, 0.25])
    e_true = np.array([0.2, 0.45, 0.7])
    p0 = np.array([0.2, 0.4, 0.6])
    p1 = np.array([0.15, 0.35, 0.55])

    observed = deployed_aipw_conditional_policy_standard_error(
        weights, e_true, e_true, p0, p1, p0, p1,
        treatment_value=125.0,
    )
    oracle = oracle_conditional_policy_standard_error(
        weights, e_true, p0, p1, treatment_value=125.0,
    )
    assert observed == pytest.approx(oracle, rel=1e-12, abs=1e-12)


def test_deployed_aipw_variance_applies_the_deployed_propensity_clipping():
    weights = np.array([1.0, 0.5, 0.25, 0.75])
    e_true = np.array([0.2, 0.4, 0.6, 0.8])
    e_hat_raw = np.array([0.0, 1.0, 0.01, 0.99])
    clipped = np.clip(e_hat_raw, *pilot.NUISANCE_PROPENSITY_CLIP)
    p0 = np.array([0.2, 0.3, 0.4, 0.5])
    p1 = np.array([0.1, 0.25, 0.35, 0.45])
    mu0 = np.array([0.3, 0.25, 0.45, 0.55])
    mu1 = np.array([0.2, 0.2, 0.4, 0.5])

    raw_result = deployed_aipw_conditional_policy_standard_error(
        weights, e_true, e_hat_raw, p0, p1, mu0, mu1,
        treatment_value=90.0,
    )
    clipped_result = deployed_aipw_conditional_policy_standard_error(
        weights, e_true, clipped, p0, p1, mu0, mu1,
        treatment_value=90.0,
    )
    assert raw_result == pytest.approx(clipped_result)


def test_deployed_aipw_variance_keeps_policy_weights_and_economic_cost_out_of_variance():
    weights = np.array([1.0, 0.5, 0.25, 0.0])
    weights_before = weights.copy()
    e_true = np.array([0.2, 0.4, 0.6, 0.8])
    e_hat = np.array([0.25, 0.45, 0.55, 0.75])
    p0 = np.array([0.3, 0.4, 0.5, 0.6])
    p1 = np.array([0.2, 0.3, 0.4, 0.5])
    mu0 = np.array([0.25, 0.35, 0.45, 0.55])
    mu1 = np.array([0.15, 0.25, 0.35, 0.45])
    outcome = np.array([0, 1, 0, 1])
    treatment = np.array([0, 1, 1, 0])

    se_100 = deployed_aipw_conditional_policy_standard_error(
        weights, e_true, e_hat, p0, p1, mu0, mu1, treatment_value=100.0,
    )
    se_200 = deployed_aipw_conditional_policy_standard_error(
        weights, e_true, e_hat, p0, p1, mu0, mu1, treatment_value=200.0,
    )
    scores_cost_1 = dr_incremental_utility_scores(
        outcome, treatment, e_hat, mu0, mu1,
        treatment_value=100.0, treatment_cost=1.0,
    )
    scores_cost_9 = dr_incremental_utility_scores(
        outcome, treatment, e_hat, mu0, mu1,
        treatment_value=100.0, treatment_cost=9.0,
    )
    bounds_cost_1 = variance_only_policy_value_bounds(
        {"policy": weights * scores_cost_1},
        {"policy": weights},
        e_true, e_hat, p0, p1, mu0, mu1,
        treatment_value=100.0,
    )
    bounds_cost_9 = variance_only_policy_value_bounds(
        {"policy": weights * scores_cost_9},
        {"policy": weights},
        e_true, e_hat, p0, p1, mu0, mu1,
        treatment_value=100.0,
    )

    assert se_200 == pytest.approx(2.0 * se_100)
    assert se_100 >= 0.0
    assert bounds_cost_9["policy"]["standard_error"] == pytest.approx(
        bounds_cost_1["policy"]["standard_error"]
    )
    assert bounds_cost_9["policy"]["value_estimate_per_eligible"] - (
        bounds_cost_1["policy"]["value_estimate_per_eligible"]
    ) == pytest.approx(-8.0 * float(np.mean(weights)))
    assert np.array_equal(weights, weights_before)
