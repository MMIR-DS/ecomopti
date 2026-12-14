"""Contract tests for the modular Phase 3 v1.4 six-month outcome contract."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.simulator_v1 import (
    ASSIGNMENT_REGIMES,
    EFFECT_REGIMES,
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)


def _features(n=1200):
    rng = np.random.default_rng(44)
    return pd.DataFrame({
        "customerID": [f"cust-{i}" for i in range(n)],
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_binary": rng.binomial(1, 0.4, size=n),
    })


@pytest.mark.parametrize("regime", ASSIGNMENT_REGIMES)
def test_all_assignment_regimes_return_valid_factual_and_oracle(regime):
    result = generate_causal_dataset(
        _features(),
        SimulatorConfig(assignment_regime=regime, seed=101),
        id_column="customerID",
    )
    factual, oracle = result["factual"], result["oracle"]
    assert len(factual) == len(oracle) == 1200
    assert "customerID" not in factual.columns
    assert "hidden_u" not in factual.columns
    assert "true_p0" not in factual.columns
    assert set(factual["A"].unique()) <= {0, 1}
    assert set(factual["Y"].unique()) <= {0, 1}
    assert oracle["true_p0"].between(0.0, 1.0, inclusive="neither").all()
    assert oracle["true_p1"].between(0.0, 1.0, inclusive="neither").all()
    np.testing.assert_allclose(
        oracle["true_effect_y1_minus_y0"], -oracle["true_delta_p"]
    )
    manifest = result["manifest"]
    assert manifest["config"]["assignment_regime"] == regime
    assert manifest["outcome"] == {
        "estimand": "six_month_churn_probability",
        "type": "static_binary",
        "event": "customer churn within six months",
        "event_value": 1,
        "horizon_months": 6,
        "survival_time_model": False,
    }
    assert manifest["baseline_risk"]["design"] == "generic_synthetic"
    assert manifest["baseline_risk"]["conditioning"] == (
        "X_and_hidden_U" if regime == "latent_confounding" else "X"
    )
    assert manifest["economics"]["scope"] == "phase3_scalar_synthetic"
    np.testing.assert_allclose(
        oracle["true_incremental_net_value"],
        oracle["true_delta_p"] * 100.0 - 2.0,
    )


@pytest.mark.parametrize("regime", EFFECT_REGIMES)
def test_all_effect_regimes_have_expected_truth(regime):
    result = generate_causal_dataset(
        _features(),
        SimulatorConfig(effect_regime=regime, seed=202),
        id_column="customerID",
    )
    delta = result["oracle"]["true_delta_p"]
    if regime == "exact_null":
        assert np.all(delta == 0.0)
    elif regime == "constant_benefit":
        np.testing.assert_allclose(delta, 0.04)
    elif regime == "mixed_benefit_harm":
        assert (delta > 0.0).any()
        assert (delta < 0.0).any()
    elif regime == "piecewise_benefit_harm":
        assert (delta > 0.0).any()
        assert (delta < 0.0).any()
        assert (delta == 0.0).any()


def test_latent_confounder_affects_assignment_and_outcome_but_is_hidden():
    result = generate_causal_dataset(
        _features(),
        SimulatorConfig(
            assignment_regime="latent_confounding",
            confounding_strength=1.5,
            seed=303,
        ),
        id_column="customerID",
    )
    factual, oracle = result["factual"], result["oracle"]
    assert oracle["hidden_u"].std() > 0.8
    assert "hidden_u" not in factual.columns
    assert "true_propensity" not in factual.columns
    assert abs(np.corrcoef(oracle["hidden_u"], oracle["true_propensity"])[0, 1]) > 0.05
    assert abs(np.corrcoef(oracle["hidden_u"], oracle["true_p0"])[0, 1]) > 0.05


def test_randomized_assignment_has_known_constant_propensity():
    result = generate_causal_dataset(
        _features(),
        SimulatorConfig(assignment_regime="randomized", assignment_rate=0.3, seed=404),
        id_column="customerID",
    )
    propensity = result["oracle"]["true_propensity"].to_numpy()
    np.testing.assert_allclose(propensity, 0.3)
    assert abs(result["factual"]["A"].mean() - 0.3) < 0.06


def test_poor_overlap_is_more_extreme_than_observed_confounding():
    frame = _features()
    ordinary = generate_causal_dataset(
        frame, SimulatorConfig(assignment_regime="observed_confounding", seed=505),
        id_column="customerID",
    )["oracle"]["true_propensity"]
    poor = generate_causal_dataset(
        frame, SimulatorConfig(assignment_regime="poor_overlap", seed=505),
        id_column="customerID",
    )["oracle"]["true_propensity"]
    ordinary_extreme = ((ordinary < 0.05) | (ordinary > 0.95)).mean()
    poor_extreme = ((poor < 0.05) | (poor > 0.95)).mean()
    assert poor_extreme > ordinary_extreme
    assert poor.between(0.0, 1.0, inclusive="neither").all()


def test_structural_nonoverlap_has_zero_and_one_propensities():
    result = generate_causal_dataset(
        _features(),
        SimulatorConfig(assignment_regime="structural_nonoverlap", seed=606),
        id_column="customerID",
    )
    propensity = result["oracle"]["true_propensity"]
    assert set(propensity.unique()) == {0.0, 1.0}


def test_seed_reproducibility_and_independent_factual_oracle_objects():
    frame = _features()
    config = SimulatorConfig(assignment_regime="latent_confounding", seed=707)
    first = generate_causal_dataset(frame, config, id_column="customerID")
    repeated = generate_causal_dataset(frame, config, id_column="customerID")
    pd.testing.assert_frame_equal(first["factual"], repeated["factual"])
    pd.testing.assert_frame_equal(first["oracle"], repeated["oracle"])
    assert set(first["factual"].columns).isdisjoint(
        set(first["oracle"].columns) - {"unit_id"}
    )


def test_rejects_bad_ids_non_numeric_and_oracle_feature_leakage():
    frame = _features(20)
    frame.loc[1, "customerID"] = frame.loc[0, "customerID"]
    with pytest.raises(ValueError, match="unique"):
        generate_causal_dataset(frame, id_column="customerID")

    frame = _features(20)
    frame.loc[0, "customerID"] = None
    with pytest.raises(ValueError, match="non-null"):
        generate_causal_dataset(frame, id_column="customerID")

    frame = _features(20)
    frame["unit_id"] = [f"other-{i}" for i in range(len(frame))]
    with pytest.raises(ValueError, match="reserved"):
        generate_causal_dataset(frame)

    frame = _features(20)
    frame.loc[0, "x_risk"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        generate_causal_dataset(frame, id_column="customerID")

    frame = _features(20)
    frame["true_p0"] = 0.2
    with pytest.raises(ValueError, match="oracle/economic"):
        generate_causal_dataset(frame, id_column="customerID")


def test_rejects_invalid_probability_and_config():
    with pytest.raises(ValueError, match="effect_amplitude"):
        generate_causal_dataset(
            _features(), SimulatorConfig(effect_amplitude=0.2)
        )
    with pytest.raises(ValueError, match="assignment_regime"):
        generate_causal_dataset(
            _features(), SimulatorConfig(assignment_regime="magic")
        )



def test_frozen_calibration_reuses_development_scaling_and_assignment_offset():
    development = _features(1600)
    validation = _features(1200)
    validation["x_risk"] = validation["x_risk"] + 2.5

    calibration_config = SimulatorConfig(
        assignment_regime="observed_confounding",
        assignment_rate=0.35,
        seed=1212,
    )
    calibration = fit_simulator_calibration(
        development, calibration_config, id_column="customerID"
    )
    generation_config = SimulatorConfig(
        assignment_regime="observed_confounding",
        assignment_rate=0.35,
        seed=3434,
    )
    frozen = generate_causal_dataset(
        validation,
        generation_config,
        id_column="customerID",
        calibration=calibration,
    )
    frame_local = generate_causal_dataset(
        validation, generation_config, id_column="customerID"
    )

    np.testing.assert_allclose(
        frozen["manifest"]["feature_mean"], calibration.feature_mean
    )
    assert frozen["manifest"]["calibration"]["mode"] == "frozen_development"
    assert (
        frozen["manifest"]["calibration"]["source_feature_sha256"]
        == calibration.source_feature_sha256
    )
    assert frozen["manifest"]["calibration"]["calibration_seed"] == 1212
    assert (
        frozen["oracle"]["true_propensity"].mean()
        > frame_local["oracle"]["true_propensity"].mean() + 0.20
    )
    assert frame_local["manifest"]["calibration"]["mode"] == "fit_on_generation_frame"


def test_frozen_calibration_is_reproducible_and_checks_contracts():
    development = _features(300)
    validation = _features(300)
    config = SimulatorConfig(
        assignment_regime="latent_confounding",
        confounding_strength=1.2,
        seed=5151,
    )
    first = fit_simulator_calibration(
        development, config, id_column="customerID"
    )
    repeated = fit_simulator_calibration(
        development, config, id_column="customerID"
    )
    assert first == repeated
    assert first.assignment_intercept is not None

    generated = generate_causal_dataset(
        validation,
        SimulatorConfig(
            assignment_regime="latent_confounding",
            confounding_strength=1.2,
            seed=6161,
        ),
        id_column="customerID",
        calibration=first,
    )
    assert generated["manifest"]["calibration"]["mode"] == "frozen_development"
    assert generated["oracle"]["hidden_u"].std() > 0.8
    assert abs(
        np.corrcoef(
            generated["oracle"]["hidden_u"],
            generated["oracle"]["true_propensity"],
        )[0, 1]
    ) > 0.05

    with pytest.raises(ValueError, match="assignment settings"):
        generate_causal_dataset(
            validation,
            SimulatorConfig(assignment_regime="poor_overlap", seed=6161),
            id_column="customerID",
            calibration=first,
        )

    renamed = validation.rename(columns={"x_risk": "renamed_risk"})
    with pytest.raises(ValueError, match="feature names/order"):
        generate_causal_dataset(
            renamed,
            SimulatorConfig(
                assignment_regime="latent_confounding",
                confounding_strength=1.2,
                seed=6161,
            ),
            id_column="customerID",
            calibration=first,
        )



def test_generic_baseline_risk_equation_matches_hand_calculation():
    frame = _features(40)
    result = generate_causal_dataset(
        frame, SimulatorConfig(assignment_regime="randomized", seed=919),
        id_column="customerID",
    )
    x = frame[["x_risk", "x_value", "x_binary"]].to_numpy(dtype=float)
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    z = (x - means) / scales
    expected = 0.15 + 0.45 / (1.0 + np.exp(-(-0.7 + 0.45*z[:, 0] - 0.20*z[:, 1])))
    np.testing.assert_allclose(result["oracle"]["true_p0"], expected, rtol=0, atol=1e-14)
    assert result["manifest"]["baseline_risk"]["historical_churn_calibration"] is False


@pytest.mark.parametrize("label", ["E", "T", "Churn", "e", "t", "churn"])
def test_historical_outcome_labels_are_rejected_as_features(label):
    frame = _features(20)
    frame[label] = np.arange(len(frame), dtype=float)
    with pytest.raises(ValueError, match="historical outcome/label"):
        generate_causal_dataset(frame, id_column="customerID")


@pytest.mark.parametrize("label", ["E", "T", "Churn"])
def test_calibration_rejects_historical_outcome_labels(label):
    frame = _features(20)
    frame[label] = np.arange(len(frame), dtype=float)
    with pytest.raises(ValueError, match="historical outcome/label"):
        fit_simulator_calibration(frame, id_column="customerID")
