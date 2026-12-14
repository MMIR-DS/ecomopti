"""Gate 1 simulator ground-truth checks on development mechanisms only.

These checks validate the DGP's algebra and its Bernoulli assignment/outcome
sampling against known conditional probabilities. They do not train learners,
inspect validation/locked policy performance, or establish causal identification
from real-world data.
"""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.scenario_registry_v1 import (
    get_scenarios,
    make_config,
)
from ecomopti.phase3.research.simulator_v1 import (
    fit_simulator_calibration,
    generate_causal_dataset,
)


def _fixed_population(n=25000):
    rng = np.random.default_rng(20261214)
    return pd.DataFrame({
        "customerID": [f"gate1-customer-{i}" for i in range(n)],
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_tenure": rng.gamma(shape=2.0, scale=12.0, size=n),
    })


@pytest.mark.parametrize("scenario", get_scenarios("development"), ids=lambda s: s.scenario_id)
def test_development_dgp_truth_and_bernoulli_sampling_match_oracle(scenario):
    """Check exact potential-outcome truth and sampling in each development DGP."""
    features = _fixed_population()
    config = make_config(scenario, seed=20261214)

    calibration = fit_simulator_calibration(
        features,
        config,
        id_column="customerID",
    )
    generated = generate_causal_dataset(
        features,
        config,
        id_column="customerID",
        calibration=calibration,
    )
    factual = generated["factual"]
    oracle = generated["oracle"]
    manifest = generated["manifest"]

    # Exact DGP identities: p1 = p0 - Delta, tau = p1 - p0, and net value.
    p0 = oracle["true_p0"].to_numpy(dtype=float)
    p1 = oracle["true_p1"].to_numpy(dtype=float)
    delta = oracle["true_delta_p"].to_numpy(dtype=float)
    propensity = oracle["true_propensity"].to_numpy(dtype=float)
    np.testing.assert_allclose(p1, p0 - delta, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        oracle["true_effect_y1_minus_y0"].to_numpy(dtype=float),
        -delta,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        oracle["true_incremental_net_value"].to_numpy(dtype=float),
        delta * config.treatment_value - config.treatment_cost,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.isfinite(np.column_stack([p0, p1, delta, propensity])).all()
    assert ((p0 > 0.0) & (p0 < 1.0) & (p1 > 0.0) & (p1 < 1.0)).all()
    assert ((propensity > 0.0) & (propensity < 1.0)).all()

    # Factual learner data must not expose any oracle truth.
    assert set(factual.columns) == {
        "unit_id", "x_risk", "x_value", "x_tenure", "A", "Y"
    }
    assert set(factual["A"].unique()) <= {0, 1}
    assert set(factual["Y"].unique()) <= {0, 1}

    # Assignment is sampled independently by unit from the declared propensity.
    assignment = factual["A"].to_numpy(dtype=float)
    assignment_expected = propensity.sum()
    assignment_variance = np.sum(propensity * (1.0 - propensity))
    assignment_z = (
        assignment.sum() - assignment_expected
    ) / np.sqrt(assignment_variance)
    assert abs(assignment_z) < 6.0

    # A*Y and (1-A)*Y are Bernoulli indicators with probabilities e*p1
    # and (1-e)*p0, respectively. Test the generated factual outcomes against
    # their exact Poisson-binomial expectations without conditioning on a
    # misleading raw treated/control baseline comparison.
    treated_event_probability = propensity * p1
    control_event_probability = (1.0 - propensity) * p0
    treated_event_variance = np.sum(
        treated_event_probability * (1.0 - treated_event_probability)
    )
    control_event_variance = np.sum(
        control_event_probability * (1.0 - control_event_probability)
    )
    treated_event_z = (
        np.sum(assignment * factual["Y"].to_numpy(dtype=float))
        - treated_event_probability.sum()
    ) / np.sqrt(treated_event_variance)
    control_event_z = (
        np.sum((1.0 - assignment) * factual["Y"].to_numpy(dtype=float))
        - control_event_probability.sum()
    ) / np.sqrt(control_event_variance)
    assert abs(treated_event_z) < 6.0
    assert abs(control_event_z) < 6.0

    assert manifest["config"]["assignment_regime"] == scenario.assignment_regime
    assert manifest["config"]["effect_regime"] == scenario.effect_regime
    assert manifest["outcome"]["estimand"] == "six_month_churn_probability"
    assert manifest["outcome"]["horizon_months"] == 6
    assert manifest["baseline_risk"]["design"] == "generic_synthetic"
    assert manifest["baseline_risk"]["historical_churn_calibration"] is False
    assert manifest["calibration"]["mode"] == "frozen_development"
