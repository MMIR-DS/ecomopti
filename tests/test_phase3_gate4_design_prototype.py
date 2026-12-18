import numpy as np
import pytest

from ecomopti.phase3.research.gate4_design_prototype import (
    annular_benefit_harm_effect,
    bounded_potential_outcome_probabilities,
    heteroskedastic_probit_propensity,
)


def test_heteroskedastic_probit_is_bounded_and_covariate_dependent():
    z = np.array([
        [-1.0, 0.5, -0.5, 0.0],
        [0.0, -0.5, 0.0, 0.5],
        [1.0, 0.5, 0.5, -0.5],
    ])
    propensity = heteroskedastic_probit_propensity(
        z, intercept=-0.2, beta=(0.7, -0.4),
        interaction=0.25, log_scale=0.3, overlap_floor=0.1,
    )
    assert np.isfinite(propensity).all()
    assert np.all(propensity >= 0.1)
    assert np.all(propensity <= 0.9)
    assert np.unique(np.round(propensity, 8)).size > 1


def test_annular_response_has_benefit_and_adjacent_harm_bands():
    z = np.array([
        [0.9, 0.0, 0.0, 0.0],
        [1.6, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    delta = annular_benefit_harm_effect(
        z, center=(0.0, 0.0), axes=(1.0, 1.0), angle_radians=0.0,
        benefit_radius=0.9, benefit_width=0.18, benefit_amplitude=0.04,
        harm_radius=1.6, harm_width=0.18, harm_amplitude=0.035,
    )
    assert delta[0] > 0.03
    assert delta[1] < -0.025
    assert abs(delta[2]) < 0.001


def test_potential_outcome_probabilities_are_bounded_without_clipping():
    z = np.array([
        [0.9, 0.0, -0.5, 0.2],
        [1.6, 0.0, 0.5, -0.2],
    ])
    delta = np.array([0.04, -0.035])
    p0, p1 = bounded_potential_outcome_probabilities(z, delta)
    assert np.all((p0 > 0.0) & (p0 < 1.0))
    assert np.all((p1 > 0.0) & (p1 < 1.0))
    np.testing.assert_allclose(p0 - p1, delta, rtol=0.0, atol=1e-14)


def test_potential_outcome_probability_violation_fails_closed():
    z = np.array([[0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="strictly inside"):
        bounded_potential_outcome_probabilities(z, np.array([0.9]))


def test_annular_geometry_rejects_non_adjacent_or_invalid_bands():
    z = np.array([[1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="greater than"):
        annular_benefit_harm_effect(
            z, center=(0.0, 0.0), axes=(1.0, 1.0), angle_radians=0.0,
            benefit_radius=1.0, benefit_width=0.2, benefit_amplitude=0.04,
            harm_radius=0.8, harm_width=0.2, harm_amplitude=0.03,
        )
