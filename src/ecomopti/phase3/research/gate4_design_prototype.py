"""Design-only Gate 4 mechanism mathematics.

This module is a public mathematical prototype for reviewing the proposed
heteroskedastic-probit assignment and annular benefit/harm response families.
It is NOT a Gate 4 holdout generator, does not contain confirmatory parameters,
and must never be used to create or inspect the independent holdout.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.special import expit, ndtr


def _finite_matrix(values, *, min_columns: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < min_columns or matrix.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D matrix with enough columns")
    if not np.isfinite(matrix).all():
        raise ValueError("features must be finite")
    return matrix


def heteroskedastic_probit_propensity(
    z,
    *,
    intercept: float,
    beta: Sequence[float],
    interaction: float,
    log_scale: float,
    overlap_floor: float = 0.10,
) -> np.ndarray:
    """Return bounded observed-covariate propensities for design review.

    The scale exp(log_scale * z3) varies with a measured pre-treatment
    covariate, distinguishing this family from the existing logistic regimes.
    The intercept is supplied by the caller; a custodian must calibrate it
    using a separately frozen covariate-only procedure for any future study.
    """
    matrix = _finite_matrix(z, min_columns=3)
    coefficients = np.asarray(beta, dtype=float).reshape(-1)
    if coefficients.size != 2 or not np.isfinite(coefficients).all():
        raise ValueError("beta must contain two finite coefficients")
    scalars = np.asarray([intercept, interaction, log_scale, overlap_floor], dtype=float)
    if not np.isfinite(scalars).all():
        raise ValueError("parameters must be finite")
    if not 0.0 < overlap_floor < 0.5:
        raise ValueError("overlap_floor must lie strictly between 0 and 0.5")

    z0, z1, z2 = matrix[:, 0], matrix[:, 1], matrix[:, 2]
    log_sigma = log_scale * z2
    if np.any(np.abs(log_sigma) > 30.0):
        raise ValueError("heteroskedastic scale is outside the stable numerical range")
    sigma = np.exp(log_sigma)
    linear = intercept + coefficients[0] * z0 + coefficients[1] * z1 + interaction * z0 * z1
    score = linear / sigma
    propensity = overlap_floor + (1.0 - 2.0 * overlap_floor) * ndtr(score)
    if not np.isfinite(propensity).all():
        raise ValueError("propensity calculation produced non-finite values")
    return propensity


def annular_benefit_harm_effect(
    z,
    *,
    center: Tuple[float, float],
    axes: Tuple[float, float],
    angle_radians: float,
    benefit_radius: float,
    benefit_width: float,
    benefit_amplitude: float,
    harm_radius: float,
    harm_width: float,
    harm_amplitude: float,
) -> np.ndarray:
    """Return outcome-scale Delta(x)=p0(x)-p1(x) for a two-band response.

    Positive values denote churn reduction; negative values denote harm.
    The benefit and harm bands are localized around distinct elliptical radii.
    """
    matrix = _finite_matrix(z, min_columns=2)
    parameters = np.asarray(
        [*center, *axes, angle_radians, benefit_radius, benefit_width,
         benefit_amplitude, harm_radius, harm_width, harm_amplitude],
        dtype=float,
    )
    if not np.isfinite(parameters).all():
        raise ValueError("geometry and response parameters must be finite")
    cx, cy = center
    axis_a, axis_b = axes
    if axis_a <= 0.0 or axis_b <= 0.0:
        raise ValueError("ellipse axes must be positive")
    if benefit_radius <= 0.0 or harm_radius <= benefit_radius:
        raise ValueError("harm_radius must be greater than positive benefit_radius")
    if benefit_width <= 0.0 or harm_width <= 0.0:
        raise ValueError("band widths must be positive")
    if benefit_amplitude < 0.0 or harm_amplitude < 0.0:
        raise ValueError("benefit and harm amplitudes must be non-negative")

    dx = matrix[:, 0] - cx
    dy = matrix[:, 1] - cy
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    rotated_x = cosine * dx + sine * dy
    rotated_y = -sine * dx + cosine * dy
    radius = np.sqrt((rotated_x / axis_a) ** 2 + (rotated_y / axis_b) ** 2)

    benefit = benefit_amplitude * np.exp(
        -0.5 * ((radius - benefit_radius) / benefit_width) ** 2
    )
    harm = harm_amplitude * np.exp(
        -0.5 * ((radius - harm_radius) / harm_width) ** 2
    )
    return benefit - harm


def bounded_potential_outcome_probabilities(z, delta) -> Tuple[np.ndarray, np.ndarray]:
    """Build bounded p0/p1 for prototype checks; never silently clip effects."""
    matrix = _finite_matrix(z, min_columns=4)
    effect = np.asarray(delta, dtype=float).reshape(-1)
    if effect.size != matrix.shape[0] or not np.isfinite(effect).all():
        raise ValueError("delta must be finite and aligned with features")
    # A non-degenerate bounded baseline risk using pre-treatment covariates.
    p0 = 0.20 + 0.60 * expit(0.35 * matrix[:, 2] - 0.20 * matrix[:, 3])
    p1 = p0 - effect
    if np.any((p0 <= 0.0) | (p0 >= 1.0) | (p1 <= 0.0) | (p1 >= 1.0)):
        raise ValueError("potential-outcome probabilities must remain strictly inside (0, 1)")
    return p0, p1
