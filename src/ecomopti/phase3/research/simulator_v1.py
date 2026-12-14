"""Modular semi-synthetic causal simulator v1.

Factual learner data is separated from evaluator-only oracle truth. Assignment
and response mechanisms are explicit, versioned, and reproducible. Assignment
A is also treatment receipt; non-compliance and longitudinal treatment are
outside this version.

For churn-style outcomes, Y=1 is the adverse event and delta=p0-p1, so positive
delta means a reduction in churn.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


SIMULATOR_VERSION = "1.4.0"
OUTCOME_ESTIMAND = "six_month_churn_probability"
HORIZON_MONTHS = 6
HISTORICAL_OUTCOME_FEATURES = frozenset({"e", "t", "churn"})
ASSIGNMENT_REGIMES = (
    "randomized",
    "observed_confounding",
    "nonlinear_observed_confounding",
    "latent_confounding",
    "poor_overlap",
    "structural_nonoverlap",
)
EFFECT_REGIMES = (
    "exact_null",
    "constant_benefit",
    "smooth_heterogeneous",
    "mixed_benefit_harm",
    "sparse_benefit",
    "piecewise_benefit_harm",
    "nonlinear_interaction",
    "nonmonotone",
)


@dataclass(frozen=True)
class SimulatorConfig:
    """Predeclared causal mechanism settings for one simulator run."""

    assignment_regime: str = "randomized"
    effect_regime: str = "smooth_heterogeneous"
    assignment_rate: float = 0.35
    confounding_strength: float = 1.0
    overlap_strength: float = 4.0
    effect_amplitude: float = 0.04
    treatment_value: float = 100.0
    treatment_cost: float = 2.0
    seed: int = 20261213


@dataclass(frozen=True)
class SimulatorCalibration:
    """Development-fitted transforms and assignment offset for reuse elsewhere."""

    feature_names: Tuple[str, ...]
    feature_mean: Tuple[float, ...]
    feature_scale: Tuple[float, ...]
    assignment_regime: str
    assignment_rate: float
    confounding_strength: float
    overlap_strength: float
    assignment_intercept: Optional[float]
    source_feature_sha256: str
    calibration_seed: int


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))


def _calibrate_intercept(scores: np.ndarray, target_rate: float) -> float:
    """Find a logistic offset whose empirical mean equals target_rate."""
    lower, upper = -40.0, 40.0
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if float(_sigmoid(scores + midpoint).mean()) < target_rate:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def _validate_feature_columns(frame: pd.DataFrame) -> None:
    """Reject known historical outcome/label fields from learner covariates."""
    normalized = {str(column).strip().lower(): str(column) for column in frame.columns}
    leaked = sorted(
        normalized[name]
        for name in HISTORICAL_OUTCOME_FEATURES
        if name in normalized
    )
    if leaked:
        raise ValueError(
            "historical outcome/label columns are not permitted as input features: "
            + ", ".join(leaked)
        )
    if any(str(column).startswith(("true_", "oracle_", "synthetic_")) for column in frame):
        raise ValueError("oracle/economic columns are not permitted in input features")


def _validate_config(config: SimulatorConfig) -> None:
    if config.assignment_regime not in ASSIGNMENT_REGIMES:
        raise ValueError(f"unsupported assignment_regime: {config.assignment_regime}")
    if config.effect_regime not in EFFECT_REGIMES:
        raise ValueError(f"unsupported effect_regime: {config.effect_regime}")
    if not 0.0 < config.assignment_rate < 1.0:
        raise ValueError("assignment_rate must be strictly between 0 and 1")
    if config.confounding_strength < 0.0:
        raise ValueError("confounding_strength must be non-negative")
    if config.overlap_strength <= 0.0:
        raise ValueError("overlap_strength must be positive")
    if not 0.0 <= config.effect_amplitude <= 0.10:
        raise ValueError("effect_amplitude must be between 0 and 0.10")
    if config.treatment_value < 0.0 or config.treatment_cost < 0.0:
        raise ValueError("treatment_value and treatment_cost must be non-negative")
    if config.seed < 0:
        raise ValueError("seed must be non-negative")


def fit_simulator_calibration(
    features: pd.DataFrame,
    config: Optional[SimulatorConfig] = None,
    *,
    id_column: Optional[str] = None,
) -> SimulatorCalibration:
    """Fit feature scaling and assignment calibration on development covariates.

    Pass the returned object unchanged to generate_causal_dataset for
    validation/locked populations. This function never reads outcomes or
    evaluator truth. For latent confounding, a separate deterministic hidden-U
    calibration stream is used; generation draws fresh hidden U values.
    """
    config = config or SimulatorConfig()
    _validate_config(config)
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features must be a non-empty pandas DataFrame")
    if id_column is not None and id_column not in features.columns:
        raise ValueError(f"id_column not found: {id_column}")

    if id_column is None:
        x_frame = features.copy()
    else:
        raw_ids = features[id_column]
        if raw_ids.isna().any() or raw_ids.astype(str).duplicated().any():
            raise ValueError("unit identifiers must be non-null and unique")
        x_frame = features.drop(columns=[id_column]).copy()

    if x_frame.empty or "unit_id" in x_frame.columns:
        raise ValueError("features must contain columns other than the reserved unit_id")
    _validate_feature_columns(x_frame)
    try:
        x = x_frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("all pre-treatment features must be numeric") from exc
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("pre-treatment features must be a finite numeric matrix")

    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)
    standardized = (x - means) / scales
    x0 = standardized[:, 0]
    x1 = standardized[:, 1] if standardized.shape[1] > 1 else np.zeros(len(x0))

    assignment_intercept = None
    if config.assignment_regime not in {"randomized", "structural_nonoverlap"}:
        assignment_score = 0.9 * x0 + 0.35 * x1
        if config.assignment_regime == "latent_confounding":
            calibration_hidden_rng = np.random.default_rng(
                np.random.SeedSequence(config.seed).spawn(4)[3]
            )
            calibration_u = calibration_hidden_rng.normal(size=len(x0))
            assignment_score = assignment_score + config.confounding_strength * calibration_u
        if config.assignment_regime == "poor_overlap":
            assignment_score = config.overlap_strength * x0 + 0.25 * x1
        if config.assignment_regime == "nonlinear_observed_confounding":
            assignment_score = 0.65 * x0 + 0.45 * x1 + 0.65 * x0 * x1
        assignment_intercept = _calibrate_intercept(
            assignment_score, config.assignment_rate
        )

    source_hash = hashlib.sha256(
        x_frame.reset_index(drop=True).to_csv(
            index=False, lineterminator="\n"
        ).encode("utf-8")
    ).hexdigest()
    return SimulatorCalibration(
        feature_names=tuple(str(column) for column in x_frame.columns),
        feature_mean=tuple(float(value) for value in means),
        feature_scale=tuple(float(value) for value in scales),
        assignment_regime=config.assignment_regime,
        assignment_rate=float(config.assignment_rate),
        confounding_strength=float(config.confounding_strength),
        overlap_strength=float(config.overlap_strength),
        assignment_intercept=assignment_intercept,
        source_feature_sha256=source_hash,
        calibration_seed=int(config.seed),
    )


def _effect_function(
    x_standardized: np.ndarray, config: SimulatorConfig
) -> np.ndarray:
    x0 = x_standardized[:, 0]
    x1 = x_standardized[:, 1] if x_standardized.shape[1] > 1 else np.zeros(len(x0))
    if config.effect_regime == "exact_null":
        return np.zeros(len(x_standardized), dtype=float)
    if config.effect_regime == "constant_benefit":
        return np.full(len(x_standardized), config.effect_amplitude, dtype=float)
    if config.effect_regime == "smooth_heterogeneous":
        return config.effect_amplitude * np.tanh(x0)
    if config.effect_regime == "mixed_benefit_harm":
        return config.effect_amplitude * np.tanh(1.5 * x0)
    if config.effect_regime == "sparse_benefit":
        return config.effect_amplitude * (x0 >= 0.75).astype(float)
    if config.effect_regime == "piecewise_benefit_harm":
        return np.where(
            x0 <= -0.75,
            config.effect_amplitude,
            np.where(x0 >= 0.75, -config.effect_amplitude, 0.0),
        )
    if config.effect_regime == "nonlinear_interaction":
        return config.effect_amplitude * np.tanh(x0 * x1)
    if config.effect_regime == "nonmonotone":
        return config.effect_amplitude * np.sin(x0)
    raise ValueError(f"unsupported effect_regime: {config.effect_regime}")


def generate_causal_dataset(
    features: pd.DataFrame,
    config: Optional[SimulatorConfig] = None,
    *,
    id_column: Optional[str] = None,
    calibration: Optional[SimulatorCalibration] = None,
) -> Dict[str, object]:
    """Generate factual data and a separate evaluator-only oracle.

    Parameters
    ----------
    features:
        Pre-treatment numeric covariates only. If id_column is supplied,
        it is removed from the learner feature matrix and returned as unit_id.
    config:
        Versioned assignment/effect mechanism settings.
    id_column:
        Optional unique identifier column. Identifiers are never model features.

    Returns
    -------
    dict
        factual contains unit_id, X, assignment A, and factual outcome Y.
        oracle contains potential-outcome probabilities, true effects,
        assignment propensities, and hidden U. Do not pass oracle to learners.
        manifest records assumptions, mechanism settings, and data hashes.
    """
    config = config or SimulatorConfig()
    _validate_config(config)
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features must be a non-empty pandas DataFrame")
    if id_column is not None and id_column not in features.columns:
        raise ValueError(f"id_column not found: {id_column}")

    if id_column is None:
        unit_ids = pd.Series([f"unit-{i}" for i in range(len(features))], name="unit_id")
        x_frame = features.copy()
    else:
        raw_ids = features[id_column].reset_index(drop=True)
        if raw_ids.isna().any():
            raise ValueError("unit identifiers must be non-null and unique")
        unit_ids = raw_ids.astype(str)
        x_frame = features.drop(columns=[id_column]).copy()

    if unit_ids.isna().any() or unit_ids.duplicated().any():
        raise ValueError("unit identifiers must be non-null and unique")
    if x_frame.empty:
        raise ValueError("at least one pre-treatment feature is required")
    if "unit_id" in x_frame.columns:
        raise ValueError("unit_id is reserved for the simulator identifier")
    if any(str(column).startswith(("true_", "oracle_", "synthetic_")) for column in x_frame):
        raise ValueError("oracle/economic columns are not permitted in input features")
    try:
        x = x_frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("all pre-treatment features must be numeric") from exc
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("pre-treatment features must be a finite numeric matrix")

    if calibration is None:
        means = x.mean(axis=0)
        scales = x.std(axis=0)
        scales = np.where(scales > 1e-8, scales, 1.0)
    else:
        if not isinstance(calibration, SimulatorCalibration):
            raise ValueError("calibration must be a SimulatorCalibration")
        if tuple(str(column) for column in x_frame.columns) != calibration.feature_names:
            raise ValueError("calibration feature names/order do not match generation features")
        if (
            calibration.assignment_regime != config.assignment_regime
            or calibration.assignment_rate != float(config.assignment_rate)
            or calibration.confounding_strength != float(config.confounding_strength)
            or calibration.overlap_strength != float(config.overlap_strength)
        ):
            raise ValueError("calibration assignment settings do not match SimulatorConfig")
        means = np.asarray(calibration.feature_mean, dtype=float)
        scales = np.asarray(calibration.feature_scale, dtype=float)
        if means.shape != (x.shape[1],) or scales.shape != (x.shape[1],):
            raise ValueError("calibration feature scaling dimensions do not match")
        if not np.isfinite(means).all() or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("calibration feature scaling must be finite and positive")
    x_standardized = (x - means) / scales
    n = len(x_standardized)

    hidden_rng, assignment_rng, outcome_rng = [
        np.random.default_rng(child)
        for child in np.random.SeedSequence(config.seed).spawn(3)
    ]
    hidden_u = (
        hidden_rng.normal(size=n)
        if config.assignment_regime == "latent_confounding"
        else np.zeros(n, dtype=float)
    )

    x0 = x_standardized[:, 0]
    x1 = x_standardized[:, 1] if x_standardized.shape[1] > 1 else np.zeros(n)
    baseline_score = -0.7 + 0.45 * x0 - 0.20 * x1
    if config.assignment_regime == "latent_confounding":
        baseline_score = baseline_score + 0.35 * hidden_u
    p0 = 0.15 + 0.45 * _sigmoid(baseline_score)

    delta = _effect_function(x_standardized, config)
    p1 = p0 - delta
    if (p0 <= 0.0).any() or (p0 >= 1.0).any() or (p1 <= 0.0).any() or (p1 >= 1.0).any():
        raise ValueError("invalid potential-outcome probability; reduce effect_amplitude")

    assignment_score = 0.9 * x0 + 0.35 * x1
    if config.assignment_regime == "randomized":
        propensity = np.full(n, config.assignment_rate, dtype=float)
    elif config.assignment_regime == "structural_nonoverlap":
        propensity = (assignment_score >= 0.0).astype(float)
    else:
        if config.assignment_regime == "latent_confounding":
            assignment_score = assignment_score + config.confounding_strength * hidden_u
        if config.assignment_regime == "poor_overlap":
            assignment_score = config.overlap_strength * x0 + 0.25 * x1
        if config.assignment_regime == "nonlinear_observed_confounding":
            assignment_score = 0.65 * x0 + 0.45 * x1 + 0.65 * x0 * x1
        intercept = (
            calibration.assignment_intercept
            if calibration is not None
            else _calibrate_intercept(assignment_score, config.assignment_rate)
        )
        if intercept is None:
            raise ValueError("assignment calibration intercept is required for this regime")
        propensity = _sigmoid(assignment_score + intercept)
        if config.assignment_regime == "poor_overlap":
            propensity = np.clip(propensity, 0.005, 0.995)

    assignment = assignment_rng.binomial(1, propensity).astype(np.int8)
    factual_probability = np.where(assignment == 1, p1, p0)
    outcome = outcome_rng.binomial(1, factual_probability).astype(np.int8)

    factual = x_frame.reset_index(drop=True).copy()
    factual.insert(0, "unit_id", unit_ids.to_numpy())
    factual["A"] = assignment
    factual["Y"] = outcome

    oracle = pd.DataFrame({
        "unit_id": unit_ids.to_numpy(),
        "true_propensity": propensity,
        "true_p0": p0,
        "true_p1": p1,
        "true_delta_p": delta,
        "true_effect_y1_minus_y0": p1 - p0,
        "hidden_u": hidden_u,
        "true_incremental_net_value": delta * config.treatment_value - config.treatment_cost,
    })

    latent_baseline = config.assignment_regime == "latent_confounding"
    manifest = {
        "simulator_version": SIMULATOR_VERSION,
        "outcome": {
            "estimand": OUTCOME_ESTIMAND,
            "type": "static_binary",
            "event": "customer churn within six months",
            "event_value": 1,
            "horizon_months": HORIZON_MONTHS,
            "survival_time_model": False,
        },
        "baseline_risk": {
            "design": "generic_synthetic",
            "conditioning": "X_and_hidden_U" if latent_baseline else "X",
            "observed_x_only": not latent_baseline,
            "equation": (
                "p0 = 0.15 + 0.45 * sigmoid(-0.7 + 0.45*z0 - 0.20*z1"
                + (" + 0.35*U)" if latent_baseline else ")")
            ),
            "standardized_feature_mapping": {
                "z0": str(x_frame.columns[0]),
                "z1": str(x_frame.columns[1]) if x_frame.shape[1] > 1 else None,
            },
            "historical_churn_calibration": False,
        },
        "economics": {
            "scope": "phase3_scalar_synthetic",
            "treatment_value": float(config.treatment_value),
            "treatment_cost": float(config.treatment_cost),
            "unit": "synthetic_value_unit",
            "interpretation": "delta_p * treatment_value - treatment_cost",
        },
        "config": asdict(config),
        "n_units": int(n),
        "feature_names": list(x_frame.columns),
        "feature_mean": means.tolist(),
        "feature_scale": scales.tolist(),
        "calibration": {
            "mode": "frozen_development" if calibration is not None else "fit_on_generation_frame",
            "source_feature_sha256": (
                calibration.source_feature_sha256 if calibration is not None else None
            ),
            "calibration_seed": (
                calibration.calibration_seed if calibration is not None else None
            ),
            "assignment_intercept": (
                calibration.assignment_intercept if calibration is not None
                else None if config.assignment_regime in {"randomized", "structural_nonoverlap"}
                else float(intercept)
            ),
        },
        "assignment_rate_observed": float(assignment.mean()),
        "propensity_min": float(propensity.min()),
        "propensity_max": float(propensity.max()),
        "beneficial_fraction": float((delta > 0.0).mean()),
        "harmful_fraction": float((delta < 0.0).mean()),
        "oracle_columns_excluded_from_factual": list(oracle.columns[1:]),
        "factual_sha256": hashlib.sha256(factual.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest(),
        "oracle_sha256": hashlib.sha256(oracle.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest(),
        "identification_notes": {
            "randomized": "Assignment is randomized with known constant propensity.",
            "observed_confounding": "Assignment depends linearly on observed pre-treatment X.",
            "nonlinear_observed_confounding": "Assignment depends nonlinearly on observed pre-treatment X and their interaction.",
            "latent_confounding": "Hidden U affects assignment and baseline outcome; U is absent from factual features.",
            "poor_overlap": "Propensity is concentrated near 0/1 but bounded away from exact zero/one.",
            "structural_nonoverlap": "Assignment is deterministic for part of feature space; positivity fails by construction.",
        }[config.assignment_regime],
        "scope_limits": [
            "Assignment A is treated as treatment receipt; no non-compliance model.",
            "One static binary outcome; no censoring, repeated treatment, or interference.",
            "Oracle probabilities define expected effects; no individual Y0/Y1 coupling is specified.",
            "Economic value and treatment cost are synthetic configuration inputs.",
            "Results are conditional on the supplied covariate population and DGP assumptions.",
        ],
    }
    return {"factual": factual, "oracle": oracle, "manifest": manifest}
