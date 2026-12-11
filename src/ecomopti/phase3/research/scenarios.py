"""Versioned response-function scenarios for Phase 3 meta-learner research.

Consumes ID-keyed DGP v2/v3 splits without modifying their source artifacts.
All treatment effects use Delta_p(x) = p0(x) - p1(x); positive values reduce
churn. Potential-outcome truth fields are evaluation-only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


SCENARIO_VERSION = "1.1"
SCENARIOS = (
    "exact_null",
    "constant_benefit",
    "smooth_heterogeneous",
    "risk_correlated",
    "risk_orthogonal",
    "sparse_benefit",
    "mixed_benefit_harm",
    "mechanism_shift",
)
_SPLIT_ORDER = ("train", "val", "test")
_NONFEATURE_COLUMNS = {
    "customerID", "E", "T", "Churn", "A", "Y", "true_propensity", "true_p0", "true_p1",
    "true_delta_p", "true_effect_y1_minus_y0", "true_incremental_net_value",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
}


def _sha256_frame(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _standardize(values: np.ndarray, mean: float, scale: float) -> np.ndarray:
    return (np.asarray(values, dtype=float) - mean) / max(float(scale), 1e-8)


def _validate_splits(splits: Mapping[str, pd.DataFrame]) -> tuple[str, ...]:
    if set(splits) != set(_SPLIT_ORDER):
        raise ValueError("splits must contain exactly train, val, and test")
    feature_names = None
    seen_ids: set[str] = set()
    required = {
        "customerID", "true_propensity", "true_p0",
        "synthetic_value_at_risk", "synthetic_treatment_cost",
        "MonthlyCharges", "tenure",
    }
    for split_name in _SPLIT_ORDER:
        frame = splits[split_name]
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{split_name}: missing required columns {sorted(missing)}")
        if frame["customerID"].isna().any() or frame["customerID"].astype(str).duplicated().any():
            raise ValueError(f"{split_name}: customerID must be non-null and unique")
        ids = set(frame["customerID"].astype(str))
        if seen_ids.intersection(ids):
            raise ValueError(f"{split_name}: customerID overlaps another split")
        seen_ids.update(ids)

        current_features = tuple(\n            c for c in frame.columns\n            if c not in _NONFEATURE_COLUMNS and not c.startswith(("true_", "synthetic_"))\n        )
        if feature_names is None:
            feature_names = current_features
        elif current_features != feature_names:
            raise ValueError(f"{split_name}: source feature schema/order differs from train")

        for column in ("true_propensity", "true_p0", "synthetic_value_at_risk", "synthetic_treatment_cost"):
            values = frame[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{split_name}: {column} must be finite")
        propensity = frame["true_propensity"].to_numpy(dtype=float)
        p0 = frame["true_p0"].to_numpy(dtype=float)
        if ((propensity <= 0) | (propensity >= 1)).any():
            raise ValueError(f"{split_name}: true_propensity must be strictly between 0 and 1")
        if ((p0 <= 0) | (p0 >= 1)).any():
            raise ValueError(f"{split_name}: true_p0 must be strictly between 0 and 1")
        for column in current_features:
            values = frame[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{split_name}: feature {column} must be finite")
    return feature_names or ()


def _feature_scores(
    splits: Mapping[str, pd.DataFrame],
    coefficients: np.ndarray,
) -> tuple[dict, dict]:
    """Build train-standardized feature and risk-orthogonal scores."""
    train = splits["train"]
    charge_mean = float(train["MonthlyCharges"].mean())
    charge_scale = max(float(train["MonthlyCharges"].std()), 1.0)
    tenure_mean = float(train["tenure"].mean())
    tenure_scale = max(float(train["tenure"].std()), 1.0)

    scores = {}
    for name, frame in splits.items():
        z_charge = _standardize(frame["MonthlyCharges"].to_numpy(float), charge_mean, charge_scale)
        z_tenure = _standardize(frame["tenure"].to_numpy(float), tenure_mean, tenure_scale)
        monthly = frame.get(
            "Contract_Month-to-month", pd.Series(np.zeros(len(frame)), index=frame.index)
        ).to_numpy(dtype=float)
        scores[name] = (
            float(coefficients[0]) * z_tenure
            + float(coefficients[1]) * z_charge
            + float(coefficients[2]) * monthly
        )

    train_p0 = train["true_p0"].to_numpy(dtype=float)
    p0_mean = float(train_p0.mean())
    score_mean = float(scores["train"].mean())
    centered_p0 = train_p0 - p0_mean
    denominator = float(np.dot(centered_p0, centered_p0))
    slope = (
        float(np.dot(centered_p0, scores["train"] - score_mean) / denominator)
        if denominator > 1e-12 else 0.0
    )
    intercept = score_mean - slope * p0_mean
    residual_train = scores["train"] - (slope * train_p0 + intercept)
    residual_mean = float(residual_train.mean())
    residual_scale = max(float(residual_train.std()), 1e-8)
    for name, frame in splits.items():
        p0 = frame["true_p0"].to_numpy(dtype=float)
        scores[f"{name}_risk_orthogonal"] = (
            scores[name] - (slope * p0 + intercept) - residual_mean
        ) / residual_scale

    params = {
        "feature_score_coefficients_tenure_charge_monthly": [float(x) for x in coefficients],
        "charge_mean_train": charge_mean,
        "charge_scale_train": charge_scale,
        "tenure_mean_train": tenure_mean,
        "tenure_scale_train": tenure_scale,
        "risk_orthogonalization": {
            "method": "linear_projection_of_feature_score_on_train_true_p0",
            "slope": float(slope),
            "intercept": float(intercept),
            "residual_mean_train": residual_mean,
            "residual_scale_train": residual_scale,
            "scope_note": "zero linear covariance with baseline risk on train by construction; not statistical independence",
        },
    }
    return scores, params

def _scenario_response(
    scenario: str,
    split_name: str,
    score: np.ndarray,
    risk_orthogonal_score: np.ndarray,
    p0: np.ndarray,
    *,
    train_p0_mean: float,
    train_p0_scale: float,
    risk_orthogonal_effect_slope: float,
    risk_orthogonal_effect_intercept: float,
    risk_orthogonal_effect_scale: float,
    amplitude: float,
    sparse_threshold: float,
    mechanism_shift: float,
) -> np.ndarray:
    if scenario == "exact_null":
        return np.zeros(len(p0), dtype=float)
    if scenario == "constant_benefit":
        return np.full(len(p0), amplitude, dtype=float)
    if scenario == "smooth_heterogeneous":
        return amplitude * (0.5 + 0.5 * np.tanh(score))
    if scenario == "risk_correlated":
        risk_z = _standardize(p0, train_p0_mean, train_p0_scale)
        return amplitude * (0.5 + 0.5 * np.tanh(risk_z))
    if scenario == "risk_orthogonal":
        raw_effect = np.tanh(risk_orthogonal_score)
        residual = raw_effect - (
            risk_orthogonal_effect_slope * p0
            + risk_orthogonal_effect_intercept
        )
        return amplitude * residual / risk_orthogonal_effect_scale
    if scenario == "sparse_benefit":
        return amplitude * (score >= sparse_threshold).astype(float)
    if scenario == "mixed_benefit_harm":
        return amplitude * np.tanh(score)
    if scenario == "mechanism_shift":
        shift = 0.0 if split_name == "train" else mechanism_shift
        return amplitude * (0.5 + 0.5 * np.tanh(score + shift))
    raise ValueError(f"unknown scenario: {scenario}")

def generate_scenario_splits(
    base_splits: Mapping[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    scenario: str,
    random_seed: int,
    parameter_seed: int | None = None,
    effect_amplitude: float = 0.02,
    sparse_quantile: float = 0.70,
    mechanism_shift: float = 0.50,
) -> dict:
    """Apply one response scenario to DGP v2/v3 splits.

    The upstream true_p0 and true_propensity are retained. Treatment and
    observed outcomes are redrawn using independent deterministic streams.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if random_seed < 0:
        raise ValueError("random_seed must be non-negative")
    if parameter_seed is not None and parameter_seed < 0:
        raise ValueError("parameter_seed must be non-negative when supplied")
    if not 0.0 <= effect_amplitude <= 0.10:
        raise ValueError("effect_amplitude must be in [0, 0.10]")
    if not 0.50 < sparse_quantile < 1.0:
        raise ValueError("sparse_quantile must be in (0.50, 1.0)")
    if mechanism_shift < 0.0:
        raise ValueError("mechanism_shift must be non-negative")

    feature_names = _validate_splits(base_splits)
    coefficient_mean = np.array([0.65, -0.45, 0.25], dtype=float)
    coefficient_sd = np.array([0.06, 0.06, 0.025], dtype=float)
    if parameter_seed is None:
        coefficients = coefficient_mean.copy()
    else:
        parameter_rng = np.random.default_rng(parameter_seed)
        coefficients = coefficient_mean + parameter_rng.normal(0.0, coefficient_sd)
    scores, score_parameters = _feature_scores(base_splits, coefficients)
    score_parameters["parameter_seed"] = parameter_seed
    score_parameters["coefficient_distribution"] = {
        "family": "independent_normal_by_coefficient",
        "mean": coefficient_mean.tolist(),
        "standard_deviation": coefficient_sd.tolist(),
        "note": "exploratory parameter perturbation; not a frozen confirmatory distribution",
    }
    train_p0 = base_splits["train"]["true_p0"].to_numpy(dtype=float)
    train_p0_mean = float(train_p0.mean())
    train_p0_scale = max(float(train_p0.std()), 1e-8)
    sparse_threshold = float(np.quantile(scores["train"], sparse_quantile))

    raw_orthogonal_train = np.tanh(scores["train_risk_orthogonal"])
    centered_p0 = train_p0 - train_p0_mean
    p0_ss = float(np.dot(centered_p0, centered_p0))
    orthogonal_slope = (
        float(np.dot(centered_p0, raw_orthogonal_train - raw_orthogonal_train.mean()) / p0_ss)
        if p0_ss > 1e-12 else 0.0
    )
    orthogonal_intercept = float(raw_orthogonal_train.mean() - orthogonal_slope * train_p0_mean)
    orthogonal_train_residual = raw_orthogonal_train - (
        orthogonal_slope * train_p0 + orthogonal_intercept
    )
    orthogonal_scale = max(float(np.max(np.abs(orthogonal_train_residual))), 1e-8)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for split_index, split_name in enumerate(_SPLIT_ORDER):
        source = base_splits[split_name].copy().reset_index(drop=True)
        p0 = source["true_p0"].to_numpy(dtype=float)
        delta_p = _scenario_response(
            scenario, split_name, scores[split_name],
            scores[f"{split_name}_risk_orthogonal"], p0,
            train_p0_mean=train_p0_mean,
            train_p0_scale=train_p0_scale,
            risk_orthogonal_effect_slope=orthogonal_slope,
            risk_orthogonal_effect_intercept=orthogonal_intercept,
            risk_orthogonal_effect_scale=orthogonal_scale,
            amplitude=effect_amplitude,
            sparse_threshold=sparse_threshold,
            mechanism_shift=mechanism_shift,
        )
        p1 = p0 - delta_p
        if not np.isfinite(p1).all() or (p1 < 0.0).any() or (p1 > 1.0).any():
            raise ValueError(
                f"{split_name}: scenario produces invalid p1; reduce effect_amplitude "
                "or revise the predeclared response function"
            )

        propensity = source["true_propensity"].to_numpy(dtype=float)
        assignment_rng, outcome_rng = (
            np.random.default_rng(stream)
            for stream in np.random.SeedSequence(
                [int(random_seed), split_index, 9137]
            ).spawn(2)
        )
        treatment = assignment_rng.binomial(1, propensity).astype(np.int8)
        outcome = outcome_rng.binomial(
            1, np.where(treatment == 1, p1, p0)
        ).astype(np.int8)

        frame = source.copy()
        frame["A"] = treatment
        frame["Y"] = outcome
        frame["true_p1"] = p1
        frame["true_delta_p"] = delta_p
        frame["true_effect_y1_minus_y0"] = -delta_p
        frame["true_incremental_net_value"] = (
            delta_p * frame["synthetic_value_at_risk"].to_numpy(dtype=float)
            - frame["synthetic_treatment_cost"].to_numpy(dtype=float)
        )
        frame.to_csv(output / f"{split_name}_uplift.csv", index=False)
        result[split_name] = frame

    manifest = {
        "scenario_version": SCENARIO_VERSION,
        "scenario": scenario,
        "random_seed": int(random_seed),
        "parameter_seed": int(parameter_seed) if parameter_seed is not None else None,
        "effect_amplitude": float(effect_amplitude),
        "sparse_quantile": float(sparse_quantile),
        "sparse_threshold_train": sparse_threshold,
        "mechanism_shift_validation_test": float(mechanism_shift),
        "estimand": "true_delta_p = p0 - p1; positive means churn reduction",
        "outcome": "Bernoulli(p1 if A=1 else p0); Y=1 means six-month churn",
        "assignment": "Bernoulli(upstream true_propensity); independent random stream",
        "source_feature_names": list(feature_names),
        "truth_columns_excluded_from_features": sorted(_NONFEATURE_COLUMNS),
        "score_parameters": score_parameters,
        "train_p0_mean": train_p0_mean,
        "train_p0_scale": train_p0_scale,
        "risk_orthogonal_effect_projection": {
            "method": "train_only_linear_projection_of_raw_effect_on_true_p0",
            "slope": orthogonal_slope,
            "intercept": orthogonal_intercept,
            "residual_scale_max_abs_train": orthogonal_scale,
            "train_covariance_after_projection": float(np.mean(
                (train_p0 - train_p0_mean) * (orthogonal_train_residual - orthogonal_train_residual.mean())
            )),
            "scope_note": "zero linear covariance of true_delta_p with true_p0 on train by construction; not statistical independence",
        },
        "achieved": {
            split_name: {
                "mean_true_delta_p": float(result[split_name]["true_delta_p"].mean()),
                "beneficial_fraction": float((result[split_name]["true_delta_p"] > 0).mean()),
                "harmful_fraction": float((result[split_name]["true_delta_p"] < 0).mean()),
                "null_fraction": float((result[split_name]["true_delta_p"] == 0).mean()),
                "treatment_rate": float(result[split_name]["A"].mean()),
                "outcome_rate": float(result[split_name]["Y"].mean()),
            }
            for split_name in _SPLIT_ORDER
        },
        "source_split_sha256": {
            split_name: _sha256_frame(base_splits[split_name])
            for split_name in _SPLIT_ORDER
        },
        "output_files_sha256": {
            f"{split_name}_uplift.csv": hashlib.sha256(
                (output / f"{split_name}_uplift.csv").read_bytes()
            ).hexdigest()
            for split_name in _SPLIT_ORDER
        },
        "limitations": [
            "Fixed Phase 1 covariate rows; repeated seeds do not quantify new-population uncertainty.",
            "Risk-orthogonal true_delta_p has zero linear covariance with true_p0 on train by construction; this is not statistical independence.",
            "Potential-outcome truth columns are evaluation-only and must never enter learner features.",
            "All economics are synthetic and do not establish real campaign value or ROI.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"splits": result, "manifest": manifest}
