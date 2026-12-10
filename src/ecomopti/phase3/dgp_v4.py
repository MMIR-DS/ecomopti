"""Stage C v4 DGP: fixed baseline/propensity, outer response draws, inner resampling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from ecomopti.phase3.dgp_v2 import generate_v2_splits


@dataclass(frozen=True)
class ResponseParameters:
    dgp_seed: int
    coefficients: tuple[float, float, float]
    amplitude: float
    charge_mean: float
    charge_scale: float
    tenure_mean: float
    tenure_scale: float
    threshold: float
    harmful_fraction: float = 0.35


def freeze_response_parameters(
    base_splits: Mapping[str, pd.DataFrame], dgp_seed: int,
    harmful_fraction: float = 0.35,
) -> ResponseParameters:
    """Draw one response function; its scaling and threshold stay fixed within outer DGP."""
    if set(base_splits) != {"train", "val", "test"}:
        raise ValueError("base_splits must contain train, val, and test")
    if dgp_seed < 0 or not 0.0 < harmful_fraction < 1.0:
        raise ValueError("invalid DGP seed or harmful_fraction")
    train = base_splits["train"]
    charges = train["MonthlyCharges"].to_numpy(dtype=float)
    tenure = train["tenure"].to_numpy(dtype=float)
    charge_mean = float(charges.mean())
    charge_scale = max(float(charges.std()), 1.0)
    tenure_mean = float(tenure.mean())
    tenure_scale = max(float(tenure.std()), 1.0)
    monthly = train.get("Contract_Month-to-month", pd.Series(np.zeros(len(train)))).to_numpy(dtype=float)
    rng = np.random.default_rng(dgp_seed)
    coefficients = np.array([0.55, 0.35, 0.20]) + rng.normal(
        loc=0.0, scale=[0.06, 0.06, 0.025], size=3
    )
    amplitude = float(0.035 * rng.uniform(0.85, 1.15))
    score = (
        coefficients[0] * (tenure - tenure_mean) / tenure_scale
        + coefficients[1] * (charges - charge_mean) / charge_scale
        + coefficients[2] * monthly
    )
    threshold = float(np.quantile(score, harmful_fraction))
    return ResponseParameters(
        dgp_seed=int(dgp_seed),
        coefficients=tuple(float(x) for x in coefficients),
        amplitude=amplitude,
        charge_mean=charge_mean,
        charge_scale=charge_scale,
        tenure_mean=tenure_mean,
        tenure_scale=tenure_scale,
        threshold=threshold,
        harmful_fraction=harmful_fraction,
    )


def _response_effect(frame: pd.DataFrame, params: ResponseParameters) -> np.ndarray:
    charges = frame["MonthlyCharges"].to_numpy(dtype=float)
    tenure = frame["tenure"].to_numpy(dtype=float)
    monthly = frame.get("Contract_Month-to-month", pd.Series(np.zeros(len(frame)))).to_numpy(dtype=float)
    score = (
        params.coefficients[0] * (tenure - params.tenure_mean) / params.tenure_scale
        + params.coefficients[1] * (charges - params.charge_mean) / params.charge_scale
        + params.coefficients[2] * monthly
    )
    return params.amplitude * np.tanh(score - params.threshold)


def resample_and_generate(
    base_splits: Mapping[str, pd.DataFrame],
    params: ResponseParameters,
    *,
    random_seed: int,
    resample_seed: int,
) -> dict[str, pd.DataFrame]:
    """Bootstrap each fixed Phase 1 split independently; regenerate A and Y.

    Baseline risk and assignment propensity are inherited from one frozen,
    train-only v2 realization. Only the response function changes by outer draw.
    """
    if random_seed < 0 or resample_seed < 0:
        raise ValueError("seeds must be non-negative")
    generated: dict[str, pd.DataFrame] = {}
    for split_index, split_name in enumerate(("train", "val", "test")):
        source = base_splits[split_name]
        if source.empty:
            raise ValueError(f"{split_name} split is empty")
        sample_rng = np.random.default_rng(
            np.random.SeedSequence([resample_seed, split_index, 4409])
        )
        indices = sample_rng.integers(0, len(source), size=len(source))
        frame = source.iloc[indices].copy().reset_index(drop=True)
        frame["customerID"] = [f"bootstrap-{split_name}-{random_seed}-{i}" for i in range(len(frame))]

        p0 = frame["true_p0"].to_numpy(dtype=float)
        propensity = frame["true_propensity"].to_numpy(dtype=float)
        delta_p = _response_effect(frame, params)
        p1 = p0 - delta_p
        if not np.isfinite(p1).all() or (p1 < 0.0).any() or (p1 > 1.0).any():
            raise ValueError(f"{split_name}: invalid potential-outcome probability")
        if not np.isfinite(propensity).all() or (propensity <= 0.0).any() or (propensity >= 1.0).any():
            raise ValueError(f"{split_name}: invalid propensity")

        streams = np.random.SeedSequence([random_seed, split_index, 7103]).spawn(2)
        assignment_rng, outcome_rng = (np.random.default_rng(stream) for stream in streams)
        treatment = assignment_rng.binomial(1, propensity).astype(np.int8)
        observed_risk = np.where(treatment == 1, p1, p0)
        outcome = outcome_rng.binomial(1, observed_risk).astype(np.int8)

        frame["A"] = treatment
        frame["Y"] = outcome
        frame["true_p1"] = p1
        frame["true_delta_p"] = delta_p
        frame["true_effect_y1_minus_y0"] = p1 - p0
        generated[split_name] = frame
    return generated


def build_fixed_baseline_and_propensity(
    phase1_splits: Mapping[str, pd.DataFrame], output_dir,
    *, baseline_seed: int = 85001, baseline_target: float = 0.18,
) -> dict[str, pd.DataFrame]:
    """Create the one fixed train-only risk/propensity realization for confirmation."""
    result = generate_v2_splits(
        phase1_splits, output_dir, seed=baseline_seed,
        baseline_target=baseline_target,
        assignment_rate=0.35, harmful_fraction=0.35,
    )
    return result["splits"]


# Vendored unchanged into Stage D branch from Stage C v4 source commit 4932d98c5e893278212055bcb767ad8bc4e893ad.
