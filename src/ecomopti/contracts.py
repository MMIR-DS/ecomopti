"""Shared scientific and data-integrity contracts for EcomOpti.

These contracts are intentionally independent of the pipeline stages. They make
feature, identity, assignment, and causal-estimand assumptions executable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from typing import Mapping, Optional, Sequence, Union

import numpy as np


ORACLE_OR_OUTCOME_COLUMNS = frozenset(
    {
        "customerID",
        "E",
        "T",
        "A",
        "Y",
        "true_uplift",
        "true_propensity",
        "true_p0",
        "true_p1",
        "true_cate",
        "absolute_churn_reduction",
        "synthetic_value_at_risk",
        "synthetic_treatment_cost",
    }
)


@dataclass(frozen=True)
class FeatureContract:
    """Ordered model feature list with explicit leakage exclusions."""

    feature_names: tuple[str, ...]
    version: str = "1.0"
    forbidden_columns: frozenset[str] = ORACLE_OR_OUTCOME_COLUMNS

    def __post_init__(self) -> None:
        if not self.feature_names:
            raise ValueError("feature_names must not be empty")
        if any(
            not isinstance(name, str) or not name.strip()
            for name in self.feature_names
        ):
            raise ValueError("feature names must be non-empty strings")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        leaked = set(self.feature_names).intersection(self.forbidden_columns)
        if leaked:
            raise ValueError(f"forbidden columns in model features: {sorted(leaked)}")

    def validate(self, observed_feature_names: Sequence[str]) -> tuple[str, ...]:
        """Require exact feature membership and order; never silently reorder."""
        observed = tuple(observed_feature_names)
        if observed != self.feature_names:
            raise ValueError(
                "feature contract mismatch: "
                f"expected {self.feature_names!r}, received {observed!r}"
            )
        return observed


def validate_customer_ids(
    customer_ids: Sequence[object],
    expected_ids: Optional[Sequence[object]] = None,
) -> tuple[str, ...]:
    """Validate non-empty unique IDs and optional exact row alignment."""
    def normalize(values: Sequence[object]) -> tuple[str, ...]:
        normalized = []
        for value in values:
            if value is None or (
                isinstance(value, (float, np.floating)) and np.isnan(value)
            ):
                raise ValueError("customer IDs must not be null or NaN")
            identifier = str(value).strip()
            if not identifier or identifier.casefold() in {
                "none", "nan", "<na>", "nat"
            }:
                raise ValueError("customer IDs must not be empty or missing")
            normalized.append(identifier)
        return tuple(normalized)

    ids = normalize(customer_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("customer IDs must be unique")
    if expected_ids is not None:
        expected = normalize(expected_ids)
        if ids != expected:
            raise ValueError("customer ID alignment mismatch")
    return ids


def validate_propensity(
    propensity: Union[Sequence[float], np.ndarray],
    lower: float = 0.05,
    upper: float = 0.95,
) -> np.ndarray:
    """Validate true/estimated assignment probabilities without clipping."""
    values = np.asarray(propensity, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("propensity must be a non-empty one-dimensional array")
    if not (0.0 < lower < upper < 1.0):
        raise ValueError("propensity bounds must satisfy 0 < lower < upper < 1")
    if not np.isfinite(values).all():
        raise ValueError("propensity values must be finite")
    if ((values < lower) | (values > upper)).any():
        raise ValueError(
            f"propensity values must lie in [{lower}, {upper}]; "
            "diagnostics must not be made valid by clipping"
        )
    return values


def sample_binary_treatment(
    propensity: Union[Sequence[float], np.ndarray],
    seed: int,
) -> np.ndarray:
    """Draw A ~ Bernoulli(e(X)) using an explicit reproducible seed."""
    values = np.asarray(propensity, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("propensity must be a non-empty one-dimensional array")
    if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("Bernoulli probabilities must be finite and in [0, 1]")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(seed).binomial(1, values).astype(np.int8)


@dataclass(frozen=True)
class ChurnEstimands:
    """Potential-outcome probabilities and treatment-effect quantities."""

    p0: np.ndarray
    p1: np.ndarray
    churn_cate: np.ndarray
    absolute_churn_reduction: np.ndarray
    relative_churn_reduction: np.ndarray


def derive_churn_estimands(
    baseline_churn_probability: Union[Sequence[float], np.ndarray],
    relative_churn_reduction: Union[Sequence[float], np.ndarray],
) -> ChurnEstimands:
    """Derive p1, churn CATE, and absolute/relative reduction consistently.

    Y=1 denotes churn. Therefore churn_cate = E[Y(1)-Y(0)|X] = p1-p0.
    A positive relative reduction is beneficial, so churn_cate is negative
    while absolute_churn_reduction = p0-p1 is positive.
    """
    p0 = np.asarray(baseline_churn_probability, dtype=float)
    relative = np.asarray(relative_churn_reduction, dtype=float)
    if p0.ndim != 1 or relative.ndim != 1 or p0.shape != relative.shape:
        raise ValueError("p0 and relative reduction must be 1-D arrays of equal shape")
    if p0.size == 0:
        raise ValueError("estimand inputs must not be empty")
    if not np.isfinite(p0).all() or not np.isfinite(relative).all():
        raise ValueError("estimand inputs must be finite")
    if ((p0 <= 0.0) | (p0 > 1.0)).any():
        raise ValueError(
            "baseline churn probabilities must be in (0, 1]; "
            "relative churn reduction is undefined when baseline risk is zero"
        )

    p1 = p0 * (1.0 - relative)
    if ((p1 < 0.0) | (p1 > 1.0)).any():
        raise ValueError("derived treated churn probabilities must be in [0, 1]")

    churn_cate = p1 - p0
    absolute_reduction = p0 - p1
    return ChurnEstimands(
        p0=p0,
        p1=p1,
        churn_cate=churn_cate,
        absolute_churn_reduction=absolute_reduction,
        relative_churn_reduction=relative,
    )


@dataclass(frozen=True)
class DGPManifest:
    """Serializable, split-invariant record of the synthetic DGP assumptions."""

    seed: int
    feature_names: tuple[str, ...]
    assignment_model: str
    assignment_parameters: Mapping[str, float]
    baseline_risk_model: str
    baseline_risk_parameters: Mapping[str, float]
    relative_reduction_model: str
    relative_reduction_parameters: Mapping[str, float]
    value_at_risk_model: str
    value_at_risk_parameters: Mapping[str, float]
    treatment_cost: float
    value_unit: str = "synthetic_value_unit"
    split_policy: str = "shared_dgp_parameters"
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("DGP seed must be non-negative")
        if (
            not self.feature_names
            or len(set(self.feature_names)) != len(self.feature_names)
        ):
            raise ValueError("DGP feature_names must be non-empty and unique")
        if set(self.feature_names).intersection(ORACLE_OR_OUTCOME_COLUMNS):
            raise ValueError(
                "DGP features must not include IDs, treatment, "
                "outcomes, or oracle fields"
            )
        if self.split_policy != "shared_dgp_parameters":
            raise ValueError(
                "split_policy must be shared_dgp_parameters for all data splits"
            )
        if self.value_unit != "synthetic_value_unit":
            raise ValueError(
                "economic values must use the explicit synthetic_value_unit"
            )
        if not math.isfinite(self.treatment_cost) or self.treatment_cost < 0:
            raise ValueError("treatment_cost must be finite and non-negative")
        for mapping_name in (
            "assignment_parameters",
            "baseline_risk_parameters",
            "relative_reduction_parameters",
            "value_at_risk_parameters",
        ):
            mapping = getattr(self, mapping_name)
            if any(not isinstance(key, str) or not math.isfinite(float(value))
                   for key, value in mapping.items()):
                raise ValueError(
                    f"{mapping_name} must contain finite numeric parameters"
                )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible manifest with stable field ordering."""
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        for key in (
            "assignment_parameters",
            "baseline_risk_parameters",
            "relative_reduction_parameters",
            "value_at_risk_parameters",
        ):
            payload[key] = dict(sorted(payload[key].items()))
        return payload

    def fingerprint(self) -> str:
        """Stable hash used to prove the same DGP specification across splits."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()
