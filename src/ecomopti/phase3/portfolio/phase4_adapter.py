"""Build a Phase 3 estimated-effect artifact for the Phase 4 simulator.

Version A deliberately combines known synthetic baseline risk (p0) with an
estimated treatment effect (tau_hat). It does not consume true treated
outcomes or expose simulator truth to the optimizer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


ARTIFACT_TYPE = "estimated_tau_with_known_synthetic_p0"
ESTIMAND = "six_month_churn_probability"
EVIDENCE_STATUS = "estimated_effect_known_synthetic_baseline"
HORIZON_MONTHS = 6


class Phase34ArtifactError(ValueError):
    """Raised when Phase 3 predictions cannot form a valid Phase 4 artifact."""


def build_estimated_prediction_artifact(
    scenario_frame: pd.DataFrame,
    estimated_tau,
    *,
    split: str,
    source_commit: str,
    model_name: str,
    model_version: str = "phase3-meta-learner-v1",
) -> pd.DataFrame:
    """Create ID-keyed p0/p1 inputs using true synthetic p0 and estimated tau.

    Sign convention: tau_hat = E[Y(1)-Y(0)|X], with Y=1 meaning churn.
    Therefore p1_hat = p0 + tau_hat; negative tau_hat is beneficial.
    Values outside [0, 1] are rejected, never clipped.
    """
    if not isinstance(scenario_frame, pd.DataFrame) or scenario_frame.empty:
        raise Phase34ArtifactError("scenario_frame must be a non-empty DataFrame")
    if split not in {"train", "val", "test"}:
        raise Phase34ArtifactError("split must be train, val, or test")
    for value, label in ((source_commit, "source_commit"), (model_name, "model_name"),
                         (model_version, "model_version")):
        if not isinstance(value, str) or not value.strip():
            raise Phase34ArtifactError("{} must be a non-empty string".format(label))

    required = {"customerID", "true_p0", "synthetic_treatment_cost"}
    missing = sorted(required - set(scenario_frame.columns))
    if missing:
        raise Phase34ArtifactError("scenario_frame missing required columns: {}".format(missing))

    ids = scenario_frame["customerID"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise Phase34ArtifactError("customerID values must be present and non-empty")
    normalized_ids = ids.astype(str)
    if normalized_ids.duplicated().any():
        raise Phase34ArtifactError("customerID values must be unique")

    p0 = pd.to_numeric(scenario_frame["true_p0"], errors="coerce").to_numpy(dtype=float)
    tau = np.asarray(estimated_tau, dtype=float).reshape(-1)
    costs = pd.to_numeric(
        scenario_frame["synthetic_treatment_cost"], errors="coerce"
    ).to_numpy(dtype=float)
    if len(tau) != len(scenario_frame):
        raise Phase34ArtifactError("estimated_tau must align exactly with scenario rows")
    if not np.isfinite(p0).all() or not np.isfinite(tau).all() or not np.isfinite(costs).all():
        raise Phase34ArtifactError("p0, estimated_tau, and treatment_cost must be finite")
    if ((p0 < 0.0) | (p0 > 1.0)).any():
        raise Phase34ArtifactError("known synthetic p0 values must be within [0, 1]")
    if (costs < 0.0).any():
        raise Phase34ArtifactError("synthetic treatment costs cannot be negative")

    p1 = p0 + tau
    if ((p1 < 0.0) | (p1 > 1.0)).any():
        invalid = int(((p1 < 0.0) | (p1 > 1.0)).sum())
        raise Phase34ArtifactError(
            "{} estimated treated probabilities fall outside [0, 1]; "
            "predictions are rejected without clipping".format(invalid)
        )

    return pd.DataFrame({
        "customerID": normalized_ids.to_numpy(),
        "base_churn_probability": p0,
        "treated_churn_probability": p1,
        "estimated_tau": tau,
        "treatment_cost": costs,
        "artifact_type": ARTIFACT_TYPE,
        "estimand": ESTIMAND,
        "horizon_months": HORIZON_MONTHS,
        "split": split,
        "source_commit": source_commit.strip(),
        "model_name": model_name.strip(),
        "model_version": model_version.strip(),
        "evidence_status": EVIDENCE_STATUS,
    })


def write_estimated_prediction_artifact(
    artifact: pd.DataFrame, path: str | Path
) -> Path:
    """Write a validated artifact as CSV and return its resolved path."""
    required = {
        "customerID", "base_churn_probability", "treated_churn_probability",
        "estimated_tau", "treatment_cost", "artifact_type", "estimand",
        "horizon_months", "split", "source_commit", "model_name",
        "model_version", "evidence_status",
    }
    if not isinstance(artifact, pd.DataFrame) or required - set(artifact.columns):
        raise Phase34ArtifactError("artifact does not satisfy the Phase 3-to-4 schema")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    artifact.to_csv(destination, index=False)
    return destination.resolve()
