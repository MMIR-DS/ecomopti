"""Compatibility re-exports for the Phase 3-to-Phase 4 adapter."""
from ecomopti.phase4.phase3_adapter import (
    ARTIFACT_TYPE,
    ESTIMAND,
    EVIDENCE_STATUS,
    HORIZON_MONTHS,
    Phase34ArtifactError,
    build_estimated_prediction_artifact,
    write_estimated_prediction_artifact,
)

__all__ = [
    "ARTIFACT_TYPE", "ESTIMAND", "EVIDENCE_STATUS", "HORIZON_MONTHS",
    "Phase34ArtifactError", "build_estimated_prediction_artifact",
    "write_estimated_prediction_artifact",
]
