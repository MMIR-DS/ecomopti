"""Build a clearly synthetic Phase 4 example artifact for the local demo.

This is an illustrative deterministic data generator, not a causal model and
not a source of observed treatment effects or business outcomes.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = "val"
SPLIT_PATH = ROOT / "data" / "splits" / f"{SPLIT}.csv"
OUTPUT = ROOT / "artifacts" / "phase4" / "known_synthetic_truth_val.csv"


def main() -> None:
    customers = pd.read_csv(
        SPLIT_PATH, usecols=["customerID", "MonthlyCharges", "tenure"]
    )
    if customers.empty or customers["customerID"].isna().any():
        raise ValueError("Phase 1 validation split must contain non-empty customer IDs")
    if customers["customerID"].duplicated().any():
        raise ValueError("Phase 1 validation split contains duplicate customer IDs")

    charges = pd.to_numeric(customers["MonthlyCharges"], errors="coerce").to_numpy(dtype=float)
    tenure = pd.to_numeric(customers["tenure"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(charges).all() or not np.isfinite(tenure).all():
        raise ValueError("Phase 1 charges and tenure must be finite for this synthetic example")

    score = -1.5 + 0.5 * (tenure < 12).astype(float) + 0.2 * ((charges - 70.0) / 30.0)
    p0 = 1.0 / (1.0 + np.exp(-score))
    synthetic_effect = 0.02 + 0.01 * (tenure < 12).astype(float)
    p1 = np.clip(p0 - synthetic_effect, 0.0, 1.0)
    treatment_cost = 2.0 + 1.0 * (tenure < 12).astype(float)

    artifact = pd.DataFrame({
        "customerID": customers["customerID"].astype(str),
        "base_churn_probability": p0,
        "treated_churn_probability": p1,
        "treatment_cost": treatment_cost,
        "artifact_type": "synthetic_six_month_p0_p1",
        "estimand": "six_month_churn_probability",
        "horizon_months": 6,
        "split": SPLIT,
        "source_commit": os.environ.get("SOURCE_COMMIT", os.environ.get("GITHUB_SHA", "local-synthetic-example")),
        "truth_status": "known_synthetic_truth",
    })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    artifact.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(artifact)} synthetic rows to {OUTPUT}")
    print("WARNING: illustrative synthetic truth only; not suitable for customer targeting.")


if __name__ == "__main__":
    main()
