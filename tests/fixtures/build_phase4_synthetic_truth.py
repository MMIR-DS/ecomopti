"""Create a deterministic TEST-ONLY known-truth artifact for Phase 4 CI.

This synthetic mechanism is solely an integration fixture. It is not a validated
causal model, not a Phase 3 output, and not a real campaign recommendation.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = "val"
ROOT = Path(__file__).resolve().parents[2]
SPLIT_PATH = ROOT / "data" / "splits" / "{}.csv".format(SPLIT)
OUTPUT = ROOT / "artifacts" / "phase4" / "ci_known_synthetic_truth_{}.csv".format(SPLIT)


def main():
    customers = pd.read_csv(SPLIT_PATH, usecols=["customerID", "MonthlyCharges", "tenure"])
    if customers.empty or customers["customerID"].isna().any():
        raise ValueError("Phase 1 validation split must contain non-empty customer IDs")
    if customers["customerID"].duplicated().any():
        raise ValueError("Phase 1 validation split contains duplicate customer IDs")

    charges = pd.to_numeric(customers["MonthlyCharges"], errors="coerce").to_numpy(dtype=float)
    tenure = pd.to_numeric(customers["tenure"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(charges).all() or not np.isfinite(tenure).all():
        raise ValueError("Phase 1 charges and tenure must be finite for this test fixture")

    score = -1.5 + 0.5 * (tenure < 12).astype(float) + 0.2 * ((charges - 70.0) / 30.0)
    p0 = 1.0 / (1.0 + np.exp(-score))
    synthetic_effect = 0.02 + 0.01 * (tenure < 12).astype(float)
    p1 = np.clip(p0 - synthetic_effect, 0.0, 1.0)
    treatment_cost = 2.0 + 1.0 * (tenure < 12).astype(float)

    commit = os.environ.get("GITHUB_SHA", "phase4-ci-test-fixture")
    artifact = pd.DataFrame(
        {
            "customerID": customers["customerID"].astype(str),
            "base_churn_probability": p0,
            "treated_churn_probability": p1,
            "treatment_cost": treatment_cost,
            "artifact_type": "synthetic_six_month_p0_p1",
            "estimand": "six_month_churn_probability",
            "horizon_months": 6,
            "split": SPLIT,
            "source_commit": commit,
            "truth_status": "known_synthetic_truth",
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    artifact.to_csv(OUTPUT, index=False)
    print("Wrote {} rows to {}".format(len(artifact), OUTPUT))


if __name__ == "__main__":
    main()
