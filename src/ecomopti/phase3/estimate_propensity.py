"""Fit a diagnostic propensity model; preserve and validate the known true assignment probability."""
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from ecomopti.phase3.config import MODELS_DIR, PROCESSED_DIR, PROPENSITY_BOUNDS, SPLITS
from ecomopti.phase3.loader import load_processed_split

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_processed_split("train")
    model = LogisticRegression(max_iter=3000, random_state=42)
    model.fit(train["X"], train["A"])
    joblib.dump(model, MODELS_DIR / "propensity_model.pkl")
    report = {}
    lo, hi = PROPENSITY_BOUNDS
    for split in SPLITS:
        data = load_processed_split(split)
        true_e = data["propensity"]
        estimate = model.predict_proba(data["X"])[:, 1]
        if true_e.min() < lo - 1e-10 or true_e.max() > hi + 1e-10:
            raise ValueError("Known DGP propensity violates predeclared overlap bounds.")
        report[split] = {"true_min": float(true_e.min()), "true_max": float(true_e.max()),
                         "estimated_min": float(estimate.min()), "estimated_max": float(estimate.max()),
                         "assignment_rate": float(data["A"].mean()), "mean_true_propensity": float(true_e.mean()),
                         "brier_vs_assignment": float(brier_score_loss(data["A"], estimate)),
                         "log_loss": float(log_loss(data["A"], estimate))}
    (PROCESSED_DIR / "propensity_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
