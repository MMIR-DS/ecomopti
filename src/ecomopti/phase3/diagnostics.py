"""Validate DGP algebra and the true assignment mechanism."""
import numpy as np
from ecomopti.phase3.config import PROPENSITY_BOUNDS
from ecomopti.phase3.loader import load_processed_split

def validate_split(split):
    data = load_processed_split(split)
    e, p0, p1 = data["propensity"], data["meta"]["p0_churn"], data["meta"]["p1_churn"]
    tau, absolute = data["meta"]["tau_cate_churn"], data["meta"]["absolute_churn_reduction"]
    lo, hi = PROPENSITY_BOUNDS
    if e.min() < lo - 1e-10 or e.max() > hi + 1e-10:
        raise ValueError("True propensity violates predeclared overlap bounds.")
    if not np.allclose(tau, p1 - p0) or not np.allclose(absolute, p0 - p1):
        raise ValueError("Potential outcome truth columns are algebraically inconsistent.")
    if (p1 > p0 + 1e-12).any():
        raise ValueError("DGP v2 must not encode harmful treatment.")
    return {"n": len(e), "treatment_rate": float(data["A"].mean()),
            "mean_true_propensity": float(e.mean()), "true_propensity_min": float(e.min()),
            "true_propensity_max": float(e.max()), "mean_p0_churn": float(p0.mean()),
            "mean_p1_churn": float(p1.mean()), "mean_tau_cate_churn": float(tau.mean())}

def run_phase3_diagnostics():
    return {s: validate_split(s) for s in ("train", "val", "test")}
