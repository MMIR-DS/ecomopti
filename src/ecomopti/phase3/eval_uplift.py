"""Evaluate CATE recovery and expected policy value against known potential outcomes."""
import json
import numpy as np
from ecomopti.phase3.config import ARTIFACTS_DIR, MODELS_DIR
from ecomopti.phase3.loader import load_processed_split
from ecomopti.phase3.metrics_uplift import evaluate_cate_and_policy

def main():
    results = {"dgp_version": "causal_dgp_v2",
               "semantics": "Y=1 churn; A=1 treatment; tau=E[Y(1)-Y(0)|X]; negative is beneficial",
               "policy_value_unit": "expected churn probability; not revenue, CLV, margin or ROI",
               "models": {}}
    for split in ("val", "test"):
        data = load_processed_split(split)
        for model in ("s_learner", "dr_learner", "ensemble"):
            pred = np.load(MODELS_DIR / (model + "_pred_" + split + ".npy"))
            results["models"][model + "_" + split] = evaluate_cate_and_policy(
                pred, data["meta"]["p0_churn"], data["meta"]["p1_churn"],
                random_state=42 + (0 if split == "val" else 100))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "causal_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
