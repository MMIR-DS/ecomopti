"""Optional plots for DGP-v2 CATE calibration and policy evaluation."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ecomopti.phase3.config import MODELS_DIR, PLOTS_DIR, ARTIFACTS_DIR
from ecomopti.phase3.loader import load_processed_split

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_processed_split("test")
    truth = data["meta"]["tau_cate_churn"]
    metrics_path = ARTIFACTS_DIR / "causal_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    for model in ("s_learner", "dr_learner", "ensemble"):
        pred = np.load(MODELS_DIR / (model + "_pred_test.npy"))
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(truth, pred, alpha=0.35, s=12)
        low = min(float(truth.min()), float(pred.min()))
        high = max(float(truth.max()), float(pred.max()))
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_xlabel("True churn CATE: p1 - p0")
        ax.set_ylabel("Predicted churn CATE")
        ax.set_title("{} — test CATE recovery".format(model.replace("_", " ").title()))
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / (model + "_cate_recovery.png"), dpi=140)
        plt.close(fig)

if __name__ == "__main__":
    main()
