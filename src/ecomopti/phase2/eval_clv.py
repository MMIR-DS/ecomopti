"""Evaluate the model-derived six-month charge proxy, not observed CLV."""
import json
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from .config import MODELS_DIR, ARTIFACTS_DIR

logger = logging.getLogger("phase2.eval_clv")


def main():
    model = joblib.load(MODELS_DIR / "clv_model.pkl")
    estimator_name = "{}.{}".format(model.__class__.__module__, model.__class__.__name__)
    metrics = {"estimator": estimator_name, "estimator_contract": "lightgbm.LGBMRegressor"}
    for split in ("train", "val", "test"):
        path = ARTIFACTS_DIR / f"clv_{split}_predictions.csv"
        frame = pd.read_csv(path)
        if "proxy_target" not in frame or "predicted_clv_proxy" not in frame:
            raise ValueError(f"{split} predictions must use explicit proxy column names.")
        target = frame["proxy_target"].to_numpy(dtype=float)
        prediction = frame["predicted_clv_proxy"].to_numpy(dtype=float)
        if len(target) == 0 or len(target) != len(prediction):
            raise ValueError(f"Invalid proxy predictions for {split}.")
        if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
            raise ValueError(f"Non-finite proxy values for {split}.")
        mae = float(mean_absolute_error(target, prediction))
        r2 = float(r2_score(target, prediction))
        mape = float(mean_absolute_percentage_error(target, prediction))
        metrics[split] = {
            "target_name": "CLV_6_proxy",
            "target_semantics": (
                "Cox six-month survival probability multiplied by monthly charges "
                "and horizon; model-derived illustrative proxy, not observed future revenue or CLV."
            ),
            "mae": mae,
            "r2": r2,
            "mape": mape,
            "mean_proxy_target": float(target.mean()),
            "mean_predicted_proxy": float(prediction.mean()),
        }
        logger.info("%s proxy: MAE=%.3f | R2=%.4f | MAPE=%.2f%%",
                    split.upper(), mae, r2, 100 * mape)
    (MODELS_DIR / "clv_metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Saved proxy-target evaluation metrics.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
