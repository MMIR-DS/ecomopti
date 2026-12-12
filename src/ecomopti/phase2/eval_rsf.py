"""Evaluate RSF with censoring-aware metrics and supported training-derived time grids."""
import json
import logging
import joblib
import numpy as np
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.util import Surv
from .config import MODELS_DIR
from .data_loader import load_processed
from .feature_contract import load_feature_contract, survival_feature_frame
from .metrics import (
    compute_dynamic_auc, supported_auc_horizons,
    truncate_test_to_censoring_support,
)

logger = logging.getLogger("phase2.eval_rsf")


def _supported_time_grid(train, test, n_times=20):
    lower = max(float(train["T"].min()), float(test["T"].min()))
    upper = min(float(train["T"].max()), float(test["T"].max()))
    if not upper > lower:
        raise ValueError("Train/test follow-up intervals do not overlap.")
    start = np.nextafter(lower, upper)
    end = np.nextafter(upper, lower)
    grid = np.linspace(start, end, num=n_times)
    grid = np.unique(grid[grid > 0])
    if len(grid) < 2:
        raise ValueError("Insufficient overlapping follow-up support for IBS.")
    return grid


def evaluate_split(split):
    logger.info("Evaluating RSF on %s", split)
    train = load_processed("train")
    df = load_processed(split)
    features = load_feature_contract(MODELS_DIR, "rsf")
    X = survival_feature_frame(df, features)
    model = joblib.load(MODELS_DIR / "rsf_model.pkl")
    y_train = Surv.from_dataframe(event="E", time="T", data=train)
    y_test = Surv.from_dataframe(event="E", time="T", data=df)
    metric_df, censoring_limit = truncate_test_to_censoring_support(train, df)
    y_test_ipcw = Surv.from_dataframe(event="E", time="T", data=metric_df)
    risk = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if len(risk) != len(df) or not np.isfinite(risk).all():
        raise ValueError("RSF returned invalid or misaligned risk predictions.")
    event_field, time_field = y_test.dtype.names
    c_index = float(concordance_index_censored(
        y_test[event_field], y_test[time_field], risk
    )[0])
    times = _supported_time_grid(train, metric_df)
    survival_functions = model.predict_survival_function(X)
    survival_estimates = np.vstack([fn(times) for fn in survival_functions])
    if survival_estimates.shape != (len(df), len(times)):
        raise ValueError("RSF survival predictions are not aligned to rows/time grid.")
    if not np.isfinite(survival_estimates).all() or (
        (survival_estimates < 0) | (survival_estimates > 1)
    ).any():
        raise ValueError("RSF survival predictions must be finite probabilities in [0, 1].")
    ibs = float(integrated_brier_score(y_train, y_test_ipcw, survival_estimates, times))
    auc_horizons = supported_auc_horizons(train, df)
    aucs, mean_auc = compute_dynamic_auc(train, df, risk, auc_horizons)
    result = {
        "model": "Random Survival Forest",
        "split": split,
        "c_index": c_index,
        "integrated_brier_score_ipcw": ibs,
        "ibs_time_grid_months": [float(value) for value in times],
        "censoring_support_limit_months": float(censoring_limit),
        "cumulative_dynamic_auc": {
            str(horizon): float(value) for horizon, value in zip(auc_horizons, aucs)
        },
        "mean_cumulative_dynamic_auc": mean_auc,
        "cumulative_dynamic_auc_horizons_months": auc_horizons,
        "evaluation_note": (
            "IPCW metrics use the training split's censoring distribution; test "
            "follow-up beyond the last positive G(t) support is administratively "
            "censored at the recorded support limit."
        ),
    }
    logger.info("%s: C-index=%.4f | IPCW IBS=%.4f", split.upper(), c_index, ibs)
    return result


def main():
    if not (MODELS_DIR / "rsf_model.pkl").exists():
        raise FileNotFoundError("RSF model not found. Run train_rsf.py first.")
    results = {split: evaluate_split(split) for split in ("val", "test")}
    (MODELS_DIR / "rsf_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
