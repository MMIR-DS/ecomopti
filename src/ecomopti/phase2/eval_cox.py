"""Evaluate Cox PH with censoring-aware metrics and explicit bootstrap diagnostics."""
import json
import logging
import joblib
import numpy as np
from lifelines.utils import concordance_index
from .config import MODELS_DIR, HORIZON_MONTHS, BOOTSTRAP_N, RANDOM_STATE
from .metrics import compute_brier_at_horizon, compute_dynamic_auc, bootstrap_c_index, censoring_support_limit
from .data_loader import load_processed
from .feature_contract import load_feature_contract, survival_feature_frame

logger = logging.getLogger("phase2.eval_cox")


def evaluate_split(split):
    logger.info("Evaluating Cox on %s", split)
    train = load_processed("train")
    df = load_processed(split)
    features = load_feature_contract(MODELS_DIR, "cox")
    X = survival_feature_frame(df, features)
    model = joblib.load(MODELS_DIR / "cox_model.pkl")
    risk = np.asarray(model.predict_partial_hazard(X)).reshape(-1)
    if not np.isfinite(risk).all():
        raise ValueError("Cox returned non-finite risk predictions.")
    c_index = float(concordance_index(df["T"], -risk, df["E"]))
    boot_mean, (ci_lower, ci_upper), bootstrap = bootstrap_c_index(
        model, df, n_bootstrap=BOOTSTRAP_N, random_state=RANDOM_STATE,
        feature_names=features, min_success_fraction=0.8,
    )
    survival = model.predict_survival_function(X, times=[HORIZON_MONTHS])
    survival_prob = np.asarray(survival.loc[HORIZON_MONTHS], dtype=float)
    brier = compute_brier_at_horizon(train, df, survival_prob, HORIZON_MONTHS)
    censoring_limit = censoring_support_limit(train)
    horizons = [
        h for h in (6, 12, 18)
        if h < min(train["T"].max(), df["T"].max(), censoring_limit)
    ]
    if not horizons:
        raise ValueError("No supported horizons available for cumulative/dynamic AUC.")
    aucs, mean_auc = compute_dynamic_auc(train, df, risk, horizons)
    result = {
        "model": "Cox PH",
        "split": split,
        "c_index": c_index,
        "c_index_bootstrap_mean": boot_mean,
        "c_index_ci_lower": ci_lower,
        "c_index_ci_upper": ci_upper,
        "bootstrap": bootstrap,
        "brier_ipcw_at_horizon": brier,
        "brier_horizon_months": HORIZON_MONTHS,
        "cumulative_dynamic_auc": {
            str(h): float(value) for h, value in zip(horizons, aucs)
        },
        "mean_cumulative_dynamic_auc": mean_auc,
        "censoring_support_limit_months": float(censoring_limit),
        "evaluation_note": (
            "IPCW metrics use the training split's censoring distribution; test "
            "follow-up beyond the last positive G(t) support is administratively "
            "censored at the recorded support limit."
        ),
    }
    (MODELS_DIR / f"{split}_metrics.json").write_text(json.dumps(result, indent=2))
    logger.info("%s: C-index=%.4f | IPCW Brier=%.4f | mean dynamic AUC=%.4f",
                split.upper(), c_index, brier, mean_auc)
    return result


def main():
    if not (MODELS_DIR / "cox_model.pkl").exists():
        raise FileNotFoundError("Cox model not found. Run train_cox.py first.")
    for split in ("val", "test"):
        evaluate_split(split)


if __name__ == "__main__":
    main()
