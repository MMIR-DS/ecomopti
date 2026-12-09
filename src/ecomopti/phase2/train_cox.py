"""Train the Cox proportional-hazards model with a persisted feature contract."""
import logging
import joblib
import pandas as pd
from lifelines import CoxPHFitter
from .config import MODELS_DIR, PENALIZER
from .data_loader import load_train_processed
from .feature_contract import survival_feature_frame, save_feature_contract

logger = logging.getLogger("phase2.train_cox")


def main():
    logger.info("Training Cox PH model...")
    train = load_train_processed()
    X = survival_feature_frame(train)
    df_cox = pd.concat([train[["E", "T"]].reset_index(drop=True),
                        X.reset_index(drop=True)], axis=1)
    cox = CoxPHFitter(penalizer=PENALIZER)
    cox.fit(df_cox, duration_col="T", event_col="E", show_progress=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(cox, MODELS_DIR / "cox_model.pkl")
    save_feature_contract(MODELS_DIR, "cox", X.columns)
    summary = cox.summary.copy()
    summary["hazard_ratio"] = summary["exp(coef)"]
    summary.to_csv(MODELS_DIR / "cox_summary.csv", index=False)
    logger.info("Saved Cox model and ordered feature contract.")


if __name__ == "__main__":
    main()
