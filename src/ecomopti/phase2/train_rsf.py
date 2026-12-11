"""Train Random Survival Forest with a persisted ordered feature contract."""
import logging
import joblib
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sklearn.inspection import permutation_importance
from .config import MODELS_DIR, RANDOM_STATE, RSF_N_ESTIMATORS, COMPUTE_PERMUTATION_IMPORTANCE
from .data_loader import load_train_processed, load_processed
from .feature_contract import survival_feature_frame, save_feature_contract

logger = logging.getLogger("phase2.train_rsf")


def main():
    logger.info("Training Random Survival Forest...")
    df = load_train_processed()
    X = survival_feature_frame(df)
    y = Surv.from_dataframe(event="E", time="T", data=df)
    model = RandomSurvivalForest(
        n_estimators=RSF_N_ESTIMATORS,
        min_samples_split=10,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "rsf_model.pkl", compress=3)
    save_feature_contract(MODELS_DIR, "rsf", X.columns)
    if COMPUTE_PERMUTATION_IMPORTANCE:
        # Held-out validation rows avoid optimistic in-sample importance estimates.
        validation = load_processed("val")
        X_validation = survival_feature_frame(validation, X.columns)
        y_validation = Surv.from_dataframe(event="E", time="T", data=validation)
        result = permutation_importance(
            model, X_validation, y_validation, n_repeats=5,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        importance = pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "evaluation_split": "val",
            "scoring_metric": "estimator_default_score",
        }).sort_values("importance_mean", ascending=False)
        importance.to_csv(MODELS_DIR / "rsf_feature_importance.csv", index=False)
    logger.info("RSF training complete; ordered feature contract saved.")


if __name__ == "__main__":
    main()
