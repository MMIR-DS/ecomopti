"""S- and cross-fitted DR-learners with a consistent churn-CATE sign convention."""
import json
import logging
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error
from ecomopti.phase3.config import MODELS_DIR, RANDOM_STATE, SPLITS
from ecomopti.phase3.loader import load_processed_split

logger = logging.getLogger(__name__)

class SLearner:
    def __init__(self, model):
        self.model = model
    def effect(self, X):
        X = np.asarray(X, dtype=float)
        return self.model.predict(np.column_stack([X, np.ones(len(X))])) - self.model.predict(np.column_stack([X, np.zeros(len(X))]))

class DRLearner:
    def __init__(self, model):
        self.model_final = model
    def effect(self, X):
        return self.model_final.predict(np.asarray(X, dtype=float))

def _base(seed):
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.06,
        max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=1.0, random_state=seed)

def _tune(X, target, seed):
    search = GridSearchCV(_base(seed), {"max_leaf_nodes": [7, 15], "min_samples_leaf": [20, 40]},
        scoring="neg_root_mean_squared_error", cv=KFold(3, shuffle=True, random_state=seed), n_jobs=1)
    search.fit(X, target)
    return search.best_estimator_, {"best_params": search.best_params_, "cv_rmse": float(-search.best_score_)}

def cross_fitted_dr_pseudo_outcome(X, A, Y, n_splits=5, random_state=RANDOM_STATE):
    X, A, Y = np.asarray(X, float), np.asarray(A, int), np.asarray(Y, float)
    if len(X) != len(A) or len(A) != len(Y) or set(np.unique(A)) != {0, 1}:
        raise ValueError("X, A and Y must be aligned and both treatment arms present.")
    mu0, mu1, ehat = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
    for fold, (fit, hold) in enumerate(KFold(n_splits, shuffle=True, random_state=random_state).split(X)):
        propensity = LogisticRegression(max_iter=3000, random_state=random_state + fold)
        propensity.fit(X[fit], A[fit])
        ehat[hold] = propensity.predict_proba(X[hold])[:, 1]
        for arm, target in ((0, mu0), (1, mu1)):
            arm_fit = fit[A[fit] == arm]
            if len(arm_fit) < 10:
                raise ValueError("Insufficient rows in treatment arm {}".format(arm))
            outcome = _base(random_state + fold + arm)
            outcome.fit(X[arm_fit], Y[arm_fit])
            target[hold] = outcome.predict(X[hold])
    e = np.clip(ehat, 0.05, 0.95)
    score = mu1 - mu0 + A * (Y - mu1) / e - (1 - A) * (Y - mu0) / (1 - e)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite DR pseudo-outcome.")
    return score, {"raw_propensity_min": float(ehat.min()), "raw_propensity_max": float(ehat.max()),
                   "raw_below_05_pct": float((ehat < .05).mean() * 100),
                   "raw_above_95_pct": float((ehat > .95).mean() * 100),
                   "estimator_truncation": [0.05, 0.95]}

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_processed_split("train")
    X, A, Y = train["X"], train["A"], train["Y"]
    # Tuning and fitting use identical treatment-augmented [X,A] features.
    s_model, s_tuning = _tune(np.column_stack([X, A]), Y, RANDOM_STATE)
    s = SLearner(s_model)
    joblib.dump(s, MODELS_DIR / "s_learner.pkl")
    joblib.dump(s_model, MODELS_DIR / "s_learner_fitted.pkl")
    # The DR final stage is tuned on OOF DR pseudo-outcomes, never raw Y.
    dr_score, dr_diag = cross_fitted_dr_pseudo_outcome(X, A, Y)
    dr_model, dr_tuning = _tune(X, dr_score, RANDOM_STATE + 1)
    dr = DRLearner(dr_model)
    joblib.dump(dr, MODELS_DIR / "dr_learner.pkl")
    joblib.dump(dr_model, MODELS_DIR / "dr_learner_fitted.pkl")
    (MODELS_DIR / "training_diagnostics.json").write_text(json.dumps({
        "s_learner": {**s_tuning, "tuning_target": "observed binary churn outcome on [X,A]"},
        "dr_learner": {**dr_tuning, "tuning_target": "cross-fitted DR pseudo-outcome"},
        "dr_nuisance": dr_diag,
        "cate_semantics": "E[Y(1)-Y(0)|X], Y=1 churn; negative is beneficial",
        "dr_pseudo_outcome_rmse_in_sample": float(np.sqrt(mean_squared_error(dr_score, dr_model.predict(X)))),
    }, indent=2), encoding="utf-8")
    for split in SPLITS:
        data = load_processed_split(split)
        ps, pd = s.effect(data["X"]), dr.effect(data["X"])
        np.save(MODELS_DIR / ("s_learner_pred_" + split + ".npy"), ps)
        np.save(MODELS_DIR / ("dr_learner_pred_" + split + ".npy"), pd)
        np.save(MODELS_DIR / ("ensemble_pred_" + split + ".npy"), 0.5 * (ps + pd))
    logger.info("Phase 3 causal learners trained.")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
