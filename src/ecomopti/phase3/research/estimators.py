"""Research-only CATE meta-learners with a common sklearn base learner.

All effects use tau(x) = E[Y(1) - Y(0) | X=x]. For churn outcomes where
Y=1 denotes churn, negative effects indicate beneficial treatment.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


SUPPORTED_LEARNERS = ("s", "t", "x", "r", "dr")
PROPENSITY_CLIP = (0.05, 0.95)
DEFAULT_N_SPLITS = 5
ESTIMATOR_CONFIG_VERSION = "1.0.0"
HIST_GRADIENT_BOOSTING_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 80,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 15,
    "l2_regularization": 1.0,
    "early_stopping": False,
}
PROPENSITY_LOGISTIC_PARAMS = {
    "C": 1.0,
    "max_iter": 3000,
    "solver": "lbfgs",
}


def _resolve_learner_params(learner_params=None):
    """Merge validated per-fit overrides with immutable baseline defaults."""
    supplied = dict(learner_params or {})
    allowed = {"hist_gradient_boosting", "propensity_logistic", "propensity_clip"}
    unexpected = set(supplied) - allowed
    if unexpected:
        raise ValueError(f"unsupported learner parameter groups: {sorted(unexpected)}")
    hgb = dict(HIST_GRADIENT_BOOSTING_PARAMS)
    logistic = dict(PROPENSITY_LOGISTIC_PARAMS)
    hgb_overrides = dict(supplied.get("hist_gradient_boosting") or {})
    logistic_overrides = dict(supplied.get("propensity_logistic") or {})
    unknown_hgb = set(hgb_overrides) - set(hgb)
    unknown_logistic = set(logistic_overrides) - set(logistic)
    if unknown_hgb or unknown_logistic:
        raise ValueError(
            "unsupported estimator parameters: "
            f"hist_gradient_boosting={sorted(unknown_hgb)}, "
            f"propensity_logistic={sorted(unknown_logistic)}"
        )
    hgb.update(hgb_overrides)
    logistic.update(logistic_overrides)
    clip = tuple(supplied.get("propensity_clip", PROPENSITY_CLIP))
    if len(clip) != 2 or not 0.0 < float(clip[0]) < float(clip[1]) < 1.0:
        raise ValueError("propensity_clip must satisfy 0 < lower < upper < 1")
    return hgb, logistic, tuple(float(value) for value in clip)


def learner_configuration_manifest(
    kind: str, *, random_state: int, n_splits: int = DEFAULT_N_SPLITS,
    learner_params=None
) -> dict:
    """Return the explicit, JSON-safe configuration used by one meta-learner."""
    if kind not in SUPPORTED_LEARNERS:
        raise ValueError(f"kind must be one of {SUPPORTED_LEARNERS}")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")
    hgb, logistic, propensity_clip = _resolve_learner_params(learner_params)
    base = {
        "estimator_config_version": ESTIMATOR_CONFIG_VERSION,
        "learner": kind,
        "random_state": int(random_state),
        "n_splits": int(n_splits) if kind in {"r", "dr"} else None,
        "base_estimator": {"class": "HistGradientBoostingRegressor", "parameters": hgb},
        "propensity_estimator": None,
        "propensity_clip": None,
    }
    if kind == "s":
        base["base_estimator"]["class"] = "HistGradientBoostingClassifier"
        base["components"] = {"outcome_model_seed_offset": 0, "treatment_feature": "appended_to_X"}
    elif kind == "t":
        base["base_estimator"]["class"] = "HistGradientBoostingClassifier"
        base["components"] = {"control_model_seed_offset": 0, "treated_model_seed_offset": 1}
    elif kind == "x":
        base["components"] = {
            "control_outcome_seed_offset": 0,
            "treated_outcome_seed_offset": 1,
            "control_effect_seed_offset": 2,
            "treated_effect_seed_offset": 3,
            "propensity_seed_offset": 4,
        }
        base["propensity_estimator"] = {
            "class": "LogisticRegression",
            "parameters": logistic,
            "prediction_clip": list(propensity_clip),
        }
        base["propensity_clip"] = list(propensity_clip)
    elif kind == "r":
        base["components"] = {
            "cross_fitting": "StratifiedKFold(shuffle=True)",
            "final_effect_seed_offset": 500,
            "nuisance_seed_offsets": "fold-specific; propensity=random_state+fold; outcome=random_state+100+fold",
        }
        base["base_estimator"]["role"] = "marginal_outcome_and_final_effect"
        base["propensity_estimator"] = {
            "class": "LogisticRegression",
            "parameters": logistic,
            "prediction_clip": list(propensity_clip),
        }
        base["propensity_clip"] = list(propensity_clip)
    elif kind == "dr":
        base["components"] = {
            "cross_fitting": "StratifiedKFold(shuffle=True)",
            "final_effect_seed_offset": 500,
            "nuisance_seed_offsets": "fold-specific; propensity=random_state+fold; arm outcomes=random_state+100+2*fold+arm",
        }
        base["base_estimator"]["role"] = "arm_specific_outcomes_and_final_effect"
        base["propensity_estimator"] = {
            "class": "LogisticRegression",
            "parameters": logistic,
            "prediction_clip": list(propensity_clip),
        }
        base["propensity_clip"] = list(propensity_clip)
    return base


def _hgb(seed: int, params=None) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        **dict(params or HIST_GRADIENT_BOOSTING_PARAMS), random_state=seed
    )


def _hgb_classifier(seed: int, params=None) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        **dict(params or HIST_GRADIENT_BOOSTING_PARAMS), random_state=seed
    )


def _probability_of_one(model, X: np.ndarray) -> np.ndarray:
    """Return P(Y=1|X), including estimators trained on a single class."""
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive):
        return np.asarray(model.predict_proba(X)[:, int(positive[0])], dtype=float)
    return np.full(len(X), 1.0 if len(classes) and classes[0] == 1 else 0.0)


def _propensity_model(seed: int, params=None) -> LogisticRegression:
    return LogisticRegression(
        **dict(params or PROPENSITY_LOGISTIC_PARAMS), random_state=seed
    )


def _validate_training_data(X, A, Y):
    x = np.asarray(X, dtype=float)
    a = np.asarray(A).reshape(-1)
    y = np.asarray(Y, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("X must be a non-empty two-dimensional feature matrix.")
    if not np.isfinite(x).all():
        raise ValueError("X must contain only finite values.")
    if len(a) != len(x) or len(y) != len(x):
        raise ValueError("X, A and Y must have aligned row counts.")
    if not np.isin(a, [0, 1]).all() or set(np.unique(a)) != {0, 1}:
        raise ValueError("A must contain both binary treatment arms 0 and 1.")
    if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Y must contain finite binary outcomes 0 and 1.")
    return x, a.astype(int), y


def _validate_prediction_data(X, n_features):
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or x.shape[1] != n_features or not np.isfinite(x).all():
        raise ValueError("Prediction X must be finite and match the fitted feature count.")
    return x


class MetaLearner:
    """S-, T-, X-, R- or DR-Learner using shared HistGradientBoosting bases."""

    def __init__(
        self, kind: str, random_state: int = 42, n_splits: int = DEFAULT_N_SPLITS,
        learner_params=None,
    ):
        if kind not in SUPPORTED_LEARNERS:
            raise ValueError(f"kind must be one of {SUPPORTED_LEARNERS}")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.kind = kind
        self.random_state = int(random_state)
        self.n_splits = int(n_splits)
        (
            self.hist_gradient_boosting_params_,
            self.propensity_logistic_params_,
            self.propensity_clip_,
        ) = _resolve_learner_params(learner_params)
        self.diagnostics_ = {}

    def _cross_fitted_nuisance(self, X, A, Y, *, include_marginal=False):
        counts = np.bincount(A, minlength=2)
        if counts.min() < self.n_splits:
            raise ValueError("Each treatment arm must have at least n_splits rows.")

        e_hat = np.zeros(len(Y), dtype=float)
        m_hat = np.zeros(len(Y), dtype=float) if include_marginal else None
        mu0_hat = np.zeros(len(Y), dtype=float) if not include_marginal else None
        mu1_hat = np.zeros(len(Y), dtype=float) if not include_marginal else None
        splitter = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )

        for fold, (fit_idx, hold_idx) in enumerate(splitter.split(X, A)):
            propensity = _propensity_model(self.random_state + fold, self.propensity_logistic_params_)
            propensity.fit(X[fit_idx], A[fit_idx])
            e_hat[hold_idx] = propensity.predict_proba(X[hold_idx])[:, 1]

            if include_marginal:
                outcome = _hgb(self.random_state + 100 + fold, self.hist_gradient_boosting_params_)
                outcome.fit(X[fit_idx], Y[fit_idx])
                m_hat[hold_idx] = outcome.predict(X[hold_idx])
            else:
                for arm, target in ((0, mu0_hat), (1, mu1_hat)):
                    arm_idx = fit_idx[A[fit_idx] == arm]
                    if len(arm_idx) < 10:
                        raise ValueError(f"Insufficient training rows in arm {arm}.")
                    outcome = _hgb(self.random_state + 100 + fold * 2 + arm, self.hist_gradient_boosting_params_)
                    outcome.fit(X[arm_idx], Y[arm_idx])
                    target[hold_idx] = outcome.predict(X[hold_idx])

        return e_hat, m_hat, mu0_hat, mu1_hat

    def fit(self, X, A, Y):
        x, a, y = _validate_training_data(X, A, Y)
        counts = np.bincount(a, minlength=2)
        if counts.min() < 10:
            raise ValueError("Each treatment arm must contain at least 10 rows.")
        self.n_features_in_ = x.shape[1]
        self.diagnostics_ = {"n_control": int(counts[0]), "n_treated": int(counts[1])}

        if self.kind == "s":
            self.model_ = _hgb_classifier(self.random_state, self.hist_gradient_boosting_params_)
            self.model_.fit(np.column_stack([x, a]), y)

        elif self.kind == "t":
            for arm in (0, 1):
                if set(np.unique(y[a == arm])) != {0.0, 1.0}:
                    raise ValueError(
                        "T-Learner requires both outcome classes in each treatment arm."
                    )
            self.mu0_ = _hgb_classifier(self.random_state, self.hist_gradient_boosting_params_)
            self.mu1_ = _hgb_classifier(self.random_state + 1, self.hist_gradient_boosting_params_)
            self.mu0_.fit(x[a == 0], y[a == 0])
            self.mu1_.fit(x[a == 1], y[a == 1])

        elif self.kind == "x":
            self.mu0_ = _hgb(self.random_state, self.hist_gradient_boosting_params_)
            self.mu1_ = _hgb(self.random_state + 1, self.hist_gradient_boosting_params_)
            self.mu0_.fit(x[a == 0], y[a == 0])
            self.mu1_.fit(x[a == 1], y[a == 1])

            # Impute treatment effects using the opposite arm's outcome model.
            d0 = self.mu1_.predict(x[a == 0]) - y[a == 0]
            d1 = y[a == 1] - self.mu0_.predict(x[a == 1])
            self.tau0_ = _hgb(self.random_state + 2, self.hist_gradient_boosting_params_)
            self.tau1_ = _hgb(self.random_state + 3, self.hist_gradient_boosting_params_)
            self.tau0_.fit(x[a == 0], d0)
            self.tau1_.fit(x[a == 1], d1)

            self.propensity_ = _propensity_model(self.random_state + 4, self.propensity_logistic_params_)
            self.propensity_.fit(x, a)
            raw_e = self.propensity_.predict_proba(x)[:, 1]
            self.diagnostics_.update({
                "propensity_min": float(raw_e.min()),
                "propensity_max": float(raw_e.max()),
            })

        elif self.kind == "r":
            raw_e, m_hat, _, _ = self._cross_fitted_nuisance(
                x, a, y, include_marginal=True
            )
            e_hat = np.clip(raw_e, *self.propensity_clip_)
            treatment_residual = a - e_hat
            outcome_residual = y - m_hat
            weights = treatment_residual ** 2
            pseudo_outcome = outcome_residual / treatment_residual
            if not np.isfinite(pseudo_outcome).all() or not np.isfinite(weights).all():
                raise ValueError("R-Learner generated non-finite residualized targets.")
            self.model_ = _hgb(self.random_state + 500, self.hist_gradient_boosting_params_)
            self.model_.fit(x, pseudo_outcome, sample_weight=weights)
            self.diagnostics_.update({
                "raw_propensity_min": float(raw_e.min()),
                "raw_propensity_max": float(raw_e.max()),
                "propensity_clipped_fraction": float(
                    ((raw_e < self.propensity_clip_[0]) | (raw_e > self.propensity_clip_[1])).mean()
                ),
                "r_loss_weight_sum": float(weights.sum()),
                "r_loss_effective_sample_size": float(
                    weights.sum() ** 2 / np.square(weights).sum()
                ),
            })

        elif self.kind == "dr":
            raw_e, _, mu0_hat, mu1_hat = self._cross_fitted_nuisance(
                x, a, y, include_marginal=False
            )
            e_hat = np.clip(raw_e, *self.propensity_clip_)
            pseudo_outcome = (
                mu1_hat - mu0_hat
                + a * (y - mu1_hat) / e_hat
                - (1 - a) * (y - mu0_hat) / (1 - e_hat)
            )
            if not np.isfinite(pseudo_outcome).all():
                raise ValueError("DR-Learner generated non-finite pseudo-outcomes.")
            self.model_ = _hgb(self.random_state + 500, self.hist_gradient_boosting_params_)
            self.model_.fit(x, pseudo_outcome)
            self.diagnostics_.update({
                "raw_propensity_min": float(raw_e.min()),
                "raw_propensity_max": float(raw_e.max()),
                "propensity_clipped_fraction": float(
                    ((raw_e < self.propensity_clip_[0]) | (raw_e > self.propensity_clip_[1])).mean()
                ),
                "dr_pseudo_outcome_std": float(pseudo_outcome.std()),
            })

        self.is_fitted_ = True
        return self

    def predict_outcome(self, X, treatment: int) -> np.ndarray:
        """Predict the bounded binary-outcome probability for S/T learners."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Call fit before predict_outcome.")
        if treatment not in (0, 1):
            raise ValueError("treatment must be 0 or 1")
        x = _validate_prediction_data(X, self.n_features_in_)
        if self.kind == "s":
            design = np.column_stack([x, np.full(len(x), int(treatment))])
            return _probability_of_one(self.model_, design)
        if self.kind == "t":
            model = self.mu1_ if treatment == 1 else self.mu0_
            return _probability_of_one(model, x)
        raise ValueError("predict_outcome is available only for S- and T-Learners.")

    def effect(self, X) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Call fit before effect.")
        x = _validate_prediction_data(X, self.n_features_in_)

        if self.kind in {"s", "t"}:
            treated = self.predict_outcome(x, 1)
            control = self.predict_outcome(x, 0)
            return np.asarray(treated - control, dtype=float)

        if self.kind == "x":
            e_hat = np.clip(
                self.propensity_.predict_proba(x)[:, 1], *self.propensity_clip_
            )
            tau0 = self.tau0_.predict(x)
            tau1 = self.tau1_.predict(x)
            return np.asarray(e_hat * tau0 + (1.0 - e_hat) * tau1, dtype=float)

        return np.asarray(self.model_.predict(x), dtype=float)

    def predict_effect(self, X) -> np.ndarray:
        """Alias for effect, for sklearn-like calling conventions."""
        return self.effect(X)
