"""Stage C v4 model helpers pinned for the Stage D policy evaluation.

Model specifications are copied without parameter changes from
MMIR-DS/ecomopti commit 4932d98c5e893278212055bcb767ad8bc4e893ad.
This file does not alter or rewrite the frozen Stage C v4 experiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

MODEL_KINDS = ("hgb_s", "interaction_logistic")
EXCLUDED_FEATURES = {
    "customerID", "E", "T", "Churn", "A", "Y",
    "true_propensity", "true_p0", "true_p1", "true_delta_p",
    "true_effect_y1_minus_y0", "synthetic_value_at_risk",
    "synthetic_treatment_cost", "true_incremental_net_value",
}


def fit_model(train: pd.DataFrame, features: list[str], seed: int, kind: str):
    x = train[features].to_numpy(dtype=float)
    a = train["A"].to_numpy(dtype=float)
    y = train["Y"].to_numpy(dtype=float)
    if kind == "hgb_s":
        model = HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=100,
            max_leaf_nodes=7,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        model.fit(np.column_stack([x, a]), y)
        return model
    if kind == "interaction_logistic":
        design = np.column_stack([x, a, x * a[:, None]])
        model = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
        model.fit(design, y.astype(int))
        return model
    raise ValueError("unknown model kind: " + str(kind))


def predict_potential(model, frame: pd.DataFrame, features: list[str], kind: str):
    x = frame[features].to_numpy(dtype=float)
    if kind == "hgb_s":
        mu1 = model.predict(np.column_stack([x, np.ones(len(x))]))
        mu0 = model.predict(np.column_stack([x, np.zeros(len(x))]))
    elif kind == "interaction_logistic":
        mu1 = model.predict_proba(np.column_stack([x, np.ones(len(x)), x]))[:, 1]
        mu0 = model.predict_proba(
            np.column_stack([x, np.zeros(len(x)), np.zeros_like(x)])
        )[:, 1]
    else:
        raise ValueError("unknown model kind: " + str(kind))
    return np.clip(np.asarray(mu0, dtype=float), 0.0, 1.0), np.clip(
        np.asarray(mu1, dtype=float), 0.0, 1.0
    )


def fit_control_risk_model(train: pd.DataFrame, features: list[str]):
    controls = train.loc[train["A"] == 0]
    if controls.empty or controls["Y"].nunique() != 2:
        raise ValueError("control training data must contain both outcome classes")
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit(controls[features].to_numpy(dtype=float), controls["Y"].to_numpy(dtype=int))
    return model


def dr_net_contributions(
    frame: pd.DataFrame,
    mu0: np.ndarray,
    mu1: np.ndarray,
    value_at_risk: np.ndarray,
    treatment_cost: float,
) -> np.ndarray:
    """AIPW influence contributions for incremental net benefit."""
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)
    e = frame["true_propensity"].to_numpy(dtype=float)
    if (e <= 0.0).any() or (e >= 1.0).any():
        raise ValueError("known assignment propensities must lie strictly inside (0, 1)")
    benefit_dr = (
        mu0 - mu1
        + (1.0 - a) / (1.0 - e) * (y - mu0)
        - a / e * (y - mu1)
    )
    return benefit_dr * value_at_risk - treatment_cost
