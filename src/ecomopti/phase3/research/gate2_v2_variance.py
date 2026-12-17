"""Gate 2 v2 development-only conditional residual variance candidates.

All nuisance and moment models are fitted on the outer training sample. Evaluation
outcomes are used only to form the final residualized variance estimate and bounds.
This module does not access simulator truth or reserved acceptance/locked mechanisms.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from .abstention_policy_v1 import (
    NUISANCE_HGB_PARAMS,
    NUISANCE_PROPENSITY_CLIP,
    _fit_policy_nuisance,
    select_policy_with_abstention,
    simultaneous_policy_value_bounds,
)


MOMENT_HGB_PARAMS = {
    **NUISANCE_HGB_PARAMS,
    "min_samples_leaf": 30,
}


def aipw_residual_component(y, treatment, propensity, mu0, mu1):
    """Return R_i only (exclude deterministic outcome-regression offset and cost)."""
    y = np.asarray(y, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    m0 = np.asarray(mu0, dtype=float).reshape(-1)
    m1 = np.asarray(mu1, dtype=float).reshape(-1)
    if not (y.shape == a.shape == e.shape == m0.shape == m1.shape):
        raise ValueError("residual inputs must have identical shapes")
    if y.size < 2 or not all(np.isfinite(v).all() for v in (y, a, e, m0, m1)):
        raise ValueError("residual inputs must be finite and contain at least two rows")
    if not np.isin(y, [0.0, 1.0]).all() or not np.isin(a, [0, 1]).all():
        raise ValueError("residual inputs require binary treatment and outcome")
    if ((e < 0.0) | (e > 1.0)).any():
        raise ValueError("propensities must lie in [0, 1]")
    lo, hi = NUISANCE_PROPENSITY_CLIP
    e = np.clip(e, lo, hi)
    return (1.0 - a) * (y - m0) / (1.0 - e) - a * (y - m1) / e


def fit_oof_residual_moment_models(
    X_train,
    treatment_train,
    outcome_train,
    *,
    randomized_rate: float | None,
    seed: int,
    n_splits: int = 5,
):
    """Fit train-only OOF residual mean and second-moment regressions.

    The OOF nuisance fits used to create training pseudo-outcomes differ from
    the full-training nuisance fit used for evaluation residuals. This finite-
    sample transport assumption is explicitly recorded in the returned metadata.
    """
    X = np.asarray(X_train, dtype=float)
    a = np.asarray(treatment_train, dtype=int).reshape(-1)
    y = np.asarray(outcome_train, dtype=int).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(a) or len(a) != len(y):
        raise ValueError("training features, treatment, and outcome must align")
    if X.shape[0] < max(100, n_splits * 20) or not np.isfinite(X).all():
        raise ValueError("insufficient or non-finite training data")
    if not np.isin(a, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("training treatment and outcome must be binary")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least two")

    oof_residual = np.empty(len(y), dtype=float)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    for fold, (fit_idx, hold_idx) in enumerate(splitter.split(X)):
        predict = _fit_policy_nuisance(
            X[fit_idx], a[fit_idx], y[fit_idx],
            randomized_rate=randomized_rate,
            seed=int((seed + 1009 * (fold + 1)) % (2**32 - 1)),
        )
        e, m0, m1 = predict(X[hold_idx])
        oof_residual[hold_idx] = aipw_residual_component(
            y[hold_idx], a[hold_idx], e, m0, m1
        )

    mean_model = HistGradientBoostingRegressor(
        **MOMENT_HGB_PARAMS, random_state=int((seed + 50001) % (2**32 - 1))
    )
    second_moment_model = HistGradientBoostingRegressor(
        **MOMENT_HGB_PARAMS, random_state=int((seed + 50002) % (2**32 - 1))
    )
    mean_model.fit(X, oof_residual)
    second_moment_model.fit(X, np.square(oof_residual))
    return {
        "mean_model": mean_model,
        "second_moment_model": second_moment_model,
        "training_oof_residual_mean": float(np.mean(oof_residual)),
        "training_oof_residual_second_moment": float(np.mean(np.square(oof_residual))),
        "training_rows": int(len(y)),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "training_pseudo_outcomes": "five-fold OOF nuisance residuals",
        "evaluation_nuisance_transport_assumption": (
            "The conditional residual moments learned from fold-specific OOF nuisance "
            "fits must transport to residuals formed with the full-training nuisance fit."
        ),
    }


def _student_t_bounds(scores_by_policy: Mapping[str, np.ndarray], se_by_policy: Mapping[str, float],
                      *, confidence_level: float) -> dict:
    base = simultaneous_policy_value_bounds(
        scores_by_policy, confidence_level=confidence_level
    )
    result = {}
    for name, row in base.items():
        se = float(se_by_policy[name])
        if not np.isfinite(se) or se < 0.0:
            raise ValueError("candidate standard errors must be finite and non-negative")
        result[name] = {
            **row,
            "standard_error": se,
            "simultaneous_lcb_per_eligible": (
                float(row["value_estimate_per_eligible"])
                - float(row["critical_value_bonferroni_one_sided"]) * se
            ),
        }
    return result


def _mammen_multipliers(rng: np.random.Generator, shape):
    root5 = np.sqrt(5.0)
    low = (1.0 - root5) / 2.0
    high = (1.0 + root5) / 2.0
    p_low = (root5 + 1.0) / (2.0 * root5)
    return np.where(rng.random(shape) < p_low, low, high)


def _wild_bootstrap_critical_values(
    residuals,
    weights_by_policy: Mapping[str, np.ndarray],
    *,
    n_bootstrap: int,
    seed: int,
    quantile: float = 0.99,
    batch_size: int = 256,
) -> dict:
    """Per-policy studentized wild-bootstrap upper quantiles; common row multipliers."""
    eps = np.asarray(residuals, dtype=float).reshape(-1)
    names = tuple(weights_by_policy)
    weights = {
        name: np.asarray(weights_by_policy[name], dtype=float).reshape(-1)
        for name in names
    }
    if not names or any(w.shape != eps.shape for w in weights.values()):
        raise ValueError("bootstrap weights must be non-empty and aligned with residuals")
    if not np.isfinite(eps).all() or any(not np.isfinite(w).all() for w in weights.values()):
        raise ValueError("bootstrap inputs must be finite")
    if any(((w < 0.0) | (w > 1.0)).any() for w in weights.values()):
        raise ValueError("policy weights must lie in [0, 1]")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 999:
        raise ValueError("n_bootstrap must be an integer of at least 999")

    active_names = [name for name in names if np.any(weights[name] > 0.0)]
    draws = {name: np.empty(n_bootstrap, dtype=float) for name in active_names}
    rng = np.random.default_rng(int(seed))
    n = len(eps)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        xi = _mammen_multipliers(rng, (stop - start, n))
        for name in active_names:
            w_eps = weights[name] * eps
            numerator = xi @ w_eps
            denominator = np.sqrt(np.square(xi * w_eps[None, :]).sum(axis=1))
            draws[name][start:stop] = np.divide(
                numerator, denominator,
                out=np.zeros_like(numerator), where=denominator > 0.0
            )
    return {
        name: float(np.quantile(values, quantile, method="higher"))
        for name, values in draws.items()
    } | {name: 0.0 for name in names if name not in active_names}


def evaluate_conditional_variance_candidates(
    *,
    y_eval,
    treatment_eval,
    propensity_eval,
    mu0_eval,
    mu1_eval,
    X_eval,
    scores_by_policy: Mapping[str, np.ndarray],
    weights_by_policy: Mapping[str, np.ndarray],
    moment_models: dict,
    treatment_value: float,
    confidence_level: float = 0.95,
    n_bootstrap: int = 9999,
    bootstrap_seed: int = 20261216,
    include_wild_bootstrap: bool = True,
) -> dict:
    """Compute Candidate A HC0, Candidate A wild bootstrap, and Candidate B bounds."""
    names = tuple(scores_by_policy)
    if not names or set(names) != set(weights_by_policy):
        raise ValueError("score and weight mappings must have identical non-empty keys")
    X = np.asarray(X_eval, dtype=float)
    r = aipw_residual_component(
        y_eval, treatment_eval, propensity_eval, mu0_eval, mu1_eval
    )
    if X.ndim != 2 or X.shape[0] != len(r) or not np.isfinite(X).all():
        raise ValueError("evaluation features must be finite and aligned")
    mean_model = moment_models["mean_model"]
    second_model = moment_models["second_moment_model"]
    mu_r = np.asarray(mean_model.predict(X), dtype=float).reshape(-1)
    m2_r = np.asarray(second_model.predict(X), dtype=float).reshape(-1)
    if not np.isfinite(mu_r).all() or not np.isfinite(m2_r).all():
        raise ValueError("predicted conditional moments must be finite")
    residualized = r - mu_r
    predicted_variance = np.maximum(m2_r - np.square(mu_r), 0.0)
    n = len(r)
    scale = float(treatment_value) ** 2 / (n ** 2)
    se_a = {}
    se_b = {}
    for name in names:
        w = np.asarray(weights_by_policy[name], dtype=float).reshape(-1)
        if w.shape != r.shape or not np.isfinite(w).all() or ((w < 0.0) | (w > 1.0)).any():
            raise ValueError("policy weights must be finite, aligned, and in [0,1]")
        se_a[name] = float(np.sqrt(scale * np.sum(np.square(w) * np.square(residualized))))
        se_b[name] = float(np.sqrt(scale * np.sum(np.square(w) * predicted_variance)))

    candidate_a = _student_t_bounds(
        scores_by_policy, se_a, confidence_level=confidence_level
    )
    candidate_b = _student_t_bounds(
        scores_by_policy, se_b, confidence_level=confidence_level
    )
    wild = None
    if include_wild_bootstrap:
        critical = _wild_bootstrap_critical_values(
            residualized, weights_by_policy, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        wild = {}
        for name in names:
            estimate = float(candidate_a[name]["value_estimate_per_eligible"])
            wild[name] = {
                **candidate_a[name],
                "critical_value_wild_studentized": float(critical[name]),
                "simultaneous_lcb_per_eligible": estimate - float(critical[name]) * se_a[name],
                "method": "mammen_studentized_wild_bootstrap_bonferroni",
            }
    return {
        "candidate_a_hc0": candidate_a,
        "candidate_a_wild_bootstrap": wild,
        "candidate_b_conditional_moments": candidate_b,
        "diagnostics": {
            "mean_residual": float(np.mean(r)),
            "mean_predicted_residual_mean": float(np.mean(mu_r)),
            "residualized_second_moment": float(np.mean(np.square(residualized))),
            "mean_predicted_conditional_variance": float(np.mean(predicted_variance)),
            "fraction_variance_truncated_at_zero": float(np.mean(m2_r - np.square(mu_r) < 0.0)),
            "training_oof_residual_mean": float(moment_models["training_oof_residual_mean"]),
            "training_oof_residual_second_moment": float(moment_models["training_oof_residual_second_moment"]),
            "evaluation_rows": int(n),
            "wild_bootstrap_executed": bool(include_wild_bootstrap),
            "wild_bootstrap_draws": int(n_bootstrap) if include_wild_bootstrap else 0,
            "wild_bootstrap_seed": int(bootstrap_seed) if include_wild_bootstrap else None,
            "wild_bootstrap_studentization": (
                "recomputed with each draw's multiplier-weighted residual squares"
                if include_wild_bootstrap else None
            ),
        },
        "selected_policy_by_candidate": {
            "candidate_a_hc0": select_policy_with_abstention(candidate_a),
            **(
                {"candidate_a_wild_bootstrap": select_policy_with_abstention(wild)}
                if wild is not None else {}
            ),
            "candidate_b_conditional_moments": select_policy_with_abstention(candidate_b),
        },
    }
