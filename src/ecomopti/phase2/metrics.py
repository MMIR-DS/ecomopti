"""Censoring-aware survival metrics and transparent bootstrap diagnostics."""

import logging

import numpy as np
from lifelines.utils import concordance_index
from sksurv.metrics import brier_score, cumulative_dynamic_auc
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv

from .feature_contract import survival_feature_frame

logger = logging.getLogger(__name__)


def _survival_arrays(frame):
    required = {"E", "T"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Survival data missing columns: {sorted(missing)}")
    if frame["E"].isna().any() or not frame["E"].isin([0, 1]).all():
        raise ValueError("Event indicator E must contain only non-null 0/1 values.")
    if frame["T"].isna().any() or not np.isfinite(frame["T"]).all():
        raise ValueError("Follow-up time T must be finite and non-null.")
    if (frame["T"] < 0).any():
        raise ValueError("Follow-up times T must be non-negative.")
    return Surv.from_dataframe(event="E", time="T", data=frame)


def censoring_support_limit(train_df):
    """Latest training time with positive estimated censoring survival G(t)."""
    estimator = CensoringDistributionEstimator().fit(_survival_arrays(train_df))
    times = np.asarray(estimator.unique_time_, dtype=float)
    probabilities = np.asarray(estimator.prob_, dtype=float)
    positive = times[probabilities > 0]
    if not len(positive):
        raise ValueError("Training censoring distribution has no positive support.")
    return float(positive[-1])


def truncate_test_to_censoring_support(train_df, test_df):
    """Administratively censor test rows beyond the positive training G(t) support."""
    limit = censoring_support_limit(train_df)
    truncated = test_df.copy()
    beyond = truncated["T"].to_numpy(dtype=float) > limit
    if beyond.any():
        truncated.loc[beyond, "T"] = limit
        truncated.loc[beyond, "E"] = 0
    return truncated, limit


def validate_evaluation_horizon(train_df, test_df, horizon):
    """Reject horizons outside overlapping follow-up and positive IPCW support."""
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Evaluation horizon must be a positive finite number.")
    truncated_test, censor_limit = truncate_test_to_censoring_support(train_df, test_df)
    lower_support = max(
        float(train_df["T"].min()), float(truncated_test["T"].min())
    )
    upper_support = min(
        float(train_df["T"].max()), float(truncated_test["T"].max()), censor_limit
    )
    if horizon <= lower_support or horizon >= upper_support:
        raise ValueError(
            f"Horizon {horizon} is outside overlapping positive censoring support "
            f"({lower_support}, {upper_support})."
        )
    return float(horizon)


def supported_auc_horizons(train_df, test_df, candidates=(6, 12, 18)):
    """Return common, supported AUC horizons in months for model comparisons."""
    supported = []
    for candidate in candidates:
        try:
            supported.append(
                validate_evaluation_horizon(train_df, test_df, float(candidate))
            )
        except ValueError:
            continue
    if not supported:
        raise ValueError("No common supported horizons available for cumulative/dynamic AUC.")
    return supported


def compute_brier_at_horizon(train_df, test_df, survival_probabilities, horizon):
    """Compute IPCW Brier score using training-derived censoring distribution."""
    horizon = validate_evaluation_horizon(train_df, test_df, horizon)
    y_train = _survival_arrays(train_df)
    truncated_test, _ = truncate_test_to_censoring_support(train_df, test_df)
    y_test = _survival_arrays(truncated_test)
    estimates = np.asarray(survival_probabilities, dtype=float).reshape(-1, 1)
    if len(estimates) != len(test_df):
        raise ValueError("Survival predictions are not aligned with test rows.")
    if not np.isfinite(estimates).all() or ((estimates < 0) | (estimates > 1)).any():
        raise ValueError("Survival predictions must be finite probabilities in [0, 1].")
    _, scores = brier_score(y_train, y_test, estimates, np.asarray([horizon]))
    score = float(scores[0])
    if not np.isfinite(score):
        raise ValueError("IPCW Brier score is not finite.")
    return score


def compute_dynamic_auc(train_df, test_df, risk_scores, horizons):
    """Compute cumulative/dynamic AUC with IPCW and training-supported follow-up."""
    horizons = np.asarray(horizons, dtype=float)
    if horizons.ndim != 1 or not len(horizons) or not np.isfinite(horizons).all():
        raise ValueError("At least one finite evaluation horizon is required.")
    for horizon in horizons:
        validate_evaluation_horizon(train_df, test_df, float(horizon))
    y_train = _survival_arrays(train_df)
    truncated_test, _ = truncate_test_to_censoring_support(train_df, test_df)
    y_test = _survival_arrays(truncated_test)
    risk = np.asarray(risk_scores, dtype=float).reshape(-1)
    if len(risk) != len(test_df) or not np.isfinite(risk).all():
        raise ValueError("Risk scores must be finite and aligned with test rows.")
    aucs, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk, horizons)
    if not np.isfinite(aucs).all() or not np.isfinite(mean_auc):
        raise ValueError("Cumulative/dynamic AUC returned non-finite values.")
    return np.asarray(aucs, dtype=float), float(mean_auc)


def bootstrap_c_index(
    model,
    df,
    n_bootstrap=200,
    random_state=42,
    feature_names=None,
    min_success_fraction=0.8,
):
    """Bootstrap C-index and report failures; reject fragile intervals."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one.")
    if not 0 < min_success_fraction <= 1:
        raise ValueError("min_success_fraction must be in (0, 1].")
    rng = np.random.default_rng(random_state)
    n = len(df)
    if n < 2:
        raise ValueError("At least two rows are required for bootstrap evaluation.")
    c_indices = []
    failures = []
    for iteration in range(n_bootstrap):
        sample = df.iloc[rng.choice(n, size=n, replace=True)].reset_index(drop=True)
        try:
            X = survival_feature_frame(sample, feature_names)
            if hasattr(model, "predict_partial_hazard"):
                prediction = np.asarray(model.predict_partial_hazard(X)).reshape(-1)
                predicted_order = -prediction
            else:
                prediction = np.asarray(model.predict(X)).reshape(-1)
                predicted_order = prediction
            if len(prediction) != len(sample) or not np.isfinite(prediction).all():
                raise ValueError("Bootstrap predictions are invalid or misaligned.")
            value = concordance_index(sample["T"], predicted_order, sample["E"])
            if not np.isfinite(value):
                raise ValueError("Bootstrap C-index is not finite.")
            c_indices.append(float(value))
        except Exception as exc:
            failures.append({"iteration": iteration, "error": type(exc).__name__})
    successful = len(c_indices)
    diagnostics = {
        "attempted": int(n_bootstrap),
        "successful": successful,
        "failed": len(failures),
        "success_fraction": successful / n_bootstrap,
        "failure_types": {
            name: sum(item["error"] == name for item in failures)
            for name in sorted({item["error"] for item in failures})
        },
    }
    if diagnostics["success_fraction"] < min_success_fraction:
        raise RuntimeError(
            "Bootstrap C-index rejected: "
            f"{successful}/{n_bootstrap} successful replicates; "
            f"minimum required fraction is {min_success_fraction:.1%}. "
            f"Failure types: {diagnostics['failure_types']}"
        )
    values = np.asarray(c_indices, dtype=float)
    mean = float(values.mean())
    lower, upper = np.percentile(values, [2.5, 97.5])
    logger.info("Bootstrap diagnostics: %s", diagnostics)
    return mean, (float(lower), float(upper)), diagnostics
