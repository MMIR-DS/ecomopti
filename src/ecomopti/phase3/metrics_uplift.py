"""CATE recovery and tie-aware policy evaluation using known potential-outcome risks."""
import numpy as np
from scipy.stats import spearmanr
from ecomopti.phase3.config import TARGET_FRACTION


def _fractional_policy_weights(scores, k, descending=False):
    """Return expected inclusion weights, sharing a cutoff tie uniformly."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Policy scores must be finite.")
    ordered = -scores if descending else scores
    cutoff = np.partition(ordered, k - 1)[k - 1]
    strictly_better = ordered < cutoff
    tied = ordered == cutoff
    remaining = k - int(strictly_better.sum())
    weights = strictly_better.astype(float)
    weights[tied] = remaining / int(tied.sum())
    return weights


def _value(p0, tau, weights):
    return float(np.mean(p0 + weights * tau))


def evaluate_cate_and_policy(tau_hat, p0, p1, target_fraction=TARGET_FRACTION,
                             random_repeats=200, random_state=42):
    tau_hat, p0, p1 = [np.asarray(x, dtype=float).reshape(-1) for x in (tau_hat, p0, p1)]
    if len(tau_hat) == 0 or not (len(tau_hat) == len(p0) == len(p1)):
        raise ValueError("Prediction and potential-risk arrays must be non-empty and aligned.")
    if not (np.isfinite(tau_hat).all() and np.isfinite(p0).all() and np.isfinite(p1).all()):
        raise ValueError("Evaluation arrays must be finite.")
    if ((p0 < 0) | (p0 > 1) | (p1 < 0) | (p1 > 1)).any():
        raise ValueError("Potential outcome risks must be probabilities.")
    if not 0 < target_fraction <= 1 or random_repeats < 1:
        raise ValueError("Invalid policy fraction or random repetition count.")
    tau = p1 - p0
    n, k = len(tau), max(1, int(np.ceil(len(tau) * target_fraction)))
    model_w = _fractional_policy_weights(tau_hat, k)
    oracle_w = _fractional_policy_weights(tau, k)
    risk_w = _fractional_policy_weights(p0, k, descending=True)
    rng = np.random.default_rng(random_state)
    random_values = []
    for _ in range(random_repeats):
        selected = np.zeros(n, dtype=float)
        selected[rng.choice(n, k, replace=False)] = 1.0
        random_values.append(_value(p0, tau, selected))
    rho = spearmanr(tau_hat, tau)[0]
    if not np.isfinite(rho):
        rho = 0.0
    model_value, oracle_value = _value(p0, tau, model_w), _value(p0, tau, oracle_w)
    risk_value = _value(p0, tau, risk_w)
    residual = tau_hat - tau
    order = np.argsort(tau_hat, kind="mergesort")
    bins = np.array_split(order, min(10, n))
    calibration = [{"n": int(len(ix)), "mean_predicted_tau": float(tau_hat[ix].mean()),
                    "mean_true_tau": float(tau[ix].mean())} for ix in bins if len(ix)]
    random_values = np.asarray(random_values)
    return {
        "cate_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "pehe": float(np.sqrt(np.mean(residual ** 2))),
        "cate_rank_spearman": float(rho),
        "true_cate_mean": float(tau.mean()),
        "true_cate_std": float(tau.std()),
        "true_cate_min": float(tau.min()),
        "true_cate_max": float(tau.max()),
        "predicted_cate_mean": float(tau_hat.mean()),
        "predicted_cate_std": float(tau_hat.std()),
        "pehe_normalized_by_true_std": float(np.sqrt(np.mean(residual ** 2)) / (tau.std() + 1e-12)),
        "policy_fraction": float(k / n),
        "policy_tie_method": "fractional inclusion shared uniformly at cutoff",
        "model_expected_churn_rate": model_value,
        "no_treatment_expected_churn_rate": float(p0.mean()),
        "oracle_expected_churn_rate": oracle_value,
        "risk_only_expected_churn_rate": risk_value,
        "random_expected_churn_rate_mean": float(random_values.mean()),
        "random_expected_churn_rate_std": float(random_values.std(ddof=1)) if random_repeats > 1 else 0.0,
        "policy_regret_vs_oracle": float(max(0.0, model_value - oracle_value)),
        "risk_only_policy_regret_vs_oracle": float(max(0.0, risk_value - oracle_value)),
        "model_policy_regret_vs_risk_only": float(model_value - risk_value),
        "model_churn_reduction_vs_no_treatment": float(p0.mean() - model_value),
        "oracle_churn_reduction_vs_no_treatment": float(p0.mean() - oracle_value),
        "calibration_bins": calibration,
    }
