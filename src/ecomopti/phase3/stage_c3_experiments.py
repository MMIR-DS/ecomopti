"""Stage C3 controlled DGP ablations and estimator diagnostics.

All experiments use fixed Phase 1 covariate splits, paired assignment/outcome
randomness across DGP variants, validation-only capacity selection, and a locked
test evaluation. Results are synthetic and are not evidence of campaign impact.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from ecomopti.phase3.config import META_COLUMNS, ROOT
from ecomopti.phase3.generate_semi_synthetic import build_dgp_components, generate_split


SEEDS = tuple(range(2000, 2010))
EFFECT_STRENGTHS = (0.0, 0.5, 1.0, 1.5)
RISK_RESPONSE_CORRELATIONS = (-0.5, 0.0, 0.5)
CAPACITIES = (7, 15, 31)
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
BOOTSTRAP_REPLICATES = 500
BASE_PARAMS = {
    "max_iter": 100,
    "learning_rate": 0.06,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 25,
    "l2_regularization": 1.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = float(values.std())
    if sd < 1e-12:
        return np.zeros_like(values)
    return (values - values.mean()) / sd


def rescale_relative_effect(relative_effect: np.ndarray, multiplier: float) -> np.ndarray:
    """Vary heterogeneity while preserving the mean relative effect."""
    relative_effect = np.asarray(relative_effect, dtype=float)
    if not np.isfinite(relative_effect).all() or multiplier < 0:
        raise ValueError("Relative effects must be finite and multiplier non-negative.")
    centered = relative_effect - relative_effect.mean()
    return np.clip(relative_effect.mean() + multiplier * centered, 0.0, 0.80)


def set_risk_response_rank_correlation(
    p0: np.ndarray, relative_effect: np.ndarray, target_rho: float
) -> tuple[np.ndarray, float]:
    """Reorder the observed effect distribution to vary its rank association with risk.

    Marginal effect values are preserved exactly. A rank-residual construction
    makes the target association approximate; the achieved Spearman rho is
    always measured and reported rather than assumed.
    """
    p0 = np.asarray(p0, dtype=float)
    relative_effect = np.asarray(relative_effect, dtype=float)
    if len(p0) != len(relative_effect) or len(p0) < 3:
        raise ValueError("Risk and response arrays must be aligned and contain >=3 rows.")
    if not -0.9 <= target_rho <= 0.9:
        raise ValueError("target_rho must be between -0.9 and 0.9.")
    risk_rank = rankdata(p0, method="average")
    response_rank = rankdata(relative_effect, method="average")
    rz, tz = _zscore(risk_rank), _zscore(response_rank)
    slope = float(np.dot(rz, tz) / max(np.dot(rz, rz), 1e-12))
    residual = tz - slope * rz
    residual = _zscore(residual)
    mixed = target_rho * rz + np.sqrt(1.0 - target_rho ** 2) * residual
    order = np.argsort(mixed, kind="mergesort")
    result = np.empty_like(relative_effect)
    result[order] = np.sort(relative_effect, kind="mergesort")
    achieved = float(spearmanr(p0, result).statistic)
    if not np.isfinite(achieved):
        achieved = 0.0
    return result, achieved


def _fractional_weights(scores: np.ndarray, k: int, descending: bool = False) -> np.ndarray:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not np.isfinite(scores).all() or not 1 <= k <= len(scores):
        raise ValueError("Scores must be finite and k must be within the population.")
    ordered = -scores if descending else scores
    cutoff = np.partition(ordered, k - 1)[k - 1]
    better = ordered < cutoff
    tied = ordered == cutoff
    remaining = k - int(better.sum())
    weights = better.astype(float)
    weights[tied] = remaining / int(tied.sum())
    return weights


def evaluate_policy_budgets(
    prediction: np.ndarray, p0: np.ndarray, p1: np.ndarray,
    budgets: tuple[float, ...] = BUDGETS,
) -> list[dict]:
    """Evaluate churn-CATE, risk-only, random and oracle policies at fixed budgets."""
    prediction, p0, p1 = [np.asarray(v, dtype=float).reshape(-1) for v in (prediction, p0, p1)]
    if len(prediction) == 0 or not (len(prediction) == len(p0) == len(p1)):
        raise ValueError("Prediction and potential-risk arrays must be non-empty and aligned.")
    if not all(np.isfinite(v).all() for v in (prediction, p0, p1)):
        raise ValueError("Policy inputs must be finite.")
    if ((p0 < 0) | (p0 > 1) | (p1 < 0) | (p1 > 1)).any():
        raise ValueError("Potential churn risks must be probabilities.")
    tau = p1 - p0
    rows = []
    for budget in budgets:
        if not 0 < budget <= 1:
            raise ValueError("Every budget must be in (0, 1].")
        k = max(1, int(np.ceil(len(p0) * budget)))
        fraction = k / len(p0)
        model_w = _fractional_weights(prediction, k, descending=False)
        risk_w = _fractional_weights(p0, k, descending=True)
        oracle_w = _fractional_weights(tau, k, descending=False)
        value = lambda w: float(np.mean(p0 + w * tau))
        model_value, risk_value, oracle_value = value(model_w), value(risk_w), value(oracle_w)
        random_value = float(np.mean(p0) + fraction * np.mean(tau))
        rho = float(spearmanr(prediction, tau).statistic)
        rows.append({
            "budget_requested": float(budget),
            "budget_realized": float(fraction),
            "n_targeted_equivalent": int(k),
            "model_expected_churn": model_value,
            "risk_only_expected_churn": risk_value,
            "random_expected_churn": random_value,
            "oracle_expected_churn": oracle_value,
            "model_minus_risk": model_value - risk_value,
            "model_minus_random": model_value - random_value,
            "regret_vs_oracle": model_value - oracle_value,
            "cate_rank_spearman": 0.0 if not np.isfinite(rho) else rho,
            "pehe": float(np.sqrt(np.mean((prediction - tau) ** 2))),
        })
    return rows


def _make_variant(
    base: pd.DataFrame, p0: np.ndarray, relative_effect: np.ndarray,
    assignment_uniform: np.ndarray, outcome_uniform: np.ndarray,
) -> pd.DataFrame:
    """Apply a potential-risk variant with common random numbers."""
    p0 = np.asarray(p0, dtype=float)
    relative_effect = np.asarray(relative_effect, dtype=float)
    p1 = p0 * (1.0 - relative_effect)
    if ((p0 < 0) | (p0 > 1) | (p1 < 0) | (p1 > 1)).any():
        raise ValueError("Generated potential churn risks must lie in [0, 1].")
    frame = base.copy()
    a = (assignment_uniform < base["true_propensity"].to_numpy(float)).astype(int)
    observed_risk = np.where(a == 1, p1, p0)
    frame["A"] = a
    frame["Y"] = (outcome_uniform < observed_risk).astype(int)
    frame["p0_churn"] = p0
    frame["p1_churn"] = p1
    frame["tau_cate_churn"] = p1 - p0
    frame["absolute_churn_reduction"] = p0 - p1
    return frame


def _features(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    x = frame.loc[:, feature_names].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Model feature matrix contains non-finite values.")
    return x


def _fit_s_learner(train: pd.DataFrame, feature_names: list[str], seed: int,
                   max_leaf_nodes: int = 15) -> HistGradientBoostingRegressor:
    x = _features(train, feature_names)
    a = train["A"].to_numpy(dtype=float)
    y = train["Y"].to_numpy(dtype=float)
    params = dict(BASE_PARAMS, max_leaf_nodes=int(max_leaf_nodes), random_state=int(seed))
    model = HistGradientBoostingRegressor(**params)
    model.fit(np.column_stack([x, a]), y)
    return model


def _predict_s_learner(model, frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    x = _features(frame, feature_names)
    treated = model.predict(np.column_stack([x, np.ones(len(x))]))
    control = model.predict(np.column_stack([x, np.zeros(len(x))]))
    return treated - control


def diagnose_dr_nuisance(
    train: pd.DataFrame, feature_names: list[str], seed: int, n_splits: int = 5,
) -> tuple[np.ndarray, dict]:
    """Cross-fit DR nuisance functions and retain residual/weight diagnostics."""
    x = _features(train, feature_names)
    a = train["A"].to_numpy(dtype=int)
    y = train["Y"].to_numpy(dtype=float)
    true_e = train["true_propensity"].to_numpy(dtype=float)
    true_p0 = train["p0_churn"].to_numpy(dtype=float)
    true_p1 = train["p1_churn"].to_numpy(dtype=float)
    if set(np.unique(a)) != {0, 1}:
        raise ValueError("Both treatment arms are required for DR diagnostics.")
    mu0, mu1, ehat = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    fold_rows = []
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (fit_idx, hold_idx) in enumerate(splitter.split(x)):
        propensity = LogisticRegression(max_iter=3000, random_state=seed + fold)
        propensity.fit(x[fit_idx], a[fit_idx])
        ehat[hold_idx] = propensity.predict_proba(x[hold_idx])[:, 1]
        for arm, target in ((0, mu0), (1, mu1)):
            arm_idx = fit_idx[a[fit_idx] == arm]
            if len(arm_idx) < 10:
                raise ValueError("Insufficient rows in DR nuisance treatment arm.")
            outcome = HistGradientBoostingRegressor(
                **dict(BASE_PARAMS, random_state=seed + fold + arm)
            )
            outcome.fit(x[arm_idx], y[arm_idx])
            target[hold_idx] = outcome.predict(x[hold_idx])
        fold_rows.append({
            "fold": int(fold),
            "n_holdout": int(len(hold_idx)),
            "propensity_brier": float(np.mean((ehat[hold_idx] - true_e[hold_idx]) ** 2)),
            "mu0_rmse_vs_known_p0": float(np.sqrt(np.mean((mu0[hold_idx] - true_p0[hold_idx]) ** 2))),
            "mu1_rmse_vs_known_p1": float(np.sqrt(np.mean((mu1[hold_idx] - true_p1[hold_idx]) ** 2))),
        })
    e_clipped = np.clip(ehat, 0.05, 0.95)
    residual_treated = a * (y - mu1) / e_clipped
    residual_control = -(1 - a) * (y - mu0) / (1 - e_clipped)
    pseudo = mu1 - mu0 + residual_treated + residual_control
    if not np.isfinite(pseudo).all():
        raise ValueError("DR pseudo-outcome contains non-finite values.")
    inverse_weights = np.where(a == 1, 1.0 / e_clipped, 1.0 / (1.0 - e_clipped))
    quantiles = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    q = lambda values: {str(v): float(np.quantile(values, v)) for v in quantiles}
    propensity_by_arm = {}
    weights_by_arm = {}
    for arm in (0, 1):
        arm_mask = a == arm
        arm_e = ehat[arm_mask]
        arm_w = inverse_weights[arm_mask]
        propensity_by_arm[str(arm)] = {
            "n": int(arm_mask.sum()),
            "min": float(arm_e.min()), "max": float(arm_e.max()),
            "quantiles": q(arm_e),
        }
        weights_by_arm[str(arm)] = {
            "n": int(arm_mask.sum()),
            "max": float(arm_w.max()), "quantiles": q(arm_w),
        }
    diagnostics = {
        "n": int(len(y)),
        "raw_estimated_propensity": {
            "min": float(ehat.min()), "max": float(ehat.max()),
            "quantiles": q(ehat),
            "pct_below_05": float(np.mean(ehat < .05) * 100),
            "pct_above_95": float(np.mean(ehat > .95) * 100),
            "brier_vs_true_propensity": float(np.mean((ehat - true_e) ** 2)),
            "by_treatment_arm": propensity_by_arm,
            "true_propensity_quantiles": q(true_e),
        },
        "clipped_estimated_propensity": {
            "min": float(e_clipped.min()), "max": float(e_clipped.max()),
            "truncated_fraction": float(np.mean(ehat != e_clipped)),
        },
        "inverse_probability_weights": {
            "max": float(inverse_weights.max()), "quantiles": q(inverse_weights),
            "by_treatment_arm": weights_by_arm,
        },
        "treated_residual_correction": {
            "mean": float(residual_treated.mean()), "std": float(residual_treated.std()),
            "quantiles": q(residual_treated),
        },
        "control_residual_correction": {
            "mean": float(residual_control.mean()), "std": float(residual_control.std()),
            "quantiles": q(residual_control),
        },
        "dr_pseudo_outcome": {
            "mean": float(pseudo.mean()), "std": float(pseudo.std()),
            "variance": float(pseudo.var()), "quantiles": q(pseudo),
            "finite": bool(np.isfinite(pseudo).all()),
        },
        "fold_diagnostics": fold_rows,
        "interpretation": (
            "Diagnostics describe this synthetic training sample and nuisance fit; "
            "they do not establish double-robust consistency or identify one causal failure mechanism."
        ),
    }
    return pseudo, diagnostics


def _bootstrap_policy_difference(
    prediction: np.ndarray, p0: np.ndarray, p1: np.ndarray, seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    values = []
    n = len(p0)
    for _ in range(BOOTSTRAP_REPLICATES):
        idx = rng.integers(0, n, size=n)
        k = max(1, int(np.ceil(n * 0.20)))
        tau = p1[idx] - p0[idx]
        model_w = _fractional_weights(prediction[idx], k)
        risk_w = _fractional_weights(p0[idx], k, descending=True)
        model_value = float(np.mean(p0[idx] + model_w * tau))
        risk_value = float(np.mean(p0[idx] + risk_w * tau))
        values.append(model_value - risk_value)
    arr = np.asarray(values, dtype=float)
    return {
        "replicates": int(BOOTSTRAP_REPLICATES),
        "estimand": "customer bootstrap of test-set 20% policy-value difference; fixed fitted model",
        "mean": float(arr.mean()),
        "percentile_ci95": [float(np.quantile(arr, .025)), float(np.quantile(arr, .975))],
        "fraction_below_zero": float(np.mean(arr < 0)),
    }


def _summary(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    output = {}
    for col in frame.select_dtypes(include=[np.number]).columns:
        values = frame[col].to_numpy(dtype=float)
        mean = float(values.mean())
        sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        half = 1.96 * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0
        output[col] = {
            "mean": mean, "sd": sd,
            "ci95_normal_approx_over_randomization_seeds": [float(mean - half), float(mean + half)],
            "n_seeds": int(len(values)),
        }
    return output


def main() -> None:
    split_frames = {
        split: pd.read_csv(ROOT / "data" / "splits" / (split + ".csv"))
        for split in ("train", "val", "test")
    }
    raw_path = ROOT / "data" / "raw" / "telco.csv"
    if not raw_path.exists():
        raise FileNotFoundError("Stage C3 requires the Phase 1 source data.")
    feature_names = None
    result_rows: list[dict] = []
    dr_diagnostics = []
    bootstrap_result = None
    capacity_validation: dict[int, list[float]] = {capacity: [] for capacity in CAPACITIES}
    selected_capacity = None

    for seed in SEEDS:
        base_frames = {}
        uniforms = {}
        for split_index, split in enumerate(("train", "val", "test")):
            split_seed = seed + split_index * 10000
            base = generate_split(split_frames[split], split, split_seed)
            dgp = build_dgp_components(split_frames[split], response_scenario="beneficial")
            base_frames[split] = base
            rng = np.random.default_rng(seed * 100003 + split_index * 7919)
            uniforms[split] = (rng.random(len(base)), rng.random(len(base)))
        if feature_names is None:
            feature_names = [c for c in base_frames["train"].columns if c not in META_COLUMNS]
        elif feature_names != [c for c in base_frames["train"].columns if c not in META_COLUMNS]:
            raise ValueError("Feature schema/order changed across seeds.")

        # DR diagnostics are collected on the primary DGP, independently of
        # the S-Learner ablation comparisons.
        primary_train = base_frames["train"]
        _, dr_diag = diagnose_dr_nuisance(primary_train, feature_names, seed + 40000)
        dr_diag["seed"] = int(seed)
        dr_diagnostics.append(dr_diag)

        # 1) Effect heterogeneity strength sweep.
        for multiplier in EFFECT_STRENGTHS:
            frames = {}
            for split in ("train", "val", "test"):
                base = base_frames[split]
                p0 = base["p0_churn"].to_numpy(float)
                relative = (p0 - base["p1_churn"].to_numpy(float)) / p0
                varied = rescale_relative_effect(relative, multiplier)
                frames[split] = _make_variant(base, p0, varied, *uniforms[split])
            model = _fit_s_learner(frames["train"], feature_names, seed + 10, 15)
            for split in ("val", "test"):
                pred = _predict_s_learner(model, frames[split], feature_names)
                policy_rows = evaluate_policy_budgets(
                    pred, frames[split]["p0_churn"], frames[split]["p1_churn"]
                )
                for policy in policy_rows:
                    result_rows.append({
                        "experiment": "effect_strength",
                        "setting": str(multiplier),
                        "seed": int(seed), "split": split, "model": "s_learner_leaf15",
                        **policy,
                    })

        # 2) Risk/response rank-association sweep; marginal response is preserved.
        for target_rho in RISK_RESPONSE_CORRELATIONS:
            frames = {}
            achieved = {}
            for split in ("train", "val", "test"):
                base = base_frames[split]
                p0 = base["p0_churn"].to_numpy(float)
                relative = (p0 - base["p1_churn"].to_numpy(float)) / p0
                varied, rho = set_risk_response_rank_correlation(p0, relative, target_rho)
                achieved[split] = rho
                frames[split] = _make_variant(base, p0, varied, *uniforms[split])
            model = _fit_s_learner(frames["train"], feature_names, seed + 20, 15)
            for split in ("val", "test"):
                pred = _predict_s_learner(model, frames[split], feature_names)
                policy_rows = evaluate_policy_budgets(
                    pred, frames[split]["p0_churn"], frames[split]["p1_churn"]
                )
                for policy in policy_rows:
                    result_rows.append({
                        "experiment": "risk_response_correlation",
                        "setting": str(target_rho),
                        "achieved_spearman_risk_response": achieved[split],
                        "seed": int(seed), "split": split, "model": "s_learner_leaf15",
                        **policy,
                    })

        # 3) Predeclared capacity comparison on the primary DGP.
        for capacity in CAPACITIES:
            model = _fit_s_learner(primary_train, feature_names, seed + 30, capacity)
            val_pred = _predict_s_learner(model, base_frames["val"], feature_names)
            val_20 = evaluate_policy_budgets(
                val_pred, base_frames["val"]["p0_churn"], base_frames["val"]["p1_churn"],
                budgets=(0.20,),
            )[0]
            capacity_validation[capacity].append(val_20["model_minus_risk"])
            result_rows.append({
                "experiment": "capacity_validation_only",
                "setting": str(capacity), "seed": int(seed), "split": "val",
                "model": "s_learner",
                **val_20,
            })

    # Select capacity using validation results only; then refit and evaluate
    # exactly that capacity on the locked test split.
    mean_validation_delta = {
        str(cap): float(np.mean(values)) for cap, values in capacity_validation.items()
    }
    selected_capacity = min(CAPACITIES, key=lambda cap: mean_validation_delta[cap])
    for seed in SEEDS:
        train = generate_split(split_frames["train"], "train", seed)
        val = generate_split(split_frames["val"], "val", seed + 10000)
        test = generate_split(split_frames["test"], "test", seed + 20000)
        model = _fit_s_learner(train, feature_names, seed + 30, selected_capacity)
        pred = _predict_s_learner(model, test, feature_names)
        policies = evaluate_policy_budgets(
            pred, test["p0_churn"], test["p1_churn"], budgets=(0.20,)
        )[0]
        result_rows.append({
            "experiment": "selected_capacity_locked_test",
            "setting": str(selected_capacity), "seed": int(seed), "split": "test",
            "model": "s_learner",
            **policies,
        })
        if seed == SEEDS[0]:
            bootstrap_result = _bootstrap_policy_difference(
                pred, test["p0_churn"].to_numpy(float),
                test["p1_churn"].to_numpy(float), seed + 90000,
            )

    results = pd.DataFrame(result_rows)
    output_dir = ROOT / "artifacts" / "phase3" / "stage_c3"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "ablation_results.csv", index=False)

    summary = {}
    for (experiment, setting, split), group in results.groupby(["experiment", "setting", "split"]):
        numeric = group.select_dtypes(include=[np.number]).drop(
            columns=["seed"], errors="ignore"
        ).to_dict("records")
        summary[f"{experiment}|{setting}|{split}"] = _summary(numeric)

    report = {
        "stage": "C3",
        "purpose": "Controlled synthetic DGP ablations and DR nuisance diagnostics",
        "scientific_status": "exploratory; does not change Stage C2 NO-GO",
        "source_data_sha256": sha256_file(raw_path),
        "git_sha": os.environ.get("GITHUB_SHA"),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "design": {
            "seeds": list(SEEDS),
            "fixed_phase1_covariate_splits": True,
            "common_random_numbers_for_treatment_and_outcomes": True,
            "effect_strength_multipliers": list(EFFECT_STRENGTHS),
            "target_risk_response_spearman": list(RISK_RESPONSE_CORRELATIONS),
            "capacity_leaf_nodes": list(CAPACITIES),
            "capacity_selection": "minimum mean validation model-minus-risk-only expected churn at 20%; test remains locked",
            "targeting_budgets": list(BUDGETS),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_scope": "test-customer resampling conditional on fitted model and fixed DGP",
            "model_parameters": BASE_PARAMS,
        },
        "selected_capacity_from_validation_only": int(selected_capacity),
        "capacity_validation_mean_policy_delta": mean_validation_delta,
        "dr_nuisance_diagnostics_by_seed": dr_diagnostics,
        "locked_test_customer_bootstrap": bootstrap_result,
        "summary_by_experiment_setting_split": summary,
        "acceptance_guardrail": {
            "primary_20_percent_policy_superiority_criterion_unchanged": True,
            "no_automatic_go_promotion": True,
            "phase4_remains_blocked_until_separate_gate_review": True,
        },
        "limitations": [
            "The covariate rows are fixed across randomization seeds; seed intervals are conditional on this sample.",
            "Customer bootstrap adds finite-sample test-population uncertainty but not new-source-population or DGP uncertainty.",
            "Rank-correlation ablation preserves the marginal response-effect distribution but changes its feature assignment.",
            "The DR pseudo-outcome diagnostics are descriptive and do not establish the asymptotic conditions for double robustness.",
            "All outcomes and policy values are synthetic expected churn probabilities, not revenue, CLV, margin, ROI, or observed campaign effects.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "environment.txt").write_text(
        json.dumps(report["environment"], indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "rows": int(len(results)),
        "selected_capacity": int(selected_capacity),
        "bootstrap_ci": bootstrap_result["percentile_ci95"],
        "git_sha": report["git_sha"],
    }, indent=2))


if __name__ == "__main__":
    main()
