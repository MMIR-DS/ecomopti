"""Stage C v4 hierarchical confirmation benchmark.

Primary inference uses simulator-truth policy value. DR policy value is used
for validation-only candidate selection and reported as an estimator diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import threadpoolctl
from scipy.stats import t
from threadpoolctl import threadpool_info, threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ecomopti.phase3.dgp_v4 import (
    build_fixed_baseline_and_propensity,
    freeze_response_parameters,
    resample_and_generate,
)

SCENARIOS = {
    "reference_infeasible": {"margin": 0.30, "cost": 10.00},
    "low_cost_sensitivity": {"margin": 0.30, "cost": 0.50},
    "higher_margin_sensitivity": {"margin": 0.50, "cost": 0.50},
}
MODEL_KINDS = ("hgb_s", "interaction_logistic")


def _single_native_thread(function):
    """Run numerical work with native BLAS/OpenMP pools constrained to one thread."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with threadpool_limits(limits=1):
            return function(*args, **kwargs)
    return wrapped
EXCLUDED_FEATURES = {
    "customerID", "E", "T", "Churn", "A", "Y",
    "true_propensity", "true_p0", "true_p1", "true_delta_p",
    "true_effect_y1_minus_y0", "synthetic_value_at_risk",
    "synthetic_treatment_cost", "true_incremental_net_value",
}


def _fit_model(train: pd.DataFrame, features: list[str], seed: int, kind: str):
    x = train[features].to_numpy(dtype=float)
    a = train["A"].to_numpy(dtype=float)
    y = train["Y"].to_numpy(dtype=float)
    if kind == "hgb_s":
        model = HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=100, max_leaf_nodes=7,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )
        model.fit(np.column_stack([x, a]), y)
        return model
    if kind == "interaction_logistic":
        design = np.column_stack([x, a, x * a[:, None]])
        model = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
        model.fit(design, y.astype(int))
        return model
    raise ValueError(f"unknown model kind: {kind}")


def _predict_potential(model, frame: pd.DataFrame, features: list[str], kind: str):
    x = frame[features].to_numpy(dtype=float)
    if kind == "hgb_s":
        mu1 = model.predict(np.column_stack([x, np.ones(len(x))]))
        mu0 = model.predict(np.column_stack([x, np.zeros(len(x))]))
    else:
        mu1 = model.predict_proba(np.column_stack([x, np.ones(len(x)), x]))[:, 1]
        mu0 = model.predict_proba(np.column_stack([x, np.zeros(len(x)), np.zeros_like(x)]))[:, 1]
    return np.clip(np.asarray(mu0, dtype=float), 0.0, 1.0), np.clip(
        np.asarray(mu1, dtype=float), 0.0, 1.0
    )


def _fit_deployable_risk_model(train: pd.DataFrame, features: list[str]):
    """Fit untreated churn risk using only observed controls in the training split."""
    controls = train.loc[train["A"] == 0]
    if controls.empty or controls["Y"].nunique() != 2:
        raise ValueError("control training data must contain both outcome classes")
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit(controls[features].to_numpy(dtype=float), controls["Y"].to_numpy(dtype=int))
    return model


def _dr_net_contributions(
    frame: pd.DataFrame, mu0: np.ndarray, mu1: np.ndarray,
    value_at_risk: np.ndarray, treatment_cost: float,
) -> np.ndarray:
    """AIPW contribution for incremental net benefit; propensity is known by design."""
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


def _select_positive(score: np.ndarray, fraction: float) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    if not 0.0 < fraction <= 1.0 or not np.isfinite(score).all():
        raise ValueError("invalid fraction or non-finite policy score")
    mask = np.zeros(len(score), dtype=bool)
    cap = int(np.floor(len(score) * fraction))
    eligible = np.flatnonzero(score > 0.0)
    if cap and len(eligible):
        order = eligible[np.argsort(-score[eligible], kind="mergesort")]
        mask[order[:cap]] = True
    return mask


def _select_top(score: np.ndarray, fraction: float) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    if not 0.0 < fraction <= 1.0 or not np.isfinite(score).all():
        raise ValueError("invalid fraction or non-finite ranking score")
    mask = np.zeros(len(score), dtype=bool)
    cap = int(np.floor(len(score) * fraction))
    if cap:
        order = np.argsort(-score, kind="mergesort")
        mask[order[:cap]] = True
    return mask


def _total_and_se(contributions: np.ndarray, selected: np.ndarray):
    influence = np.where(selected, contributions, 0.0)
    total = float(influence.sum())
    se = float(np.std(influence, ddof=1) * np.sqrt(len(influence))) if len(influence) > 1 else 0.0
    return total, se, influence


def _scenario_economics(frame: pd.DataFrame, scenario: str):
    spec = SCENARIOS[scenario]
    value = frame["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * spec["margin"]
    true_nb = frame["true_delta_p"].to_numpy(dtype=float) * value - spec["cost"]
    return value, float(spec["cost"]), true_nb


def _calibration_metrics(predicted_benefit: np.ndarray, true_benefit: np.ndarray):
    n_top = max(1, int(np.ceil(len(predicted_benefit) * 0.10)))
    top = np.argsort(-predicted_benefit, kind="mergesort")[:n_top]
    return {
        "top_decile_predicted_benefit": float(np.mean(predicted_benefit[top])),
        "top_decile_true_benefit": float(np.mean(true_benefit[top])),
        "top_decile_calibration_gap": float(
            np.mean(predicted_benefit[top]) - np.mean(true_benefit[top])
        ),
        "cate_rmse": float(np.sqrt(np.mean((predicted_benefit - true_benefit) ** 2))),
    }


def _cluster_summary(values: np.ndarray, *, bootstrap_replicates: int = 0, seed: int = 0):
    """t interval over independent outer-DGP cluster means; optional nested bootstrap."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1 or not np.isfinite(arr).all():
        raise ValueError("values must be a finite outer-draw by inner-repetition matrix")
    cluster_means = arr.mean(axis=1)
    mean = float(cluster_means.mean())
    se = float(cluster_means.std(ddof=1) / np.sqrt(len(cluster_means)))
    half = float(t.ppf(0.975, len(cluster_means) - 1) * se)
    result = {
        "mean": mean,
        "ci95_lower": mean - half,
        "ci95_upper": mean + half,
        "cluster_standard_error": se,
        "outer_dgp_draws": int(arr.shape[0]),
        "inner_repetitions_per_draw": int(arr.shape[1]),
        "inference": "95% t interval over independent outer-DGP cluster means",
    }
    if bootstrap_replicates:
        rng = np.random.default_rng(seed)
        draws = np.empty(bootstrap_replicates, dtype=float)
        n_outer, n_inner = arr.shape
        for b in range(bootstrap_replicates):
            outer_idx = rng.integers(0, n_outer, size=n_outer)
            sampled_cluster_means = []
            for outer_idx_value in outer_idx:
                inner_idx = rng.integers(0, n_inner, size=n_inner)
                sampled_cluster_means.append(float(arr[outer_idx_value, inner_idx].mean()))
            draws[b] = float(np.mean(sampled_cluster_means))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        result["hierarchical_bootstrap_ci95_lower"] = float(lo)
        result["hierarchical_bootstrap_ci95_upper"] = float(hi)
        result["hierarchical_bootstrap_replicates"] = int(bootstrap_replicates)
    return result


def _matrix(frame: pd.DataFrame, scenario: str, metric: str, outer_draws: int, inner_repetitions: int):
    selected = frame.loc[frame["scenario"] == scenario].pivot(
        index="outer_draw", columns="inner_rep", values=metric
    )
    selected = selected.reindex(index=range(outer_draws), columns=range(inner_repetitions))
    if selected.isna().any().any():
        raise ValueError(f"incomplete confirmation results for {scenario}/{metric}")
    return selected.to_numpy(dtype=float)


@_single_native_thread
def run_confirmation(
    phase1_splits: dict[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    outer_draws: int = 50,
    inner_repetitions: int = 10,
    fraction: float = 0.20,
    baseline_seed: int = 85001,
    outer_seed_start: int = 82000,
    assignment_seed_start: int = 1100000,
    resample_seed_start: int = 1200000,
    hierarchical_bootstrap_replicates: int = 2000,
):
    if outer_draws < 2 or inner_repetitions < 2:
        raise ValueError("outer_draws and inner_repetitions must both be at least 2")
    if not 0.0 < fraction <= 1.0 or hierarchical_bootstrap_replicates < 0:
        raise ValueError("invalid capacity fraction or bootstrap count")
    if set(phase1_splits) != {"train", "val", "test"}:
        raise ValueError("Phase 1 splits must contain train, val, and test")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = build_fixed_baseline_and_propensity(
        phase1_splits, out / "fixed_baseline_dgp", baseline_seed=baseline_seed
    )
    features = [c for c in base["train"].columns if c not in EXCLUDED_FEATURES]
    if not features:
        raise ValueError("no model features remain after leakage exclusions")
    for split_name in ("train", "val", "test"):
        if not set(features).issubset(base[split_name].columns):
            raise ValueError(f"{split_name}: feature schema differs from train")

    rows = []
    for outer in range(outer_draws):
        params = freeze_response_parameters(base, outer_seed_start + outer)
        for inner in range(inner_repetitions):
            seed_offset = outer * 100 + inner
            random_seed = assignment_seed_start + seed_offset
            resample_seed = resample_seed_start + seed_offset
            generated = resample_and_generate(
                base, params, random_seed=random_seed, resample_seed=resample_seed
            )
            train, val, test = generated["train"], generated["val"], generated["test"]
            models = {
                kind: _fit_model(train, features, random_seed + 31, kind)
                for kind in MODEL_KINDS
            }
            val_predictions = {
                kind: _predict_potential(models[kind], val, features, kind)
                for kind in MODEL_KINDS
            }
            test_predictions = {
                kind: _predict_potential(models[kind], test, features, kind)
                for kind in MODEL_KINDS
            }
            risk_model = _fit_deployable_risk_model(train, features)
            risk_val = risk_model.predict_proba(val[features].to_numpy(dtype=float))[:, 1]
            risk_test = risk_model.predict_proba(test[features].to_numpy(dtype=float))[:, 1]

            for scenario_index, scenario in enumerate(SCENARIOS):
                val_value, cost, val_true_nb = _scenario_economics(val, scenario)
                candidate_dr_values = {}
                for kind in MODEL_KINDS:
                    mu0, mu1 = val_predictions[kind]
                    score = (mu0 - mu1) * val_value - cost
                    selected = _select_positive(score, fraction)
                    dr_contrib = _dr_net_contributions(val, mu0, mu1, val_value, cost)
                    candidate_dr_values[kind] = float(dr_contrib[selected].sum())

                # No action is a selectable policy. Choose a model only if its
                # validation DR value is positive; otherwise freeze no action.
                best_model = max(MODEL_KINDS, key=lambda kind: candidate_dr_values[kind])
                chosen = best_model if candidate_dr_values[best_model] > 0.0 else "no_action"
                diagnostic_model = best_model
                mu0_test, mu1_test = test_predictions[diagnostic_model]
                test_value, test_cost, test_true_nb = _scenario_economics(test, scenario)
                predicted_nb = (mu0_test - mu1_test) * test_value - test_cost
                uplift_selected = (
                    _select_positive(predicted_nb, fraction)
                    if chosen != "no_action" else np.zeros(len(test), dtype=bool)
                )
                risk_selected = _select_top(risk_test * test_value, fraction)

                # Same random-targeting draw is reused across economic scenarios.
                random_rng = np.random.default_rng(
                    np.random.SeedSequence([random_seed, 0, 5519])
                )
                cap = int(np.floor(len(test) * fraction))
                random_selected = np.zeros(len(test), dtype=bool)
                if cap:
                    random_selected[random_rng.choice(len(test), size=cap, replace=False)] = True
                oracle_selected = _select_positive(test_true_nb, fraction)

                uplift_true = float(test_true_nb[uplift_selected].sum())
                risk_true = float(test_true_nb[risk_selected].sum())
                random_true = float(test_true_nb[random_selected].sum())
                oracle_true = float(test_true_nb[oracle_selected].sum())

                dr_contrib = _dr_net_contributions(
                    test, mu0_test, mu1_test, test_value, test_cost
                )
                dr_uplift, dr_uplift_se, uplift_influence = _total_and_se(
                    dr_contrib, uplift_selected
                )
                dr_risk, _, risk_influence = _total_and_se(dr_contrib, risk_selected)
                dr_advantage = float((uplift_influence - risk_influence).sum())
                dr_advantage_se = float(
                    np.std(uplift_influence - risk_influence, ddof=1) * np.sqrt(len(test))
                ) if len(test) > 1 else 0.0
                cal = _calibration_metrics(mu0_test - mu1_test, test["true_delta_p"].to_numpy())
                rows.append({
                    "outer_draw": outer,
                    "inner_rep": inner,
                    "scenario": scenario,
                    "chosen_model": chosen,
                    "validation_dr_hgb": candidate_dr_values["hgb_s"],
                    "validation_dr_interaction_logistic": candidate_dr_values["interaction_logistic"],
                    "validation_dr_selected": candidate_dr_values.get(chosen, 0.0),
                    "uplift_selected_n": int(uplift_selected.sum()),
                    "risk_selected_n": int(risk_selected.sum()),
                    "uplift_true_value": uplift_true,
                    "risk_true_value": risk_true,
                    "uplift_advantage_over_risk": uplift_true - risk_true,
                    "random_true_value": random_true,
                    "oracle_true_value": oracle_true,
                    "oracle_regret": oracle_true - uplift_true,
                    "dr_uplift_value": dr_uplift,
                    "dr_uplift_se": dr_uplift_se,
                    "dr_risk_value": dr_risk,
                    "dr_advantage_over_risk": dr_advantage,
                    "dr_advantage_se": dr_advantage_se,
                    "dr_uplift_covered": bool(
                        dr_uplift - 1.96 * dr_uplift_se <= uplift_true
                        <= dr_uplift + 1.96 * dr_uplift_se
                    ),
                    "dr_advantage_covered": bool(
                        dr_advantage - 1.96 * dr_advantage_se
                        <= uplift_true - risk_true
                        <= dr_advantage + 1.96 * dr_advantage_se
                    ),
                    **cal,
                    "outer_dgp_seed": params.dgp_seed,
                    "assignment_outcome_seed": random_seed,
                    "resample_seed": resample_seed,
                })

    results = pd.DataFrame(rows)
    expected_rows = outer_draws * inner_repetitions * len(SCENARIOS)
    if len(results) != expected_rows or results.duplicated(
        ["outer_draw", "inner_rep", "scenario"]
    ).any():
        raise RuntimeError("confirmation result grid is incomplete or duplicated")
    results.to_csv(out / "repetition_metrics.csv", index=False)

    scenario_summaries = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        metrics = {}
        for metric_index, metric in enumerate((
            "uplift_true_value", "risk_true_value", "uplift_advantage_over_risk",
            "random_true_value", "oracle_true_value", "oracle_regret",
            "dr_uplift_value", "dr_advantage_over_risk",
        )):
            metrics[metric] = _cluster_summary(
                _matrix(results, scenario, metric, outer_draws, inner_repetitions),
                bootstrap_replicates=(
                    hierarchical_bootstrap_replicates
                    if metric in {"uplift_true_value", "uplift_advantage_over_risk"}
                    else 0
                ),
                seed=99000 + scenario_index * 100 + metric_index,
            )
        dr_bias_matrix = _matrix(results, scenario, "dr_uplift_value", outer_draws, inner_repetitions) - _matrix(
            results, scenario, "uplift_true_value", outer_draws, inner_repetitions
        )
        dr_adv_bias_matrix = _matrix(
            results, scenario, "dr_advantage_over_risk", outer_draws, inner_repetitions
        ) - _matrix(results, scenario, "uplift_advantage_over_risk", outer_draws, inner_repetitions)
        dr_bias = _cluster_summary(dr_bias_matrix)
        dr_adv_bias = _cluster_summary(dr_adv_bias_matrix)
        scenario_rows = results.loc[results["scenario"] == scenario]
        model_counts = scenario_rows["chosen_model"].value_counts().to_dict()
        scenario_summaries[scenario] = {
            "economics": SCENARIOS[scenario],
            "primary_metrics": metrics,
            "dr_diagnostics": {
                "mean_bias_absolute_value": dr_bias,
                "mean_bias_advantage_over_risk": dr_adv_bias,
                "absolute_value_empirical_coverage": float(scenario_rows["dr_uplift_covered"].mean()),
                "advantage_empirical_coverage": float(scenario_rows["dr_advantage_covered"].mean()),
                "mean_per_cohort_absolute_se": float(scenario_rows["dr_uplift_se"].mean()),
                "mean_per_cohort_advantage_se": float(scenario_rows["dr_advantage_se"].mean()),
                "interpretation": (
                    "DR is a secondary estimator diagnostic. It is not a mandatory superiority GO gate; "
                    "coverage is empirical across dependent test cohorts and must be interpreted with the "
                    "outer-DGP clustering and fixed Phase 1 population limitation."
                ),
            },
            "model_selection": {
                "counts": {kind: int(model_counts.get(kind, 0)) for kind in (*MODEL_KINDS, "no_action")},
                "frequencies": {
                    kind: float(model_counts.get(kind, 0) / len(scenario_rows))
                    for kind in (*MODEL_KINDS, "no_action")
                },
            },
            "calibration": {
                column: float(scenario_rows[column].mean())
                for column in (
                    "top_decile_predicted_benefit", "top_decile_true_benefit",
                    "top_decile_calibration_gap", "cate_rmse",
                )
            },
        }

    low = scenario_summaries["low_cost_sensitivity"]["primary_metrics"]
    high = scenario_summaries["higher_margin_sensitivity"]["primary_metrics"]
    ref = scenario_summaries["reference_infeasible"]["primary_metrics"]
    gate_low_abs = low["uplift_true_value"]["ci95_lower"] > 0.0
    gate_low_risk = low["uplift_advantage_over_risk"]["ci95_lower"] > 0.0
    gate_high_abs = high["uplift_true_value"]["ci95_lower"] > 0.0
    gate_high_risk = high["uplift_advantage_over_risk"]["ci95_lower"] > 0.0
    # No-action is feasible, so the negative control must not show positive value;
    # a zero-valued no-action policy is acceptable and is not forced below zero.
    gate_reference = ref["uplift_true_value"]["ci95_upper"] <= 0.0
    decision = {
        "low_cost_absolute_value": "GO" if gate_low_abs else "NO-GO",
        "low_cost_superiority_to_deployable_risk": "GO" if gate_low_risk else "NO-GO",
        "higher_margin_absolute_value": "GO" if gate_high_abs else "NO-GO",
        "higher_margin_superiority_to_deployable_risk": "GO" if gate_high_risk else "NO-GO",
        "reference_negative_control": "PASS" if gate_reference else "FAIL",
        "synthetic_confirmation": (
            "GO" if gate_low_abs and gate_low_risk and gate_high_abs
            and gate_high_risk and gate_reference else "NO-GO"
        ),
        "dr_is_formal_gate": False,
        "capacity_fraction_is_maximum_not_quota": True,
        "risk_priority_is_deployable_control_trained_model": True,
        "simulator_truth_used_for_model_selection": False,
        "test_model_selected_using_validation_only": True,
        "all_three_scenarios_use_common_random_numbers": True,
        "scope": "conditional on fixed Phase 1 split population and frozen baseline-risk/propensity realization",
        "business_claim": "No real-world profitability, retention impact, revenue, margin, or ROI claim is supported.",
        "stage_d_authorized": False,
    }
    manifest = {
        "protocol": "Stage C v4 hierarchical confirmation",
        "protocol_version": "1.0",
        "outer_dgp_draws": outer_draws,
        "inner_repetitions_per_draw": inner_repetitions,
        "complete_pipeline_repetitions": outer_draws * inner_repetitions,
        "scenario_evaluations": expected_rows,
        "capacity_fraction": fraction,
        "baseline_seed": baseline_seed,
        "baseline_realization": (
            "One fixed train-only v2 risk/propensity realization is reused across all repetitions. "
            "The preliminary v2 A/Y draws are discarded and replaced by fresh v4 assignment/outcome draws."
        ),
        "phase1_split_sha256": {
            name: hashlib.sha256(
                phase1_splits[name].to_csv(index=False).encode("utf-8")
            ).hexdigest()
            for name in ("train", "val", "test")
        },
        "outer_seed_start": outer_seed_start,
        "assignment_seed_start": assignment_seed_start,
        "resample_seed_start": resample_seed_start,
        "hierarchical_bootstrap_replicates": hierarchical_bootstrap_replicates,
        "response_parameter_distribution": {
            "coefficient_mean": [0.55, 0.35, 0.20],
            "coefficient_sd": [0.06, 0.06, 0.025],
            "effect_amplitude": "0.035 * Uniform(0.85, 1.15)",
            "response_threshold_quantile": 0.35,
            "threshold_and_feature_scaling_frozen_within_outer_draw": True,
        },
        "uncertainty_design": {
            "baseline_risk_and_propensity": "one fixed train-only v2 realization",
            "outer": "response-function parameter draws",
            "inner": "independent train/validation/test customer bootstrap resampling and fresh assignment/outcome randomness",
            "primary_inference": "t interval over outer-DGP cluster means",
            "sensitivity_inference": "nested hierarchical bootstrap over outer draws and inner repetitions",
            "population_scope": "fixed Phase 1 split population; no new-population generalization claim",
        },
        "model_candidates": list(MODEL_KINDS),
        "model_selection": "highest validation DR-estimated policy value, separately by economic scenario",
        "primary_estimand": "simulator-truth total incremental net value of frozen ranking policy",
        "dr_role": "validation model selection and secondary estimator diagnostic; not a mandatory superiority GO gate",
        "risk_comparator": "train-only logistic regression fit on observed controls; rank by predicted untreated churn risk times value-at-risk",
        "negative_control_rule": "reference-infeasible upper 95% bound must be <= 0; no-action value zero is acceptable",
        "scenario_economics": SCENARIOS,
        "github_sha": os.environ.get("GITHUB_SHA"),
        "python_version": platform.python_version(),
        "runtime_environment": {
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "threadpoolctl": threadpoolctl.__version__,
            "native_threadpools": threadpool_info(),
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "determinism_controls": {
            "native_thread_limit": 1,
            "random_generators": "NumPy default_rng with explicit SeedSequence streams",
            "reproducibility_claim": "same locked environment and runner class; duplicate-run equality must be verified from artifacts",
        },
    }
    (out / "summary.json").write_text(json.dumps({
        "manifest": manifest, "decision": decision, "scenarios": scenario_summaries,
    }, indent=2), encoding="utf-8")
    (out / "manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    outer_summary_rows = []
    for (scenario, outer), group in results.groupby(["scenario", "outer_draw"]):
        outer_summary_rows.append({
            "scenario": scenario,
            "outer_draw": int(outer),
            "n_inner_repetitions": int(len(group)),
            "mean_uplift_true_value": float(group["uplift_true_value"].mean()),
            "mean_uplift_advantage_over_risk": float(group["uplift_advantage_over_risk"].mean()),
            "mean_dr_bias": float((group["dr_uplift_value"] - group["uplift_true_value"]).mean()),
        })
    pd.DataFrame(outer_summary_rows).to_csv(out / "outer_draw_summary.csv", index=False)
    results.groupby(["scenario", "chosen_model"]).size().rename("count").reset_index().to_csv(
        out / "model_selection_stability.csv", index=False
    )
    results.groupby("scenario")[[
        "top_decile_predicted_benefit", "top_decile_true_benefit",
        "top_decile_calibration_gap", "cate_rmse",
    ]].mean().reset_index().to_csv(out / "calibration_diagnostics.csv", index=False)
    return {"manifest": manifest, "decision": decision, "scenarios": scenario_summaries}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-draws", type=int, default=50)
    parser.add_argument("--inner-repetitions", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--baseline-seed", type=int, default=85001)
    parser.add_argument("--outer-seed-start", type=int, default=82000)
    parser.add_argument("--assignment-seed-start", type=int, default=1100000)
    parser.add_argument("--resample-seed-start", type=int, default=1200000)
    parser.add_argument("--hierarchical-bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/v4/confirmation"))
    args = parser.parse_args()
    phase1_splits = {
        name: pd.read_csv(Path("data/splits") / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    result = run_confirmation(
        phase1_splits, args.output,
        outer_draws=args.outer_draws,
        inner_repetitions=args.inner_repetitions,
        fraction=args.fraction,
        baseline_seed=args.baseline_seed,
        outer_seed_start=args.outer_seed_start,
        assignment_seed_start=args.assignment_seed_start,
        resample_seed_start=args.resample_seed_start,
        hierarchical_bootstrap_replicates=args.hierarchical_bootstrap_replicates,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
