"""Nested cross-fitting sensitivity for Phase 3 (Telco-only, exploratory).

The original Phase 1 train/validation/test rows are recombined exactly once.
A single frozen v2 baseline-risk/propensity realization is reused. Each
simulation context generates one treatment and outcome per customer, then
uses nested 5x4 cross-fitting for policy selection and out-of-fold evaluation.
This is exploratory, not a confirmatory gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ecomopti.phase3.benchmark_oc import (
    MODEL_KINDS, _dr_net_contributions, _fit_model, _select_positive,
)
from ecomopti.phase3.dgp_v2 import generate_v2_splits
from ecomopti.phase3.dgp_v4 import _response_effect, freeze_response_parameters

SCENARIOS = (
    ("null_effect", 0.0, "null"),
    ("constant_2pp", 0.02, "constant"),
    ("heterogeneous_2pp", 0.02, "heterogeneous"),
    ("heterogeneous_3pp", 0.03, "heterogeneous"),
)
OUTER_FOLDS = 5
INNER_FOLDS = 4
CAPACITY_FRACTION = 0.20
LCB_Z = 1.96  # Bonferroni simultaneous one-sided 95% across two candidates
HETEROGENEITY_SD = 0.005
MARGIN_RATE = 0.30
HORIZON_MONTHS = 6
TREATMENT_COST = 0.50
EXCLUDED = {
    "customerID", "E", "T", "Churn", "A", "Y", "true_propensity",
    "true_p0", "true_p1", "true_delta_p", "true_effect_y1_minus_y0",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
    "true_incremental_net_value",
}


def validate_phase1_reconciliation(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Validate disjoint, unique source IDs and identical feature schemas."""
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Phase 1 splits must contain exactly train, val, and test")
    frames = []
    schema = None
    all_ids = []
    for name in ("train", "val", "test"):
        frame = splits[name].copy()
        if frame.empty or "customerID" not in frame or "E" not in frame:
            raise ValueError(f"{name}: non-empty split with customerID and E is required")
        if frame["customerID"].isna().any():
            raise ValueError(f"{name}: customer IDs must be non-null")
        ids = frame["customerID"].astype(str)
        if ids.duplicated().any():
            raise ValueError(f"{name}: customer IDs must be non-null and unique")
        all_ids.extend(ids.tolist())
        cols = tuple(c for c in frame.columns if c != "customerID")
        if schema is None:
            schema = cols
        elif cols != schema:
            raise ValueError(f"{name}: feature schema/order differs from train")
        frame["phase1_split"] = name
        frames.append(frame)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("customer IDs overlap across Phase 1 splits")
    return pd.concat(frames, ignore_index=True)


def build_nested_folds(frame: pd.DataFrame, seed: int,
                       outer_folds: int = OUTER_FOLDS,
                       inner_folds: int = INNER_FOLDS):
    """Return positional outer and inner folds; inner indices are outer-train local."""
    y = frame["E"].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("historical churn label E must contain both classes")
    if int(np.bincount(y).min()) < outer_folds:
        raise ValueError("not enough examples per E class for outer stratification")
    outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    result = []
    for fold_id, (train_idx, test_idx) in enumerate(outer.split(np.zeros(len(y)), y)):
        if np.intersect1d(train_idx, test_idx).size:
            raise AssertionError("outer train/test overlap")
        inner_y = y[train_idx]
        if int(np.bincount(inner_y).min()) < inner_folds:
            raise ValueError("not enough examples per E class for inner stratification")
        inner = StratifiedKFold(
            n_splits=inner_folds, shuffle=True, random_state=seed + 1009 + fold_id
        )
        inner_parts = list(inner.split(np.zeros(len(inner_y)), inner_y))
        result.append((train_idx, test_idx, inner_parts))
    return result


def _predict_mu01(model, frame: pd.DataFrame, features: list[str], kind: str):
    x = frame[features].to_numpy(dtype=float)
    if kind == "hgb_s":
        mu0 = model.predict(np.column_stack([x, np.zeros(len(x))]))
        mu1 = model.predict(np.column_stack([x, np.ones(len(x))]))
    else:
        mu0 = model.predict_proba(
            np.column_stack([x, np.zeros(len(x)), np.zeros_like(x)])
        )[:, 1]
        mu1 = model.predict_proba(
            np.column_stack([x, np.ones(len(x)), x])
        )[:, 1]
    return np.clip(np.asarray(mu0, dtype=float), 0.0, 1.0), np.clip(
        np.asarray(mu1, dtype=float), 0.0, 1.0
    )


def _inner_oof_predictions(outer_train: pd.DataFrame, features: list[str],
                           inner_parts, seed: int, kind: str):
    """Predict each outer-training row once using a model that excludes that row."""
    n = len(outer_train)
    mu0 = np.full(n, np.nan, dtype=float)
    mu1 = np.full(n, np.nan, dtype=float)
    visits = np.zeros(n, dtype=np.int8)
    for inner_id, (fit_idx, val_idx) in enumerate(inner_parts):
        if np.intersect1d(fit_idx, val_idx).size:
            raise AssertionError("inner train/validation overlap")
        model = _fit_model(
            outer_train.iloc[fit_idx], features, seed + inner_id * 31, kind
        )
        pred0, pred1 = _predict_mu01(
            model, outer_train.iloc[val_idx], features, kind
        )
        mu0[val_idx], mu1[val_idx] = pred0, pred1
        visits[val_idx] += 1
    if not np.all(visits == 1) or not np.isfinite(mu0).all() or not np.isfinite(mu1).all():
        raise AssertionError("each outer-training row must receive exactly one inner OOF prediction")
    return mu0, mu1


def _select_candidate(outer_train: pd.DataFrame, features: list[str],
                     inner_parts, seed: int):
    candidate_results = {}
    value = outer_train["synthetic_value_at_risk"].to_numpy(dtype=float)
    cost = outer_train["synthetic_treatment_cost"].to_numpy(dtype=float)
    for model_id, kind in enumerate(MODEL_KINDS):
        mu0, mu1 = _inner_oof_predictions(
            outer_train, features, inner_parts, seed + model_id * 10007, kind
        )
        score = (mu0 - mu1) * value - cost
        policy = _select_positive(score, CAPACITY_FRACTION)
        dr = _dr_net_contributions(outer_train, mu0, mu1)
        influence = np.where(policy, dr, 0.0)
        estimate = float(influence.sum())
        se = float(np.std(influence, ddof=1) * np.sqrt(len(influence))) if len(influence) > 1 else 0.0
        candidate_results[kind] = {
            "dr_sum": estimate, "se_sum": se, "lcb_sum": estimate - LCB_Z * se,
            "selected_n": int(policy.sum()),
        }
    best = max(MODEL_KINDS, key=lambda kind: candidate_results[kind]["lcb_sum"])
    selected = best if candidate_results[best]["lcb_sum"] > 0.0 else "no_action"
    return selected, candidate_results


def _generate_context(base_splits: Mapping[str, pd.DataFrame],
                      phase1_all: pd.DataFrame, context_id: int, seed: int,
                      scenario: str, target_mean: float, shape: str):
    """Generate one coherent A,Y per original Telco customer for this context."""
    params = freeze_response_parameters(base_splits, seed + 17 * context_id)
    train_shape = _response_effect(base_splits["train"], params)
    center = float(train_shape.mean())
    scale = max(float(train_shape.std()), 1e-8)
    if shape == "null":
        delta = np.zeros(len(phase1_all), dtype=float)
    elif shape == "constant":
        delta = np.full(len(phase1_all), target_mean, dtype=float)
    elif shape == "heterogeneous":
        delta = target_mean + HETEROGENEITY_SD * (
            _response_effect(phase1_all, params) - center
        ) / scale
    else:
        raise ValueError(f"unknown effect shape: {shape}")

    frame = phase1_all.copy().reset_index(drop=True)
    p0 = frame["true_p0"].to_numpy(dtype=float)
    propensity = frame["true_propensity"].to_numpy(dtype=float)
    p1 = p0 - delta
    if not np.isfinite(p1).all() or (p1 < 0.0).any() or (p1 > 1.0).any():
        raise ValueError(f"{scenario}: potential outcome probability outside [0,1]")
    if not np.isfinite(propensity).all() or (propensity <= 0.0).any() or (propensity >= 1.0).any():
        raise ValueError("propensity must lie strictly inside (0,1)")

    streams = np.random.SeedSequence([seed, context_id, 9109]).spawn(2)
    assignment_rng, outcome_rng = (np.random.default_rng(s) for s in streams)
    treatment = assignment_rng.binomial(1, propensity).astype(np.int8)
    outcome = outcome_rng.binomial(1, np.where(treatment == 1, p1, p0)).astype(np.int8)
    frame["A"] = treatment
    frame["Y"] = outcome
    frame["true_p1"] = p1
    frame["true_delta_p"] = delta
    frame["true_effect_y1_minus_y0"] = -delta
    frame["synthetic_value_at_risk"] = (
        frame["MonthlyCharges"].to_numpy(dtype=float) * HORIZON_MONTHS * MARGIN_RATE
    )
    frame["synthetic_treatment_cost"] = TREATMENT_COST
    frame["true_incremental_net_value"] = (
        delta * frame["synthetic_value_at_risk"].to_numpy(dtype=float) - TREATMENT_COST
    )
    if frame["customerID"].duplicated().any() or len(frame) != len(phase1_all):
        raise AssertionError("cross-fit context must contain every original customer exactly once")
    return frame


def evaluate_context(frame: pd.DataFrame, seed: int, context_id: int,
                     scenario: str, target_mean: float):
    features = [c for c in frame.columns if c not in EXCLUDED and c not in {"phase1_split"}]
    if not features:
        raise ValueError("no model features remain")
    folds = build_nested_folds(frame, seed)
    n = len(frame)
    outer_test_visits = np.zeros(n, dtype=np.int8)
    selected = np.zeros(n, dtype=bool)
    risk_selected = np.zeros(n, dtype=bool)
    dr_if = np.zeros(n, dtype=float)
    selected_models = []
    fold_diagnostics = []

    for fold_id, (train_idx, test_idx, inner_parts) in enumerate(folds):
        outer_train = frame.iloc[train_idx].reset_index(drop=True)
        outer_test = frame.iloc[test_idx].reset_index(drop=True)
        chosen, candidates = _select_candidate(
            outer_train, features, inner_parts, seed + fold_id * 100003
        )
        outer_test_visits[test_idx] += 1
        if chosen != "no_action":
            model = _fit_model(
                outer_train, features, seed + fold_id * 100003 + 700001, chosen
            )
            mu0, mu1 = _predict_mu01(model, outer_test, features, chosen)
            score = (
                (mu0 - mu1) * outer_test["synthetic_value_at_risk"].to_numpy(dtype=float)
                - outer_test["synthetic_treatment_cost"].to_numpy(dtype=float)
            )
            selected[test_idx] = _select_positive(score, CAPACITY_FRACTION)
            contributions = _dr_net_contributions(outer_test, mu0, mu1)
            dr_if[test_idx] = np.where(selected[test_idx], contributions, 0.0)
        selected_models.append(chosen)
        fold_diagnostics.append({
            "fold": fold_id, "selected_model": chosen,
            "candidate_lcb": candidates,
            "outer_train_n": len(train_idx), "outer_test_n": len(test_idx),
        })

        controls = outer_train.loc[outer_train["A"] == 0]
        if controls["Y"].nunique() != 2:
            raise ValueError(f"outer fold {fold_id}: control outcome lacks both classes")
        risk_model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        risk_model.fit(controls[features].to_numpy(dtype=float), controls["Y"].to_numpy(dtype=int))
        risk = risk_model.predict_proba(outer_test[features].to_numpy(dtype=float))[:, 1]
        risk_score = risk * outer_test["synthetic_value_at_risk"].to_numpy(dtype=float)
        risk_count = int(np.floor(len(outer_test) * CAPACITY_FRACTION))
        local_risk = np.zeros(len(outer_test), dtype=bool)
        if risk_count:
            local_risk[np.argsort(-risk_score, kind="mergesort")[:risk_count]] = True
        risk_selected[test_idx] = local_risk

    if not np.all(outer_test_visits == 1):
        raise AssertionError("every customer must be an outer test case exactly once")
    truth = frame["true_incremental_net_value"].to_numpy(dtype=float)
    delta = frame["true_delta_p"].to_numpy(dtype=float)
    n_selected = int(selected.sum())
    value_truth = float(truth[selected].sum() * 1000.0 / n)
    value_dr = float(dr_if.sum() * 1000.0 / n)
    dr_se = (
        float(np.std(dr_if, ddof=1) * np.sqrt(n) * 1000.0 / n)
        if n > 1 else 0.0
    )
    lower, upper = value_dr - 1.96 * dr_se, value_dr + 1.96 * dr_se
    risk_value = float(truth[risk_selected].sum() * 1000.0 / n)
    oracle_selected = _select_positive(truth, CAPACITY_FRACTION)
    oracle_value = float(truth[oracle_selected].sum() * 1000.0 / n)
    chosen_delta = delta[selected]
    value_gross = float((delta * frame["synthetic_value_at_risk"].to_numpy(dtype=float))[selected].sum() * 1000.0 / n)
    value_cost = float(frame["synthetic_treatment_cost"].to_numpy(dtype=float)[selected].sum() * 1000.0 / n)
    return {
        "context_id": context_id, "scenario": scenario,
        "target_effect_pp": target_mean * 100.0,
        "realized_population_mean_effect_pp": float(delta.mean() * 100.0),
        "n_customers": n, "n_selected": n_selected,
        "intervention_selected": bool(n_selected > 0),
        "selected_fraction": float(n_selected / n),
        "selected_model_counts": json.dumps({
            kind: selected_models.count(kind) for kind in (*MODEL_KINDS, "no_action")
        }, sort_keys=True),
        "policy_value_truth_per_1000": value_truth,
        "policy_value_dr_per_1000": value_dr,
        "policy_value_dr_se_per_1000": dr_se,
        "policy_value_dr_ci_lower_per_1000": lower,
        "policy_value_dr_ci_upper_per_1000": upper,
        "dr_ci_covers_truth": bool(lower <= value_truth <= upper),
        "advantage_vs_risk_per_1000": value_truth - risk_value,
        "risk_policy_value_per_1000": risk_value,
        "oracle_value_per_1000": oracle_value,
        "regret_per_1000": oracle_value - value_truth,
        "selected_mean_churn_reduction_pp": float(chosen_delta.mean() * 100.0) if n_selected else 0.0,
        "selected_adverse_share": float(np.mean(chosen_delta < -1e-12)) if n_selected else 0.0,
        "selected_nonbenefit_share": float(np.mean(chosen_delta <= 1e-12)) if n_selected else 0.0,
        "selected_gross_benefit_per_1000": value_gross,
        "selected_treatment_cost_per_1000": value_cost,
        "outer_fold_diagnostics": json.dumps(fold_diagnostics, sort_keys=True),
    }


def run_crossfit(phase1_splits: Mapping[str, pd.DataFrame], output_dir: Path | str,
                 *, contexts: int = 30, seed: int = 20261212):
    if contexts < 1 or seed < 0:
        raise ValueError("contexts must be positive and seed non-negative")
    phase1_all = validate_phase1_reconciliation(phase1_splits)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Freeze p0 and e once from the Phase 1 train split; reuse across contexts.
    baseline = generate_v2_splits(
        phase1_splits, out / "frozen_baseline", seed=85001,
        baseline_target=0.18, assignment_rate=0.35,
    )
    base_splits = baseline["splits"]
    by_id = {}
    for split in ("train", "val", "test"):
        frame = base_splits[split]
        for _, row in frame.iterrows():
            by_id[str(row["customerID"])] = row
    base_all = pd.DataFrame([by_id[str(cid)] for cid in phase1_all["customerID"].astype(str)])
    base_all["E"] = phase1_all["E"].to_numpy(dtype=int)
    base_all["phase1_split"] = phase1_all["phase1_split"].to_numpy()
    if base_all["customerID"].astype(str).tolist() != phase1_all["customerID"].astype(str).tolist():
        raise AssertionError("frozen baseline rows failed to reconcile to Phase 1 customer order")

    rows, failures = [], []
    for context_id in range(contexts):
        context_seed = seed + context_id * 1000003
        for scenario, target, shape in SCENARIOS:
            try:
                generated = _generate_context(
                    base_splits, base_all, context_id, context_seed,
                    scenario, target, shape,
                )
                rows.append(evaluate_context(
                    generated, context_seed + 701, context_id, scenario, target
                ))
            except Exception as exc:
                failures.append({
                    "context_id": context_id, "scenario": scenario,
                    "target_effect_pp": target * 100.0,
                    "error_type": type(exc).__name__, "error": str(exc),
                })

    metrics = pd.DataFrame(rows)
    failure_df = pd.DataFrame(
        failures, columns=["context_id", "scenario", "target_effect_pp", "error_type", "error"]
    )
    metrics.to_csv(out / "crossfit_context_metrics.csv", index=False)
    failure_df.to_csv(out / "failure_log.csv", index=False)
    if not metrics.empty:
        summary = metrics.groupby(["scenario", "target_effect_pp"], dropna=False).agg(
            n_contexts=("context_id", "nunique"),
            intervention_rate=("intervention_selected", "mean"),
            mean_selected_fraction=("selected_fraction", "mean"),
            mean_policy_value_truth_per_1000=("policy_value_truth_per_1000", "mean"),
            sd_policy_value_truth_per_1000=("policy_value_truth_per_1000", "std"),
            mean_policy_value_dr_per_1000=("policy_value_dr_per_1000", "mean"),
            mean_dr_ci_coverage=("dr_ci_covers_truth", "mean"),
            mean_advantage_vs_risk_per_1000=("advantage_vs_risk_per_1000", "mean"),
            mean_regret_per_1000=("regret_per_1000", "mean"),
            mean_selected_effect_pp=("selected_mean_churn_reduction_pp", "mean"),
            mean_adverse_share=("selected_adverse_share", "mean"),
            mean_nonbenefit_share=("selected_nonbenefit_share", "mean"),
            mean_gross_benefit_per_1000=("selected_gross_benefit_per_1000", "mean"),
            mean_treatment_cost_per_1000=("selected_treatment_cost_per_1000", "mean"),
        ).reset_index()
        summary["mcse_policy_value_truth_per_1000"] = (
            summary["sd_policy_value_truth_per_1000"] / np.sqrt(summary["n_contexts"].clip(lower=1))
        )
        summary.to_csv(out / "crossfit_summary.csv", index=False)
    else:
        summary = pd.DataFrame()

    id_hash = hashlib.sha256(
        "\n".join(phase1_all["customerID"].astype(str).tolist()).encode("utf-8")
    ).hexdigest()
    manifest = {
        "protocol": "stage_c_nested_crossfit_v0.1_exploratory",
        "seed": int(seed), "contexts_requested": int(contexts),
        "contexts_successful": int(metrics["context_id"].nunique()) if not metrics.empty else 0,
        "scenario_count": len(SCENARIOS), "scenarios": [
            {"name": name, "target_effect_pp": target * 100.0, "shape": shape}
            for name, target, shape in SCENARIOS
        ],
        "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
        "capacity_fraction_max": CAPACITY_FRACTION,
        "independent_unit": "independent DGP/assignment/outcome simulation context conditional on fixed Telco covariates",
        "population_scope": "all original Phase 1 Telco customers exactly once per context; no row duplication or external-population claim",
        "baseline": {
            "source": "single frozen train-only v2 baseline-risk and propensity realization",
            "baseline_seed": 85001,
            "achieved_train_mean_p0": float(base_splits["train"]["true_p0"].mean()),
            "propensity_min": float(min(x["true_propensity"].min() for x in base_splits.values())),
            "propensity_max": float(max(x["true_propensity"].max() for x in base_splits.values())),
        },
        "selection": "4-fold inner OOF DR selection; Bonferroni simultaneous one-sided 95% LCB across two pre-specified candidates; no-action allowed",
        "evaluation": "5-fold outer cross-fit; each customer is outer test exactly once; aggregate OOF contributions within context",
        "uncertainty": "customer-level influence-function SE is descriptive within context; Monte Carlo uncertainty is across independent DGP/assignment/outcome contexts; folds are not independent contexts",
        "economics": {
            "value_formula": "MonthlyCharges * 6 * 0.30",
            "treatment_cost": TREATMENT_COST,
            "unit": "synthetic_value_unit_not_currency_or_profit",
        },
        "customer_id_sha256": id_hash,
        "baseline_source_split_data_sha256": baseline["manifest"]["source_split_data_hash"],
        "baseline_customer_id_sha256": baseline["manifest"]["customer_id_hash"],
        "failure_count": len(failures),
        "successful_context_scenario_records": len(rows),
        "verdict": "EXPLORATORY_ONLY_NO_FORMAL_GO_GATE",
        "not_estimated": [
            "external-population representativeness",
            "real-world campaign impact or ROI",
            "user-approved practical MDE/value tolerance",
            "confirmatory acceptance-gate status",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest, "metrics": metrics, "summary": summary, "failures": failure_df}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/crossfit"))
    args = parser.parse_args()
    splits = {
        name: pd.read_csv(Path("data/splits") / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    result = run_crossfit(splits, args.output, contexts=args.contexts, seed=args.seed)
    print(json.dumps(result["manifest"], indent=2))


if __name__ == "__main__":
    main()
