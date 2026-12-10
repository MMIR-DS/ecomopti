"""Stage D multi-seed economic policy evaluation using pinned Stage C v4 DGP.

This is an exploratory, locked-test evaluation of customer-level predictions.
It does not modify the frozen Stage C v4 confirmation or assert business ROI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

from ecomopti.phase3.dgp_v4 import (
    build_fixed_baseline_and_propensity,
    freeze_response_parameters,
    resample_and_generate,
)
from ecomopti.phase4.economic_optimizer import (
    BASELINE_RISK,
    CONTRIBUTION_AT_RISK,
    CUSTOMER_ID,
    ESTIMATED_REDUCTION,
    NET_VALUE,
    TREATMENT_COST,
    TRUE_NET_VALUE,
    TRUE_REDUCTION,
    build_economic_candidates,
    ilp_optimizer,
    risk_priority_optimizer,
)
from ecomopti.phase4.prediction_artifact import (
    create_prediction_artifact,
    frame_sha256,
    write_prediction_artifact,
)
from ecomopti.phase4.prediction_artifact import validate_prediction_artifact
from ecomopti.phase4.stage_c_v4_models import (
    EXCLUDED_FEATURES,
    MODEL_KINDS,
    dr_net_contributions,
    fit_control_risk_model,
    fit_model,
    predict_potential,
)

STAGE_C_V4_SOURCE_COMMIT = "4932d98c5e893278212055bcb767ad8bc4e893ad"
SCENARIOS = {
    "reference_infeasible": {"margin_rate": 0.30, "treatment_cost": 10.00},
    "low_cost_sensitivity": {"margin_rate": 0.30, "treatment_cost": 0.50},
    "higher_margin_sensitivity": {"margin_rate": 0.50, "treatment_cost": 0.50},
}


def _safe_probabilities(mu0: np.ndarray, mu1: np.ndarray):
    epsilon = 1e-8
    return (
        np.clip(np.asarray(mu0, dtype=float), epsilon, 1.0 - epsilon),
        np.clip(np.asarray(mu1, dtype=float), epsilon, 1.0 - epsilon),
    )


def _value_at_risk(frame: pd.DataFrame, margin_rate: float) -> np.ndarray:
    value = frame["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * margin_rate
    if not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("synthetic contribution value must be finite and non-negative")
    return value


def _truth_value(frame: pd.DataFrame, selected_ids: set[str], value_at_risk: np.ndarray, cost: float) -> float:
    ids = frame[CUSTOMER_ID].astype(str)
    mask = ids.isin(selected_ids).to_numpy()
    true_delta = frame["true_delta_p"].to_numpy(dtype=float)
    return float(np.sum((true_delta * value_at_risk - cost)[mask]))


def _selected_ids(selected: pd.DataFrame) -> set[str]:
    if selected.empty:
        return set()
    return set(selected[CUSTOMER_ID].astype(str).tolist())


def _cluster_summary(
    results: pd.DataFrame,
    metric: str,
    outer_draws: int,
    inner_repetitions: int,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    pivot = results.pivot(index="outer_draw", columns="inner_rep", values=metric)
    pivot = pivot.reindex(index=range(outer_draws), columns=range(inner_repetitions))
    values = pivot.to_numpy(dtype=float)
    if values.shape != (outer_draws, inner_repetitions) or not np.isfinite(values).all():
        raise ValueError("incomplete or non-finite multi-seed metric grid: " + metric)
    cluster_means = values.mean(axis=1)
    mean = float(cluster_means.mean())
    se = float(cluster_means.std(ddof=1) / np.sqrt(outer_draws))
    half = float(t.ppf(0.975, outer_draws - 1) * se)
    summary = {
        "mean": mean,
        "ci95_lower": mean - half,
        "ci95_upper": mean + half,
        "cluster_standard_error": se,
        "outer_dgp_draws": outer_draws,
        "inner_repetitions_per_draw": inner_repetitions,
        "inference": "95% t interval over independent outer response-function draws",
    }
    if bootstrap_replicates:
        rng = np.random.default_rng(seed)
        draws = np.empty(bootstrap_replicates, dtype=float)
        for b in range(bootstrap_replicates):
            outer_idx = rng.integers(0, outer_draws, size=outer_draws)
            sampled = []
            for outer in outer_idx:
                inner_idx = rng.integers(0, inner_repetitions, size=inner_repetitions)
                sampled.append(float(values[outer, inner_idx].mean()))
            draws[b] = float(np.mean(sampled))
        lower, upper = np.quantile(draws, [0.025, 0.975])
        summary["hierarchical_bootstrap_ci95"] = [float(lower), float(upper)]
        summary["hierarchical_bootstrap_replicates"] = int(bootstrap_replicates)
    return summary


def _make_candidate_frame(aligned_predictions: pd.DataFrame) -> pd.DataFrame:
    return build_economic_candidates(aligned_predictions)


def run_stage_d_multiseed(
    phase1_splits: dict[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    outer_draws: int = 30,
    inner_repetitions: int = 5,
    capacity_fraction: float = 0.20,
    budget_fraction: float = 0.20,
    baseline_seed: int = 85001,
    outer_seed_start: int = 82000,
    assignment_seed_start: int = 1100000,
    resample_seed_start: int = 1200000,
    bootstrap_replicates: int = 2000,
) -> dict:
    """Run multi-seed Stage D model-to-policy evaluation.

    Model choice is based only on validation DR policy value. Locked-test
    predictions are generated after model choice. Test simulator truth is
    used only to score uplift, risk, random, and oracle selections.
    """
    if set(phase1_splits) != {"train", "val", "test"}:
        raise ValueError("Phase 1 splits must contain train, val, and test")
    if outer_draws < 2 or inner_repetitions < 2:
        raise ValueError("outer_draws and inner_repetitions must both be at least 2")
    if not 0 < capacity_fraction <= 1 or not 0 < budget_fraction <= 1:
        raise ValueError("capacity_fraction and budget_fraction must be in (0, 1]")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates cannot be negative")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    representative = output / "representative_prediction_artifacts"
    representative.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        base = build_fixed_baseline_and_propensity(
            phase1_splits, output / "fixed_baseline_dgp", baseline_seed=baseline_seed
        )
        features = [column for column in base["train"].columns if column not in EXCLUDED_FEATURES]
        if not features:
            raise ValueError("no valid model features remain after leakage exclusions")
        for split_name in ("train", "val", "test"):
            if not set(features).issubset(base[split_name].columns):
                raise ValueError(split_name + " feature schema differs from train")

        source_hashes = {
            name: frame_sha256(phase1_splits[name]) for name in ("train", "val", "test")
        }
        rows = []
        lineage = []
        representative_written = False

        for outer in range(outer_draws):
            params = freeze_response_parameters(base, outer_seed_start + outer)
            for inner in range(inner_repetitions):
                seed_offset = outer * 100 + inner
                assignment_seed = assignment_seed_start + seed_offset
                resample_seed = resample_seed_start + seed_offset
                generated = resample_and_generate(
                    base, params, random_seed=assignment_seed, resample_seed=resample_seed
                )
                train = generated["train"]
                val = generated["val"]
                test = generated["test"]
                models = {
                    kind: fit_model(train, features, assignment_seed + 31, kind)
                    for kind in MODEL_KINDS
                }
                val_potential = {
                    kind: _safe_probabilities(*predict_potential(models[kind], val, features, kind))
                    for kind in MODEL_KINDS
                }
                test_potential = {
                    kind: _safe_probabilities(*predict_potential(models[kind], test, features, kind))
                    for kind in MODEL_KINDS
                }
                risk_model = fit_control_risk_model(train, features)
                risk_val = risk_model.predict_proba(val[features].to_numpy(dtype=float))[:, 1]
                risk_test = risk_model.predict_proba(test[features].to_numpy(dtype=float))[:, 1]
                random_order = np.random.default_rng(
                    np.random.SeedSequence([assignment_seed, 0, 5519])
                ).permutation(len(test))

                for scenario in SCENARIOS:
                    economics = SCENARIOS[scenario]
                    margin = float(economics["margin_rate"])
                    cost = float(economics["treatment_cost"])
                    val_value = _value_at_risk(val, margin)
                    test_value = _value_at_risk(test, margin)
                    val_budget = float(len(val) * cost * budget_fraction)
                    val_cap = int(np.floor(len(val) * capacity_fraction))
                    test_budget = float(len(test) * cost * budget_fraction)
                    test_cap = int(np.floor(len(test) * capacity_fraction))

                    validation_dr = {}
                    validation_selections = {}
                    validation_artifacts = {}
                    for kind in MODEL_KINDS:
                        mu0, mu1 = val_potential[kind]
                        raw, manifest = create_prediction_artifact(
                            val, train, mu0, mu1, val_value, cost,
                            split_role="validation",
                            model_kind=kind,
                            scenario=scenario,
                            scenario_margin_rate=margin,
                            feature_names=features,
                            model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                            dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                            selection_outcome="candidate",
                        )
                        aligned = validate_prediction_artifact(
                            raw, manifest, val, train,
                            expected_split_role="validation",
                            expected_model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                            expected_dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        )
                        candidates = _make_candidate_frame(aligned)
                        selected_val, val_metrics = ilp_optimizer(
                            candidates, budget=val_budget, max_customers=val_cap
                        )
                        if not val_metrics["optimality_proven"] or not val_metrics.get("feasible_solution_available", False):
                            raise RuntimeError("validation ILP did not prove an optimal feasible solution")
                        dr = dr_net_contributions(val, mu0, mu1, val_value, cost)
                        selected_mask = val[CUSTOMER_ID].astype(str).isin(
                            _selected_ids(selected_val)
                        ).to_numpy()
                        validation_dr[kind] = float(dr[selected_mask].sum())
                        validation_selections[kind] = {
                            "selected_count": int(len(selected_val)),
                            "predicted_net_value": float(val_metrics["objective_value"]),
                            "dr_policy_value": validation_dr[kind],
                            "solver_status": val_metrics["solver_status"],
                            "optimality_proven": bool(val_metrics["optimality_proven"]),
                        }
                        validation_artifacts[kind] = (raw, manifest)
                        lineage.append({
                            "outer_draw": outer, "inner_rep": inner, "scenario": scenario,
                            "split_role": "validation", "model_kind": kind,
                            "row_count": int(len(raw)),
                            "source_split_sha256": manifest["source_split_sha256"],
                            "customer_id_sha256": manifest["customer_id_sha256"],
                            "training_split_sha256": manifest["training_split_sha256"],
                        })

                    diagnostic_model = max(MODEL_KINDS, key=lambda kind: validation_dr[kind])
                    selected_model = (
                        diagnostic_model if validation_dr[diagnostic_model] > 0.0 else "no_action"
                    )
                    mu0_test, mu1_test = test_potential[diagnostic_model]
                    test_raw, test_manifest = create_prediction_artifact(
                        test, train, mu0_test, mu1_test, test_value, cost,
                        split_role="test",
                        model_kind=diagnostic_model,
                        scenario=scenario,
                        scenario_margin_rate=margin,
                        feature_names=features,
                        model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        selection_outcome=("selected_on_validation" if selected_model != "no_action" else "no_action_diagnostic"),
                    )
                    test_aligned = validate_prediction_artifact(
                        test_raw, test_manifest, test, train,
                        expected_split_role="test",
                        expected_model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        expected_dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                    )
                    test_candidates = _make_candidate_frame(test_aligned)
                    if selected_model == "no_action":
                        uplift_selected = test_candidates.iloc[0:0].copy()
                        uplift_predicted_value = 0.0
                        uplift_solver_status = "no_action_selected_on_validation"
                        uplift_optimality = True
                    else:
                        uplift_selected, uplift_metrics = ilp_optimizer(
                            test_candidates, budget=test_budget, max_customers=test_cap
                        )
                        if not uplift_metrics["optimality_proven"] or not uplift_metrics.get("feasible_solution_available", False):
                            raise RuntimeError("locked-test uplift ILP did not prove an optimal feasible solution")
                        uplift_predicted_value = float(uplift_metrics["objective_value"])
                        uplift_solver_status = uplift_metrics["solver_status"]
                        uplift_optimality = bool(uplift_metrics["optimality_proven"])

                    risk_raw, risk_manifest = create_prediction_artifact(
                        test, train, risk_test, risk_test, test_value, cost,
                        split_role="test",
                        model_kind="control_logistic_risk",
                        scenario=scenario,
                        scenario_margin_rate=margin,
                        feature_names=features,
                        model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        selection_outcome="risk_comparator",
                    )
                    risk_aligned = validate_prediction_artifact(
                        risk_raw, risk_manifest, test, train,
                        expected_split_role="test",
                        expected_model_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                        expected_dgp_source_commit=STAGE_C_V4_SOURCE_COMMIT,
                    )
                    risk_candidates = _make_candidate_frame(risk_aligned)
                    risk_selected, risk_metrics = risk_priority_optimizer(
                        risk_candidates, budget=test_budget, max_customers=test_cap
                    )

                    oracle_input = pd.DataFrame({
                        CUSTOMER_ID: test[CUSTOMER_ID].astype(str).to_numpy(),
                        BASELINE_RISK: test["true_p0"].to_numpy(dtype=float),
                        ESTIMATED_REDUCTION: test["true_delta_p"].to_numpy(dtype=float),
                        CONTRIBUTION_AT_RISK: test_value,
                        TREATMENT_COST: np.full(len(test), cost, dtype=float),
                    })
                    oracle_candidates = build_economic_candidates(oracle_input)
                    oracle_selected, oracle_metrics = ilp_optimizer(
                        oracle_candidates, budget=test_budget, max_customers=test_cap
                    )
                    if not oracle_metrics["optimality_proven"] or not oracle_metrics.get("feasible_solution_available", False):
                        raise RuntimeError("oracle ILP did not prove an optimal feasible solution")

                    feasible_random_count = min(
                        test_cap,
                        int(np.floor(test_budget / cost)) if cost > 0 else test_cap,
                    )
                    random_ids = set(
                        test.iloc[random_order[:feasible_random_count]][CUSTOMER_ID].astype(str)
                    )
                    uplift_ids = _selected_ids(uplift_selected)
                    risk_ids = _selected_ids(risk_selected)
                    oracle_ids = _selected_ids(oracle_selected)
                    truth_value_uplift = _truth_value(test, uplift_ids, test_value, cost)
                    truth_value_risk = _truth_value(test, risk_ids, test_value, cost)
                    truth_value_random = _truth_value(test, random_ids, test_value, cost)
                    truth_value_oracle = _truth_value(test, oracle_ids, test_value, cost)

                    dr_test = dr_net_contributions(test, mu0_test, mu1_test, test_value, cost)
                    test_ids = test[CUSTOMER_ID].astype(str)
                    dr_uplift_value = float(dr_test[test_ids.isin(uplift_ids).to_numpy()].sum())
                    dr_risk_value = float(dr_test[test_ids.isin(risk_ids).to_numpy()].sum())

                    rows.append({
                        "outer_draw": outer,
                        "inner_rep": inner,
                        "scenario": scenario,
                        "selected_model": selected_model,
                        "diagnostic_model": diagnostic_model,
                        "validation_dr_hgb": validation_dr["hgb_s"],
                        "validation_dr_interaction_logistic": validation_dr["interaction_logistic"],
                        "validation_selected_model": selected_model,
                        "uplift_selected_count": len(uplift_ids),
                        "risk_selected_count": len(risk_ids),
                        "random_selected_count": len(random_ids),
                        "oracle_selected_count": len(oracle_ids),
                        "uplift_total_cost": float(uplift_selected[TREATMENT_COST].sum()) if not uplift_selected.empty else 0.0,
                        "risk_total_cost": float(risk_selected[TREATMENT_COST].sum()) if not risk_selected.empty else 0.0,
                        "oracle_total_cost": float(oracle_selected[TREATMENT_COST].sum()) if not oracle_selected.empty else 0.0,
                        "budget": test_budget,
                        "capacity_limit": test_cap,
                        "uplift_predicted_net_value": uplift_predicted_value,
                        "uplift_true_net_value": truth_value_uplift,
                        "risk_true_net_value": truth_value_risk,
                        "random_true_net_value": truth_value_random,
                        "oracle_true_net_value": truth_value_oracle,
                        "uplift_advantage_over_risk": truth_value_uplift - truth_value_risk,
                        "uplift_advantage_over_random": truth_value_uplift - truth_value_random,
                        "oracle_incumbent_gap": truth_value_oracle - truth_value_uplift,
                        "dr_uplift_value": dr_uplift_value,
                        "dr_risk_value": dr_risk_value,
                        "dr_advantage_over_risk": dr_uplift_value - dr_risk_value,
                        "uplift_solver_status": uplift_solver_status,
                        "uplift_optimality_proven": uplift_optimality,
                        "oracle_solver_status": oracle_metrics["solver_status"],
                        "oracle_optimality_proven": bool(oracle_metrics["optimality_proven"]),
                        "oracle_is_proven_upper_bound": bool(oracle_metrics["optimality_proven"]),
                        "validation_hgb_solver_status": validation_selections["hgb_s"]["solver_status"],
                        "validation_logistic_solver_status": validation_selections["interaction_logistic"]["solver_status"],
                        "test_row_count": len(test),
                        "outer_dgp_seed": int(params.dgp_seed),
                        "assignment_seed": int(assignment_seed),
                        "resample_seed": int(resample_seed),
                    })
                    lineage.append({
                        "outer_draw": outer, "inner_rep": inner, "scenario": scenario,
                        "split_role": "test", "model_kind": diagnostic_model,
                        "row_count": int(len(test_raw)),
                        "source_split_sha256": test_manifest["source_split_sha256"],
                        "customer_id_sha256": test_manifest["customer_id_sha256"],
                        "training_split_sha256": test_manifest["training_split_sha256"],
                    })
                    lineage.append({
                        "outer_draw": outer, "inner_rep": inner, "scenario": scenario,
                        "split_role": "test", "model_kind": "control_logistic_risk",
                        "row_count": int(len(risk_raw)),
                        "source_split_sha256": risk_manifest["source_split_sha256"],
                        "customer_id_sha256": risk_manifest["customer_id_sha256"],
                        "training_split_sha256": risk_manifest["training_split_sha256"],
                    })

                    if not representative_written and outer == 0 and inner == 0 and scenario == "low_cost_sensitivity":
                        for kind, (raw, manifest) in validation_artifacts.items():
                            write_prediction_artifact(
                                raw, manifest,
                                representative / ("validation_" + kind + ".csv"),
                                representative / ("validation_" + kind + ".json"),
                            )
                        write_prediction_artifact(
                            test_raw, test_manifest,
                            representative / "test_uplift_diagnostic.csv",
                            representative / "test_uplift_diagnostic.json",
                        )
                        write_prediction_artifact(
                            risk_raw, risk_manifest,
                            representative / "test_control_risk.csv",
                            representative / "test_control_risk.json",
                        )
                        truth = pd.DataFrame({
                            CUSTOMER_ID: test[CUSTOMER_ID].astype(str),
                            "true_baseline_churn_probability": test["true_p0"],
                            "true_absolute_churn_reduction": test["true_delta_p"],
                            "true_incremental_net_value": test["true_delta_p"] * test_value - cost,
                        })
                        truth.to_csv(representative / "test_truth_evaluation_only.csv", index=False)
                        representative_written = True

        results = pd.DataFrame(rows)
        expected_rows = outer_draws * inner_repetitions * len(SCENARIOS)
        if len(results) != expected_rows or results.duplicated(
            ["outer_draw", "inner_rep", "scenario"]
        ).any():
            raise RuntimeError("Stage D multi-seed result grid is incomplete or duplicated")
        results.to_csv(output / "policy_repetition_metrics.csv", index=False)
        pd.DataFrame(lineage).to_csv(output / "prediction_lineage.csv", index=False)

        metrics = (
            "uplift_true_net_value", "risk_true_net_value", "random_true_net_value",
            "oracle_true_net_value", "uplift_advantage_over_risk",
            "uplift_advantage_over_random", "oracle_incumbent_gap", "dr_uplift_value",
            "dr_risk_value", "dr_advantage_over_risk",
        )
        summary = {}
        for scenario_index, scenario in enumerate(SCENARIOS):
            scenario_rows = results.loc[results["scenario"] == scenario]
            scenario_metrics = {}
            for metric_index, metric in enumerate(metrics):
                scenario_metrics[metric] = _cluster_summary(
                    scenario_rows,
                    metric,
                    outer_draws,
                    inner_repetitions,
                    bootstrap_replicates,
                    seed=99000 + scenario_index * 100 + metric_index,
                )
            summary[scenario] = {
                "economics": SCENARIOS[scenario],
                "metrics": scenario_metrics,
                "model_selection_frequency": {
                    kind: float((scenario_rows["selected_model"] == kind).mean())
                    for kind in (*MODEL_KINDS, "no_action")
                },
                "mean_selected_count": {
                    "uplift": float(scenario_rows["uplift_selected_count"].mean()),
                    "risk": float(scenario_rows["risk_selected_count"].mean()),
                    "random": float(scenario_rows["random_selected_count"].mean()),
                    "oracle": float(scenario_rows["oracle_selected_count"].mean()),
                },
                "solver_optimality_frequency": {
                    "uplift": float(scenario_rows["uplift_optimality_proven"].mean()),
                    "oracle": float(scenario_rows["oracle_optimality_proven"].mean()),
                },
            }

        decision = {
            "status": "EXPLORATORY_MULTI_SEED_EVALUATION_NO_FORMAL_GO_GATE",
            "outer_dgp_draws": outer_draws,
            "inner_repetitions_per_draw": inner_repetitions,
            "complete_pipeline_repetitions": outer_draws * inner_repetitions,
            "scenario_evaluations": expected_rows,
            "capacity_fraction_maximum": capacity_fraction,
            "budget_fraction_of_full_synthetic_treatment_spend": budget_fraction,
            "model_selection_uses_validation_only": True,
            "locked_test_used_for_model_or_policy_selection": False,
            "simulator_truth_used_for_uplift_or_risk_selection": False,
            "oracle_uses_simulator_truth_for_evaluation_only": True,
            "all_validation_and_test_ilps_require_proven_optimality": True,
            "prediction_artifacts_exclude_simulator_truth": True,
            "risk_baseline_uses_train_control_only_model": True,
            "random_baseline_uses_common_random_numbers_across_scenarios": True,
            "all_economic_values_are_synthetic": True,
            "business_claim": "No real-world retention impact, revenue, contribution margin, profit, or ROI claim is supported.",
            "stage_d_business_decision_authorized": False,
        }
        manifest = {
            "protocol": "Stage D multi-seed economic policy evaluation",
            "protocol_version": "1.0",
            "source_stage_c_v4_commit": STAGE_C_V4_SOURCE_COMMIT,
            "outer_dgp_draws": outer_draws,
            "inner_repetitions_per_draw": inner_repetitions,
            "capacity_fraction": capacity_fraction,
            "budget_fraction": budget_fraction,
            "baseline_seed": baseline_seed,
            "outer_seed_start": outer_seed_start,
            "assignment_seed_start": assignment_seed_start,
            "resample_seed_start": resample_seed_start,
            "bootstrap_replicates": bootstrap_replicates,
            "phase1_split_sha256": source_hashes,
            "fixed_baseline_split_sha256": {
                name: frame_sha256(base[name]) for name in ("train", "val", "test")
            },
            "model_candidates": list(MODEL_KINDS),
            "model_specification": {
                "hgb_s": "HistGradientBoostingRegressor(learning_rate=.06,max_iter=100,max_leaf_nodes=7,l2_regularization=1.0)",
                "interaction_logistic": "LogisticRegression(C=.5,max_iter=2000,solver=lbfgs) with treatment-feature interactions",
            },
            "model_selection": "highest validation DR-estimated value of validation ILP-selected policy; no-action if best value is not positive",
            "risk_comparator": "LogisticRegression(C=1.0) fitted only on observed training controls; ranks predicted untreated risk times contribution value divided by treatment cost",
            "economic_scenarios": SCENARIOS,
            "primary_evaluation": "locked-test simulator-truth incremental net value",
            "secondary_evaluation": "locked-test doubly robust policy-value diagnostic",
            "prediction_artifact_contract": {
                "artifact_type": "ecomopti_stage_d_customer_predictions",
                "schema_version": "1.0",
                "truth_separated": True,
                "exact_customer_id_lineage": True,
                "train_validation_test_roles": True,
            },
            "limitations": [
                "conditional on the fixed Phase 1 split population and fixed baseline-risk/propensity realization",
                "synthetic DGP and economic assumptions; not real-world campaign evidence",
                "Stage C v4 aggregate confirmation artifacts did not contain row-level model predictions; this Stage D branch generates a separate, explicitly versioned prediction pipeline",
                "the evaluation has no formal Stage D GO threshold and does not authorize a business retention decision",
            ],
        }
        (output / "summary.json").write_text(
            json.dumps({"manifest": manifest, "decision": decision, "scenarios": summary}, indent=2),
            encoding="utf-8",
        )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (output / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
        outer_summary = results.groupby(["scenario", "outer_draw"])[
            ["uplift_true_net_value", "risk_true_net_value", "random_true_net_value",
             "oracle_true_net_value", "uplift_advantage_over_risk"]
        ].mean().reset_index()
        outer_summary.to_csv(output / "outer_draw_summary.csv", index=False)
        return {"manifest": manifest, "decision": decision, "scenarios": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-draws", type=int, default=30)
    parser.add_argument("--inner-repetitions", type=int, default=5)
    parser.add_argument("--capacity-fraction", type=float, default=0.20)
    parser.add_argument("--budget-fraction", type=float, default=0.20)
    parser.add_argument("--baseline-seed", type=int, default=85001)
    parser.add_argument("--outer-seed-start", type=int, default=82000)
    parser.add_argument("--assignment-seed-start", type=int, default=1100000)
    parser.add_argument("--resample-seed-start", type=int, default=1200000)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase4/stage-d/multiseed"))
    args = parser.parse_args()
    phase1_splits = {
        name: pd.read_csv(Path("data/splits") / (name + ".csv"))
        for name in ("train", "val", "test")
    }
    result = run_stage_d_multiseed(
        phase1_splits,
        args.output,
        outer_draws=args.outer_draws,
        inner_repetitions=args.inner_repetitions,
        capacity_fraction=args.capacity_fraction,
        budget_fraction=args.budget_fraction,
        baseline_seed=args.baseline_seed,
        outer_seed_start=args.outer_seed_start,
        assignment_seed_start=args.assignment_seed_start,
        resample_seed_start=args.resample_seed_start,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(result["decision"], indent=2))
    print(json.dumps(result["scenarios"], indent=2))


if __name__ == "__main__":
    main()
