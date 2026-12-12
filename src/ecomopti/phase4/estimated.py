"""Phase 4 execution path for estimated Phase 3 inputs.

This is intentionally separate from the known-synthetic-truth engine path.
The ILP optimum is conditional on supplied estimates and is never an oracle.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecomopti.phase1.config import SPLITS_DIR
from ecomopti.phase4.economics import (
    CUSTOMER_ID, BASE_CHURN, TREATED_CHURN, MONTHLY_CHARGES, TREATMENT_COST,
    merge_economic_inputs, compute_synthetic_economics, EconomicContractError,
)
from ecomopti.phase4.engine import (
    Phase4Error, greedy_optimize, ilp_optimize, risk_only_baseline,
    evaluate_random_baseline,
)
from .phase3_adapter import (
    ARTIFACT_TYPE, ESTIMAND, EVIDENCE_STATUS, HORIZON_MONTHS,
)


def load_estimated_economic_population(
    prediction_artifact: str,
    split: str,
    margin_rate: float,
    base_customers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load and strictly validate a mixed-evidence Phase 3 artifact by customer ID."""
    if split not in {"train", "val", "test"}:
        raise Phase4Error("split must be train, val, or test")
    path = Path(prediction_artifact)
    if not path.is_file():
        raise Phase4Error("prediction artifact does not exist: {}".format(path))
    try:
        predictions = pd.read_csv(path)
    except Exception as exc:
        raise Phase4Error("could not read estimated prediction artifact: {}".format(exc))

    required = [
        CUSTOMER_ID, BASE_CHURN, TREATED_CHURN, "estimated_tau", TREATMENT_COST,
        "artifact_type", "estimand", "horizon_months", "split", "source_commit",
        "model_name", "model_version", "evidence_status",
    ]
    missing = [field for field in required if field not in predictions.columns]
    if missing:
        raise Phase4Error("estimated artifact missing required fields: {}".format(missing))
    if predictions.empty:
        raise Phase4Error("estimated artifact is empty")

    expected = {
        "artifact_type": ARTIFACT_TYPE,
        "estimand": ESTIMAND,
        "horizon_months": HORIZON_MONTHS,
        "split": split,
        "evidence_status": EVIDENCE_STATUS,
    }
    for field, value in expected.items():
        values = predictions[field].dropna().unique().tolist()
        if values != [value]:
            raise Phase4Error(
                "estimated artifact {} must contain only {!r}; found {!r}".format(
                    field, value, values
                )
            )
    for field in ("source_commit", "model_name", "model_version"):
        values = predictions[field].dropna().astype(str).unique().tolist()
        if len(values) != 1 or not values[0].strip():
            raise Phase4Error("estimated artifact must identify exactly one {}".format(field))
    for field in required:
        if predictions[field].isna().any():
            raise Phase4Error("estimated artifact field {} contains missing values".format(field))

    p0 = pd.to_numeric(predictions[BASE_CHURN], errors="coerce").to_numpy(dtype=float)
    p1 = pd.to_numeric(predictions[TREATED_CHURN], errors="coerce").to_numpy(dtype=float)
    tau = pd.to_numeric(predictions["estimated_tau"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p0).all() or not np.isfinite(p1).all() or not np.isfinite(tau).all():
        raise Phase4Error("estimated probabilities and effects must be finite")
    if ((p0 < 0.0) | (p0 > 1.0) | (p1 < 0.0) | (p1 > 1.0)).any():
        raise Phase4Error("estimated artifact probabilities must be within [0, 1]")
    if not np.allclose(p1, p0 + tau, rtol=0.0, atol=1e-10):
        raise Phase4Error("treated_churn_probability must equal base_churn_probability + estimated_tau")

    if base_customers is None:
        split_path = SPLITS_DIR / "{}.csv".format(split)
        if not split_path.is_file():
            raise Phase4Error("Phase 1 split not found: {}".format(split_path))
        base = pd.read_csv(split_path, usecols=[CUSTOMER_ID, MONTHLY_CHARGES])
    else:
        if not isinstance(base_customers, pd.DataFrame):
            raise Phase4Error("base_customers must be a pandas DataFrame")
        required_base = {CUSTOMER_ID, MONTHLY_CHARGES}
        missing_base = required_base - set(base_customers.columns)
        if missing_base:
            raise Phase4Error(
                "base_customers missing required fields: {}".format(sorted(missing_base))
            )
        base = base_customers[[CUSTOMER_ID, MONTHLY_CHARGES]].copy()
    try:
        merged = merge_economic_inputs(base, predictions)
        population = compute_synthetic_economics(merged, margin_rate=margin_rate)
    except EconomicContractError as exc:
        raise Phase4Error(str(exc))

    population.attrs["source_commit"] = str(predictions["source_commit"].iloc[0])
    population.attrs["model_name"] = str(predictions["model_name"].iloc[0])
    population.attrs["model_version"] = str(predictions["model_version"].iloc[0])
    population.attrs["evidence_status"] = EVIDENCE_STATUS
    population.attrs["input_artifact_type"] = ARTIFACT_TYPE
    population.attrs["prediction_artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return population


def run_estimated_phase4(
    prediction_artifact: str,
    split: str,
    budget: float,
    margin_rate: float,
    max_customers=None,
    random_repetitions: int = 200,
    random_seed: int = 42,
    ilp_time_limit: int = 60,
    report_dir=None,
    selection_dir=None,
    base_customers: pd.DataFrame | None = None,
) -> dict:
    """Optimize estimated values and report the ILP optimum conditional on estimates."""
    population = load_estimated_economic_population(
        prediction_artifact, split, margin_rate, base_customers=base_customers
    )
    risk_selected, risk_metrics = risk_only_baseline(population, budget, max_customers)
    greedy_selected, greedy_metrics = greedy_optimize(population, budget, max_customers)
    ilp_selected, ilp_metrics = ilp_optimize(
        population, budget, max_customers, ilp_time_limit
    )
    ilp_metrics["method"] = "estimated_input_ilp_optimum"
    random_metrics = evaluate_random_baseline(
        population, budget, random_repetitions, random_seed, max_customers
    )
    no_action_metrics = {
        "method": "no_action",
        "selected_count": 0,
        "total_cost": 0.0,
        "budget": float(budget),
        "budget_feasible": True,
        "gross_expected_retained_contribution": 0.0,
        "expected_net_value": 0.0,
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
    }

    selections = Path(selection_dir) if selection_dir is not None else Path("data/phase4_estimated")
    reports = Path(report_dir) if report_dir is not None else Path("reports/phase4_estimated")
    selections.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    paths = {
        "risk_only": selections / "selected_{}_risk_only.csv".format(split),
        "greedy_approximation": selections / "selected_{}_greedy.csv".format(split),
        "estimated_input_ilp_optimum": selections / "selected_{}_estimated_input_ilp_optimum.csv".format(split),
    }
    risk_selected.to_csv(paths["risk_only"], index=False)
    greedy_selected.to_csv(paths["greedy_approximation"], index=False)
    ilp_selected.to_csv(paths["estimated_input_ilp_optimum"], index=False)

    artifact_path = Path(prediction_artifact)
    report = {
        "phase": "4",
        "status": "ESTIMATED_INPUT_ENGINEERING_SIMULATION_COMPLETE",
        "split": split,
        "input_artifact": str(artifact_path.resolve()),
        "input_artifact_type": ARTIFACT_TYPE,
        "evidence_status": EVIDENCE_STATUS,
        "source_commit": population.attrs["source_commit"],
        "model_name": population.attrs["model_name"],
        "model_version": population.attrs["model_version"],
        "prediction_artifact_sha256": population.attrs["prediction_artifact_sha256"],
        "margin_rate_assumption": float(margin_rate),
        "horizon_months": HORIZON_MONTHS,
        "budget": float(budget),
        "candidate_count": int(len(population)),
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
        "oracle_available": False,
        "optimization_interpretation": (
            "The ILP is exact conditional on estimated inputs; it is not a synthetic-truth oracle."
        ),
        "economics": {
            "equations": {
                "tau": "E[Y(1)-Y(0)|X]; negative means churn reduction",
                "treated_probability": "p1_hat = p0_known_synthetic + tau_hat",
                "delta_p": "p0 - p1_hat = -tau_hat",
                "contribution_at_risk": "MonthlyCharges * 6 * margin_rate",
                "gross": "(p0 - p1_hat) * contribution_at_risk",
                "net": "gross - treatment_cost",
            },
            "baseline_evidence": "known synthetic p0",
            "treatment_effect_evidence": "estimated Phase 3 tau",
            "signed_effects_preserved": True,
            "cost_subtracted_once": True,
        },
        "no_action_baseline": no_action_metrics,
        "risk_only_baseline": risk_metrics,
        "greedy_approximation": greedy_metrics,
        "estimated_input_ilp_optimum": ilp_metrics,
        "random_baseline": random_metrics,
        "artifacts": {key: str(value) for key, value in paths.items()},
    }
    report_path = reports / "economic_optimization_estimated_{}.json".format(split)
    report["artifacts"]["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
