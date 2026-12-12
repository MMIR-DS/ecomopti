"""Versioned Phase 5 API routes for analytics and two separate simulations.

All routes are loopback-only through the parent FastAPI application. Jobs are
single-process/in-memory; responses contain aggregate metrics, never selections.
"""
from __future__ import annotations

import hashlib
import joblib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ecomopti.phase1.config import SPLITS_DIR
from ecomopti.phase4 import engine
from ecomopti.phase4.economics import (
    CUSTOMER_ID,
    TREATMENT_COST,
    compute_synthetic_economics,
    summarize_synthetic_eligibility,
)
from ecomopti.phase5.job_coordinator import GLOBAL_JOB_COORDINATOR

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLASSIFICATION_DIR = PROJECT_ROOT / "artifacts" / "phase2" / "classification"
PREDICTIONS_DIR = CLASSIFICATION_DIR / "artifacts"
METRICS_PATH = CLASSIFICATION_DIR / "models" / "churn_classification_metrics.json"
PHASE4_DEFAULT = PROJECT_ROOT / "artifacts" / "phase4" / "known_synthetic_truth_val.csv"
MAX_JOBS = 100
_jobs: Dict[str, Dict] = {}
_lock = threading.Lock()
_active = 0


class CostSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    default_intervention_cost: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)
    cost_overrides: Dict[str, float] = Field(default_factory=dict)


class RiskPriorityRequest(CostSchedule):
    split: str = Field(default="val", pattern="^val$")
    budget: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    max_customers: Optional[StrictInt] = Field(default=None, ge=0, le=100_000)


class SyntheticBenefitRequest(CostSchedule):
    split: str = Field(default="val", pattern="^val$")
    budget: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    margin_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_customers: Optional[StrictInt] = Field(default=None, ge=0, le=100_000)


class BudgetSensitivityRequest(CostSchedule):
    mode: str = Field(pattern="^(risk_priority|synthetic_benefit)$")
    budget_min: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    budget_max: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    budget_points: StrictInt = Field(default=7, ge=3, le=11)
    margin_rate: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    max_customers: Optional[StrictInt] = Field(default=None, ge=0, le=100_000)


def _load_classifier(split: str):
    if split != "val":
        raise HTTPException(status_code=422, detail="Only the predeclared validation cohort is enabled.")
    prediction_path = PREDICTIONS_DIR / "churn_predictions_val.csv"
    split_path = SPLITS_DIR / "val.csv"
    model_path = CLASSIFICATION_DIR / "models" / "churn_classifier.pkl"
    if not METRICS_PATH.is_file() or not prediction_path.is_file() or not split_path.is_file() or not model_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Phase 2 classifier, validation split, or provenance artifacts are missing; rerun Phase 2 classification.",
        )
    try:
        metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        frame = pd.read_csv(prediction_path)
        validation = pd.read_csv(split_path)
        model = joblib.load(model_path)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Phase 2 classifier artifacts could not be read.") from exc

    required = {"customerID", "observed_churn", "snapshot_churn_probability", "split", "model"}
    if not required.issubset(frame.columns) or frame.empty:
        raise HTTPException(status_code=503, detail="Phase 2 prediction artifact has an invalid schema.")
    if not {"customerID", "E"}.issubset(validation.columns) or validation.empty:
        raise HTTPException(status_code=503, detail="Phase 1 validation cohort has an invalid schema.")
    if frame["customerID"].isna().any() or frame["customerID"].astype(str).duplicated().any():
        raise HTTPException(status_code=503, detail="Phase 2 prediction IDs must be unique and non-null.")
    if validation["customerID"].isna().any() or validation["customerID"].astype(str).duplicated().any():
        raise HTTPException(status_code=503, detail="Phase 1 validation IDs must be unique and non-null.")
    if not frame["split"].eq("val").all() or not frame["model"].eq(metadata.get("selected_model")).all():
        raise HTTPException(status_code=503, detail="Phase 2 prediction provenance does not match its metrics.")

    provenance = metadata.get("artifact_provenance")
    phase1_manifest_path = PROJECT_ROOT / "artifacts" / "phase1" / "manifest.json"
    if not phase1_manifest_path.is_file():
        raise HTTPException(status_code=503, detail="Phase 1 manifest is missing; regenerate the validated cohort.")
    try:
        phase1_manifest = json.loads(phase1_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Phase 1 manifest cannot be read.") from exc
    split_record = phase1_manifest.get("split_artifacts", {}).get("val", {})
    split_file_digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if (
        split_record.get("rows") != len(validation)
        or split_record.get("sha256") != split_file_digest
    ):
        raise HTTPException(status_code=503, detail="Phase 1 validation split is stale or does not match its manifest.")
    provenance_fields = {
        "phase1_manifest_sha256": hashlib.sha256(phase1_manifest_path.read_bytes()).hexdigest(),
        "validation_split_sha256": hashlib.sha256(
            validation.to_csv(index=False, lineterminator="\n").encode("utf-8")
        ).hexdigest(),
        "validation_prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "selected_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    feature_columns = metadata.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns or not all(
        isinstance(name, str) for name in feature_columns
    ):
        raise HTTPException(status_code=503, detail="Phase 2 feature schema metadata is missing.")
    expected_features = [
        name for name in validation.columns
        if name not in {"E", "T", "customerID", "Churn"}
    ]
    if feature_columns != expected_features:
        raise HTTPException(status_code=503, detail="Phase 2 feature schema does not match the validation cohort.")
    provenance_fields["feature_schema_sha256"] = hashlib.sha256(
        json.dumps(feature_columns, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    validation_ids = validation["customerID"].astype(str).tolist()
    provenance_fields["validation_customer_ids_sha256"] = hashlib.sha256(
        "\n".join(validation_ids).encode("utf-8")
    ).hexdigest()
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != value for key, value in provenance_fields.items()
    ):
        raise HTTPException(status_code=503, detail="Phase 2 artifact digest or lineage validation failed.")

    expected_rows = metadata.get("data_splits", {}).get("val", {}).get("rows")
    if expected_rows != len(validation) or len(frame) != len(validation):
        raise HTTPException(status_code=503, detail="Phase 2 prediction cohort is truncated or stale.")
    frame = frame.copy()
    frame["customerID"] = frame["customerID"].astype(str)
    if set(frame["customerID"]) != set(validation_ids):
        raise HTTPException(status_code=503, detail="Phase 2 prediction IDs do not exactly match the validation cohort.")
    frame = frame.set_index("customerID", drop=False).loc[validation_ids].reset_index(drop=True)
    expected_observed = validation.set_index(validation["customerID"].astype(str)).loc[
        validation_ids, "E"
    ].to_numpy(dtype=int)
    if not np.array_equal(
        pd.to_numeric(frame["observed_churn"], errors="coerce").to_numpy(dtype=float),
        expected_observed.astype(float),
    ):
        raise HTTPException(status_code=503, detail="Phase 2 observed outcomes do not match the validation cohort.")

    scores = pd.to_numeric(frame["snapshot_churn_probability"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise HTTPException(status_code=503, detail="Phase 2 scores must be finite probabilities in [0, 1].")
    try:
        X = validation.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
        classes = np.asarray(model.classes_)
        positive = np.flatnonzero(classes == 1)
        if len(positive) != 1:
            raise ValueError("classifier must expose exactly one positive class")
        recomputed = np.asarray(model.predict_proba(X)[:, int(positive[0])], dtype=float)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Phase 2 classifier cannot reproduce its prediction artifact.") from exc
    if len(recomputed) != len(scores) or not np.isfinite(recomputed).all() or not np.allclose(
        scores, recomputed, rtol=0.0, atol=1e-10
    ):
        raise HTTPException(status_code=503, detail="Phase 2 prediction scores do not match the saved classifier.")
    frame["snapshot_churn_probability"] = scores
    return frame, metadata, prediction_path


def _resolve_costs(ids, schedule: CostSchedule):
    candidate_ids = set(ids)
    overrides = schedule.cost_overrides or {}
    if any(not isinstance(key, str) or not key.strip() for key in overrides):
        raise HTTPException(status_code=422, detail="Cost override IDs must be non-empty strings.")
    unknown = sorted(set(overrides) - candidate_ids)
    if unknown:
        raise HTTPException(status_code=422, detail="Cost overrides contain IDs outside the selected cohort.")
    values = []
    for customer_id in ids:
        raw = overrides.get(customer_id, schedule.default_intervention_cost)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="All intervention costs must be finite nonnegative numbers.")
        if not np.isfinite(value) or value < 0:
            raise HTTPException(status_code=422, detail="All intervention costs must be finite nonnegative numbers.")
        values.append(value)
    return np.asarray(values, dtype=float)


def _new_job(mode: str, request_data: dict):
    global _active
    with _lock:
        if _active >= 1:
            raise HTTPException(status_code=429, detail="The local demo is already running a simulation.")
        terminal = [(key, value.get("order", 0)) for key, value in _jobs.items()
                    if value.get("status") in {"completed", "failed"}]
        terminal.sort(key=lambda item: item[1])
        while len(_jobs) >= MAX_JOBS and terminal:
            _jobs.pop(terminal.pop(0)[0], None)
        job_id = uuid.uuid4().hex
        if not GLOBAL_JOB_COORDINATOR.acquire(job_id, "v1"):
            raise HTTPException(status_code=429, detail="The local demo already has an active simulation.")
        _jobs[job_id] = {
            "job_id": job_id, "mode": mode, "status": "queued",
            "decision_grade": False, "phase3_policy_status": "NO_GO",
            "schema_version": "ecomopti.phase5.job.v1",
        }
        _active += 1
    return job_id


def _finish_job(job_id: str, function, request_data: dict):
    global _active
    with _lock:
        if job_id not in _jobs:
            _active = max(0, _active - 1)
            GLOBAL_JOB_COORDINATOR.release(job_id)
            return
        _jobs[job_id]["status"] = "running"
    try:
        result = function(request_data)
        report_dir = PROJECT_ROOT / "reports" / "phase5" / "jobs"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "{}.json".format(job_id)
        report = {
            "schema_version": "ecomopti.phase5.run_report.v1",
            "job_id": job_id,
            "mode": _jobs[job_id]["mode"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "request_assumptions": request_data,
            "result": result,
            "decision_grade": False,
            "phase3_policy_status": "NO_GO",
        }
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        relative_report_path = str(report_path.relative_to(PROJECT_ROOT))
        result["report_path"] = relative_report_path
        with _lock:
            if job_id in _jobs:
                _jobs[job_id].update(
                    status="completed", result=result, report_path=relative_report_path
                )
    except HTTPException as exc:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id].update(status="failed", error=str(exc.detail)[:1000])
    except Exception as exc:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id].update(status="failed", error=str(exc)[:1000])
    finally:
        with _lock:
            _active = max(0, _active - 1)
        GLOBAL_JOB_COORDINATOR.release(job_id)




def _schedule_job(job_id: str, background_tasks: BackgroundTasks, function, request_data: dict):
    try:
        background_tasks.add_task(_finish_job, job_id, function, request_data)
    except Exception:
        global _active
        with _lock:
            _jobs.pop(job_id, None)
            _active = max(0, _active - 1)
        GLOBAL_JOB_COORDINATOR.release(job_id)
        raise

def _risk_priority_result(data: dict):
    frame, metadata, path = _load_classifier(data["split"])
    costs = _resolve_costs(frame["customerID"].tolist(), CostSchedule(
        default_intervention_cost=data["default_intervention_cost"],
        cost_overrides=data.get("cost_overrides", {}),
    ))
    scores = frame["snapshot_churn_probability"].to_numpy(dtype=float)
    budget = float(data["budget"])
    capacity = data.get("max_customers")
    try:
        import pulp
    except ImportError as exc:
        raise RuntimeError("PuLP is required for exact risk-priority allocation.") from exc

    problem = pulp.LpProblem("EcomOpti_Risk_Priority", pulp.LpMaximize)
    variables = [pulp.LpVariable("select_{}".format(i), cat="Binary") for i in range(len(frame))]
    problem += pulp.lpSum(float(scores[i]) * variables[i] for i in range(len(frame)))
    problem += pulp.lpSum(float(costs[i]) * variables[i] for i in range(len(frame))) <= budget
    if capacity is not None:
        problem += pulp.lpSum(variables) <= capacity
    status_code = problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60, gapRel=0.0))
    status = pulp.LpStatus.get(status_code, "Unknown")
    solution_code = getattr(problem, "sol_status", None)
    proven = status == "Optimal" and solution_code == getattr(pulp, "LpSolutionOptimal", object())
    if not proven:
        raise RuntimeError("Risk-priority ILP did not prove optimality; no approximate result was substituted.")
    selected = [i for i, variable in enumerate(variables)
                if pulp.value(variable) is not None and pulp.value(variable) > 0.5]
    selected_cost = float(costs[selected].sum()) if selected else 0.0
    score_mass = float(scores[selected].sum()) if selected else 0.0
    total_mass = float(scores.sum())
    return {
        "schema_version": "ecomopti.phase5.risk_priority_result.v1",
        "mode": "risk_priority",
        "split": "val",
        "source_commit": metadata.get("source_commit", "unknown"),
        "model_version": metadata.get("schema_version"),
        "model": metadata.get("selected_model"),
        "evidence_class": "estimated_from_observed_snapshot",
        "target": "current_snapshot_Churn_label",
        "objective": "maximize selected snapshot churn-classification score mass under budget and capacity",
        "candidate_count": int(len(frame)),
        "no_action_baseline": {
            "selected_count": 0,
            "budget_used": 0.0,
            "snapshot_score_mass": 0.0,
            "evidence_class": "no_action_comparator",
        },
        "selected_count": int(len(selected)),
        "budget": budget,
        "budget_used": selected_cost,
        "budget_remaining": max(0.0, budget - selected_cost),
        "budget_utilization": selected_cost / budget,
        "total_snapshot_score_mass": total_mass,
        "selected_snapshot_score_mass": score_mass,
        "snapshot_score_mass_coverage": score_mass / total_mass if total_mass else 0.0,
        "average_selected_snapshot_score": float(scores[selected].mean()) if selected else 0.0,
        "mean_random_feasible_score_mass": _random_score_baseline(scores, costs, budget, capacity),
        "solver_status": status,
        "optimality_proven": True,
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "limitations": [
            "Scores classify the current cross-sectional Telco snapshot; they are not prospective churn forecasts.",
            "Risk priority is not treatment benefit and does not estimate saved churn, incremental value, or ROI.",
            "This is a local portfolio simulation, not a customer targeting or CRM export service.",
        ],
        "prediction_artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cost_override_count": int(len(data.get("cost_overrides", {}))),
    }


def _random_score_baseline(scores, costs, budget, capacity, repetitions=200, seed=42):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        spent = value = 0.0
        count = 0
        for index in rng.permutation(len(scores)):
            if capacity is not None and count >= capacity:
                break
            if spent + costs[index] <= budget + 1e-8:
                spent += float(costs[index])
                value += float(scores[index])
                count += 1
        values.append(value)
    return float(np.mean(values))


def _synthetic_benefit_result(data: dict):
    artifact_value = os.getenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", str(PHASE4_DEFAULT))
    artifact = Path(artifact_value)
    if not artifact.is_absolute():
        artifact = PROJECT_ROOT / artifact
    try:
        resolved = artifact.resolve(strict=True)
        resolved.relative_to(PROJECT_ROOT.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise RuntimeError("A valid Phase 4 known-synthetic-truth artifact inside the repository is required.") from exc
    population = engine.load_economic_population(str(resolved), "val", float(data["margin_rate"]))
    ids = population[CUSTOMER_ID].astype(str).tolist()
    costs = _resolve_costs(ids, CostSchedule(
        default_intervention_cost=data["default_intervention_cost"],
        cost_overrides=data.get("cost_overrides", {}),
    ))
    population[TREATMENT_COST] = costs
    population = compute_synthetic_economics(population, margin_rate=float(data["margin_rate"]))
    eligibility_summary = summarize_synthetic_eligibility(population)
    budget = float(data["budget"])
    capacity = data.get("max_customers")
    _, risk_metrics = engine.risk_only_baseline(population, budget, capacity)
    _, greedy_metrics = engine.greedy_optimize(population, budget, capacity)
    _, oracle_metrics = engine.ilp_optimize(population, budget, capacity)
    oracle_metrics["method"] = "synthetic_oracle_upper_bound"
    random_metrics = engine.evaluate_random_baseline(population, budget, repetitions=200, seed=42,
                                                      max_customers=capacity)
    return {
        "schema_version": "ecomopti.phase5.synthetic_benefit_result.v1",
        "mode": "synthetic_benefit",
        "split": "val",
        "source_commit": population.attrs.get("source_commit", "unknown"),
        "artifact_digest": population.attrs.get("prediction_artifact_sha256"),
        "artifact_type": "synthetic_six_month_p0_p1",
        "evidence_class": "synthetic_truth_and_user_assumptions",
        "horizon_months": 6,
        "budget": budget,
        "margin_rate_assumption": float(data["margin_rate"]),
        "candidate_count": int(len(population)),
        "eligibility_summary": eligibility_summary,
        "synthetic_truth_risk_only_baseline": risk_metrics,
        "greedy_approximation": greedy_metrics,
        "oracle_upper_bound": oracle_metrics,
        "random_baseline": random_metrics,
        "cost_override_count": int(len(data.get("cost_overrides", {}))),
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "limitations": [
            "All p0/p1 values are known synthetic truth, not observed intervention outcomes.",
            "Margin rate and intervention costs are user assumptions.",
            "The oracle is an upper-bound diagnostic using known synthetic truth, not a deployable policy.",
            "No output establishes real campaign effectiveness, profit, or ROI.",
        ],
    }


def _budget_sensitivity_result(data: dict):
    """Evaluate a fixed scenario over a bounded budget grid; return aggregates only."""
    budget_min = float(data["budget_min"])
    budget_max = float(data["budget_max"])
    if budget_max <= budget_min:
        raise HTTPException(status_code=422, detail="budget_max must be greater than budget_min.")
    budgets = np.linspace(budget_min, budget_max, int(data["budget_points"]))

    if data["mode"] == "risk_priority":
        frame, metadata, path = _load_classifier("val")
        costs = _resolve_costs(frame["customerID"].tolist(), CostSchedule(
            default_intervention_cost=data["default_intervention_cost"],
            cost_overrides=data.get("cost_overrides", {}),
        ))
        scores = frame["snapshot_churn_probability"].to_numpy(dtype=float)
        try:
            import pulp
        except ImportError as exc:
            raise RuntimeError("PuLP is required for exact risk-priority budget sensitivity.") from exc

        points = []
        for budget in budgets:
            problem = pulp.LpProblem("EcomOpti_Risk_Sensitivity", pulp.LpMaximize)
            variables = [pulp.LpVariable("select_{}".format(i), cat="Binary")
                         for i in range(len(frame))]
            problem += pulp.lpSum(float(scores[i]) * variables[i] for i in range(len(frame)))
            problem += pulp.lpSum(float(costs[i]) * variables[i] for i in range(len(frame))) <= float(budget)
            if data.get("max_customers") is not None:
                problem += pulp.lpSum(variables) <= int(data["max_customers"])
            status_code = problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60, gapRel=0.0))
            status = pulp.LpStatus.get(status_code, "Unknown")
            solution_code = getattr(problem, "sol_status", None)
            proven = status == "Optimal" and solution_code == getattr(pulp, "LpSolutionOptimal", object())
            if not proven:
                raise RuntimeError("Risk-priority sensitivity did not prove optimality at budget {}.".format(budget))
            selected = [i for i, variable in enumerate(variables)
                        if pulp.value(variable) is not None and pulp.value(variable) > 0.5]
            used = float(costs[selected].sum()) if selected else 0.0
            mass = float(scores[selected].sum()) if selected else 0.0
            total_mass = float(scores.sum())
            points.append({
                "budget": float(budget),
                "budget_used": used,
                "budget_remaining": max(0.0, float(budget) - used),
                "selected_count": int(len(selected)),
                "selected_snapshot_score_mass": mass,
                "snapshot_score_mass_coverage": mass / total_mass if total_mass else 0.0,
                "optimality_proven": True,
            })
        return {
            "schema_version": "ecomopti.phase5.budget_sensitivity.v1",
            "mode": "risk_priority",
            "evidence_class": "estimated_from_observed_snapshot",
            "metric": "selected_snapshot_score_mass",
            "points": points,
            "candidate_count": int(len(frame)),
            "model": metadata.get("selected_model"),
            "prediction_artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fixed_assumptions": {
                "default_intervention_cost": float(data["default_intervention_cost"]),
                "cost_override_count": int(len(data.get("cost_overrides", {}))),
                "max_customers": data.get("max_customers"),
            },
            "decision_grade": False,
            "phase3_policy_status": "NO_GO",
            "limitations": [
                "The curve maximizes snapshot churn-classification score mass, not saved churn or treatment benefit.",
                "Only the budget varies; candidate cohort, costs, and capacity are held fixed.",
                "The source scores classify the current Telco snapshot and are not prospective churn forecasts.",
            ],
        }

    if data["mode"] == "synthetic_benefit":
        margin_rate = data.get("margin_rate")
        if margin_rate is None:
            raise HTTPException(status_code=422, detail="Synthetic-benefit sensitivity requires an explicit margin_rate.")
        artifact_value = os.getenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", str(PHASE4_DEFAULT))
        artifact = Path(artifact_value)
        if not artifact.is_absolute():
            artifact = PROJECT_ROOT / artifact
        try:
            resolved = artifact.resolve(strict=True)
            resolved.relative_to(PROJECT_ROOT.resolve(strict=True))
        except (OSError, ValueError) as exc:
            raise RuntimeError("A valid Phase 4 known-synthetic-truth artifact inside the repository is required.") from exc
        population = engine.load_economic_population(str(resolved), "val", float(margin_rate))
        ids = population[CUSTOMER_ID].astype(str).tolist()
        costs = _resolve_costs(ids, CostSchedule(
            default_intervention_cost=data["default_intervention_cost"],
            cost_overrides=data.get("cost_overrides", {}),
        ))
        population[TREATMENT_COST] = costs
        population = compute_synthetic_economics(population, margin_rate=float(margin_rate))
        points = []
        for budget in budgets:
            _, metrics = engine.ilp_optimize(population, float(budget), data.get("max_customers"))
            points.append({
                "budget": float(budget),
                "budget_used": float(metrics["total_cost"]),
                "budget_remaining": max(0.0, float(budget) - float(metrics["total_cost"])),
                "selected_count": int(metrics["selected_count"]),
                "expected_net_value": float(metrics["expected_net_value"]),
                "gross_expected_retained_contribution": float(metrics["gross_expected_retained_contribution"]),
                "optimality_proven": bool(metrics["optimality_proven"]),
            })
        return {
            "schema_version": "ecomopti.phase5.budget_sensitivity.v1",
            "mode": "synthetic_benefit",
            "evidence_class": "synthetic_truth_and_user_assumptions",
            "metric": "expected_net_value",
            "points": points,
            "candidate_count": int(len(population)),
            "artifact_digest": population.attrs.get("prediction_artifact_sha256"),
            "margin_rate_assumption": float(margin_rate),
            "value_unit": "synthetic_value_unit",
            "fixed_assumptions": {
                "default_intervention_cost": float(data["default_intervention_cost"]),
                "cost_override_count": int(len(data.get("cost_overrides", {}))),
                "max_customers": data.get("max_customers"),
            },
            "decision_grade": False,
            "phase3_policy_status": "NO_GO",
            "limitations": [
                "p0/p1 are known generated truth; margin and intervention costs are user assumptions.",
                "Only budget varies; cohort, costs, margin rate, and capacity are held fixed.",
                "Synthetic value units are not observed currency, profit, or real campaign ROI.",
            ],
        }
    raise HTTPException(status_code=422, detail="Unsupported budget-sensitivity mode.")


@router.get("/health/live")
def v1_liveness():
    return {"status": "alive", "schema_version": "ecomopti.phase5.health.v1"}


@router.get("/health/ready")
def v1_readiness():
    try:
        _load_classifier("val")
        classifier_ready = True
    except Exception:
        classifier_ready = False

    cox_path = PROJECT_ROOT / "models" / "phase2" / "val_metrics.json"
    rsf_path = PROJECT_ROOT / "models" / "phase2" / "rsf_metrics.json"
    survival_ready = False
    try:
        cox_metrics = json.loads(cox_path.read_text(encoding="utf-8"))
        rsf_metrics = json.loads(rsf_path.read_text(encoding="utf-8"))
        rsf_validation = rsf_metrics.get("val", rsf_metrics)
        survival_ready = bool(
            np.isfinite(float(cox_metrics["c_index"]))
            and np.isfinite(float(rsf_validation["c_index"]))
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        survival_ready = False

    artifact = os.getenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", str(PHASE4_DEFAULT))
    artifact_path = Path(artifact)
    if not artifact_path.is_absolute():
        artifact_path = PROJECT_ROOT / artifact_path
    synthetic_ready = False
    solver_available = False
    try:
        resolved = artifact_path.resolve(strict=True)
        resolved.relative_to(PROJECT_ROOT.resolve(strict=True))
        if resolved.is_file():
            engine.load_economic_population(str(resolved), "val", margin_rate=0.0)
            import pulp
            solver_available = bool(pulp.PULP_CBC_CMD(msg=False).available())
            synthetic_ready = solver_available
    except Exception:
        synthetic_ready = False
        solver_available = False

    ready_count = sum((classifier_ready, survival_ready, synthetic_ready))
    status = "ready" if ready_count == 3 else ("partially_ready" if ready_count else "not_ready")
    return {
        "status": status,
        "classifier_artifacts_ready": classifier_ready,
        "survival_artifacts_ready": survival_ready,
        "synthetic_truth_artifact_valid": synthetic_ready,
        "solver_available": solver_available,
        "phase3_policy_status": "NO_GO",
        "decision_grade": False,
        "note": "Readiness validates configured artifact contracts and solver availability; it is not scientific or production approval.",
    }


@router.get("/analytics/churn/summary")
def churn_summary(split: str = "val"):
    frame, metadata, path = _load_classifier(split)
    scores = frame["snapshot_churn_probability"].to_numpy(dtype=float)
    return {
        "schema_version": "ecomopti.phase5.churn_summary.v1",
        "mode": "observed_data_analytics",
        "split": split,
        "source_commit": metadata.get("source_commit", "unknown"),
        "model": metadata.get("selected_model"),
        "model_version": metadata.get("schema_version"),
        "target": metadata.get("target"),
        "evidence_class": "estimated_from_observed_snapshot",
        "candidate_count": int(len(frame)),
        "score_mean": float(scores.mean()),
        "score_median": float(np.median(scores)),
        "score_p90": float(np.quantile(scores, 0.9)),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "observed_churn_rate": float(frame["observed_churn"].mean()) if "observed_churn" in frame else None,
        "test_metrics": metadata.get("test_selected_model", {}),
        "decision_grade": False,
        "limitations": metadata.get("limitations", []),
        "prediction_artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@router.get("/analytics/churn/candidates")
def churn_candidates(split: str = "val"):
    frame, metadata, path = _load_classifier(split)
    return {
        "schema_version": "ecomopti.phase5.churn_candidates.v1",
        "mode": "observed_data_analytics",
        "split": split,
        "model": metadata.get("selected_model"),
        "evidence_class": "estimated_from_observed_snapshot",
        "candidate_count": int(len(frame)),
        "candidates": [
            {"customer_id": row.customerID, "snapshot_churn_probability": float(row.snapshot_churn_probability)}
            for row in frame[["customerID", "snapshot_churn_probability"]].itertuples(index=False)
        ],
        "decision_grade": False,
        "note": "Synthetic/public-dataset identifiers for this local portfolio demo only; not a CRM export.",
        "prediction_artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@router.get("/analytics/survival/summary")
def survival_summary():
    cox_path = PROJECT_ROOT / "models" / "phase2" / "val_metrics.json"
    rsf_path = PROJECT_ROOT / "models" / "phase2" / "rsf_metrics.json"
    if not cox_path.is_file() or not rsf_path.is_file():
        raise HTTPException(status_code=503, detail="Phase 2 survival metrics are missing; run the Phase 2 survival workflow.")
    try:
        cox = json.loads(cox_path.read_text(encoding="utf-8"))
        rsf_all = json.loads(rsf_path.read_text(encoding="utf-8"))
        rsf = rsf_all.get("val", rsf_all)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Phase 2 survival metrics could not be read.") from exc
    return {
        "schema_version": "ecomopti.phase5.survival_summary.v1",
        "mode": "exploratory_survival_analysis",
        "evidence_class": "estimated_from_observed_snapshot",
        "split": "val",
        "cox_ph": {key: cox.get(key) for key in (
            "c_index", "c_index_ci_lower", "c_index_ci_upper",
            "brier_ipcw_at_horizon", "brier_horizon_months",
            "mean_cumulative_dynamic_auc",
        )},
        "random_survival_forest": {key: rsf.get(key) for key in (
            "c_index", "integrated_brier_score_ipcw", "mean_cumulative_dynamic_auc",
        )},
        "decision_grade": False,
        "limitations": [
            "The Telco snapshot lacks event dates, account-start dates, extraction cutoff, and documented cohort sampling.",
            "Survival results are exploratory and are not validated residual-life or future churn forecasts.",
            "The Cox-derived charge proxy is not observed CLV or realized revenue.",
        ],
    }


@router.post("/simulations/risk-priority", status_code=202)
def start_risk_priority(request: RiskPriorityRequest, background_tasks: BackgroundTasks):
    job_id = _new_job("risk_priority", request.model_dump())
    _schedule_job(job_id, background_tasks, _risk_priority_result, request.model_dump())
    return {"job_id": job_id, "status": "queued", "status_url": "/v1/jobs/{}".format(job_id),
            "decision_grade": False, "phase3_policy_status": "NO_GO"}


@router.post("/simulations/synthetic-benefit", status_code=202)
def start_synthetic_benefit(request: SyntheticBenefitRequest, background_tasks: BackgroundTasks):
    job_id = _new_job("synthetic_benefit", request.model_dump())
    _schedule_job(job_id, background_tasks, _synthetic_benefit_result, request.model_dump())
    return {"job_id": job_id, "status": "queued", "status_url": "/v1/jobs/{}".format(job_id),
            "decision_grade": False, "phase3_policy_status": "NO_GO"}


@router.post("/simulations/budget-sensitivity", status_code=202)
def start_budget_sensitivity(request: BudgetSensitivityRequest, background_tasks: BackgroundTasks):
    request_data = request.model_dump()
    if request_data["budget_max"] <= request_data["budget_min"]:
        raise HTTPException(status_code=422, detail="budget_max must be greater than budget_min.")
    if request_data["mode"] == "synthetic_benefit" and request_data.get("margin_rate") is None:
        raise HTTPException(status_code=422, detail="Synthetic-benefit sensitivity requires an explicit margin_rate.")
    job_id = _new_job("budget_sensitivity", request_data)
    _schedule_job(job_id, background_tasks, _budget_sensitivity_result, request_data)
    return {"job_id": job_id, "status": "queued", "status_url": "/v1/jobs/{}".format(job_id),
            "decision_grade": False, "phase3_policy_status": "NO_GO"}


@router.get("/jobs/{job_id}")
def get_v1_job(job_id: str):
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)
