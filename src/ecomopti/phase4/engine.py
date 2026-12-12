"""Phase 4 contract-first economic optimizer.

Consumes an explicit, versioned synthetic p0/p1 artifact. It deliberately does
not adapt legacy Phase 3 uplift arrays: Phase 3's current policy remains NO-GO.
"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from ecomopti.phase1.config import SPLITS_DIR
from .economics import (
    CUSTOMER_ID, BASE_CHURN, TREATED_CHURN, MONTHLY_CHARGES, TREATMENT_COST,
    EXPECTED_NET_VALUE,
    GROSS_RETAINED_CONTRIBUTION, EconomicContractError,
    merge_economic_inputs, compute_synthetic_economics,
    summarize_synthetic_eligibility,
)
from .config import DATA_DIR, REPORTS_DIR

logger = logging.getLogger("phase4.engine")
ARTIFACT_TYPE = "synthetic_six_month_p0_p1"
ESTIMAND = "six_month_churn_probability"
REQUIRED_METADATA = ["artifact_type", "estimand", "horizon_months", "split", "source_commit", "truth_status"]


class Phase4Error(ValueError):
    """Raised when Phase 4 inputs or optimization requests are invalid."""


def load_economic_population(
    prediction_artifact: str,
    split: str,
    margin_rate: float,
) -> pd.DataFrame:
    """Load Phase 1 customer charges and an explicit p0/p1 artifact by ID."""
    if split not in {"train", "val", "test"}:
        raise Phase4Error("split must be train, val, or test")
    artifact_path = Path(prediction_artifact)
    if not artifact_path.is_file():
        raise Phase4Error("prediction artifact does not exist: {}".format(artifact_path))
    try:
        predictions = pd.read_csv(artifact_path)
    except Exception as exc:
        raise Phase4Error("could not read prediction artifact: {}".format(exc))

    missing = [c for c in REQUIRED_METADATA + [
        CUSTOMER_ID, BASE_CHURN, TREATED_CHURN, TREATMENT_COST
    ] if c not in predictions.columns]
    if missing:
        raise Phase4Error("prediction artifact missing required fields: {}".format(missing))

    if predictions.empty:
        raise Phase4Error("prediction artifact is empty")
    for field in REQUIRED_METADATA:
        if predictions[field].isna().any():
            raise Phase4Error("prediction artifact metadata {} contains missing values".format(field))

    for field, expected in [
        ("artifact_type", ARTIFACT_TYPE),
        ("estimand", ESTIMAND),
        ("horizon_months", 6),
        ("split", split),
        ("truth_status", "known_synthetic_truth"),
    ]:
        values = predictions[field].dropna().unique().tolist()
        if values != [expected]:
            raise Phase4Error(
                "prediction artifact {} must contain only {!r}; found {!r}".format(
                    field, expected, values
                )
            )
    commits = predictions["source_commit"].dropna().astype(str).unique().tolist()
    if len(commits) != 1 or not commits[0].strip():
        raise Phase4Error("prediction artifact must identify exactly one source_commit")

    split_path = SPLITS_DIR / "{}.csv".format(split)
    if not split_path.is_file():
        raise Phase4Error("Phase 1 split not found: {}".format(split_path))
    base = pd.read_csv(split_path, usecols=[CUSTOMER_ID, MONTHLY_CHARGES])
    try:
        merged = merge_economic_inputs(base, predictions)
        result = compute_synthetic_economics(merged, margin_rate=margin_rate)
        result.attrs["source_commit"] = commits[0]
        result.attrs["input_artifact_type"] = ARTIFACT_TYPE
        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        result.attrs["prediction_artifact_sha256"] = digest
        return result
    except EconomicContractError as exc:
        raise Phase4Error(str(exc))


def _validate_optimizer_input(df: pd.DataFrame, budget: float, max_customers=None):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise Phase4Error("optimizer population must be a non-empty DataFrame")
    try:
        budget_value = float(budget)
    except (TypeError, ValueError):
        raise Phase4Error("budget must be finite and non-negative")
    if not np.isfinite(budget_value) or budget_value < 0:
        raise Phase4Error("budget must be finite and non-negative")

    required = [
        CUSTOMER_ID, TREATMENT_COST, EXPECTED_NET_VALUE,
        GROSS_RETAINED_CONTRIBUTION,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise Phase4Error("optimizer input missing columns: {}".format(missing))
    if not df.index.is_unique:
        raise Phase4Error("optimizer DataFrame index must be unique")
    if df[CUSTOMER_ID].isna().any() or df[CUSTOMER_ID].duplicated().any():
        raise Phase4Error("optimizer customer IDs must be present and unique")

    normalized = df.copy()
    for column in [TREATMENT_COST, EXPECTED_NET_VALUE, GROSS_RETAINED_CONTRIBUTION]:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        values = normalized[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise Phase4Error("{} must contain finite numeric values".format(column))
    if (normalized[TREATMENT_COST] < 0).any():
        raise Phase4Error("treatment costs cannot be negative")
    expected_from_gross = (
        normalized[GROSS_RETAINED_CONTRIBUTION] - normalized[TREATMENT_COST]
    )
    if not np.allclose(
        normalized[EXPECTED_NET_VALUE].to_numpy(dtype=float),
        expected_from_gross.to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-8,
    ):
        raise Phase4Error(
            "expected_net_value must equal gross_expected_retained_contribution "
            "minus treatment_cost"
        )

    if max_customers is not None and (
        not isinstance(max_customers, int) or isinstance(max_customers, bool) or max_customers < 0
    ):
        raise Phase4Error("max_customers must be a non-negative integer or None")
    return normalized


def _metrics(selected: pd.DataFrame, budget: float, method: str, status: str,
             optimality_proven: bool, candidate_count: int) -> Dict:
    cost = float(selected[TREATMENT_COST].sum()) if not selected.empty else 0.0
    net = float(selected[EXPECTED_NET_VALUE].sum()) if not selected.empty else 0.0
    gross = float(selected[GROSS_RETAINED_CONTRIBUTION].sum()) if not selected.empty else 0.0
    return {
        "method": method,
        "solver_status": status,
        "optimality_proven": bool(optimality_proven),
        "candidate_count": int(candidate_count),
        "selected_count": int(len(selected)),
        "total_cost": cost,
        "budget": float(budget),
        "budget_feasible": bool(cost <= budget + 1e-8),
        "gross_expected_retained_contribution": gross,
        "expected_net_value": net,
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
    }


def greedy_optimize(df: pd.DataFrame, budget: float, max_customers=None):
    """Deterministic positive-net-value greedy approximation."""
    df = _validate_optimizer_input(df, budget, max_customers)
    candidates = df.copy()
    costs = candidates[TREATMENT_COST].to_numpy(dtype=float)
    net_values = candidates[EXPECTED_NET_VALUE].to_numpy(dtype=float)
    ratios = np.full(len(candidates), -np.inf, dtype=float)
    positive_cost = costs > 0
    ratios[positive_cost] = net_values[positive_cost] / costs[positive_cost]
    ratios[(costs == 0) & (net_values > 0)] = np.inf
    candidates["_ratio"] = ratios
    candidates = candidates[candidates[EXPECTED_NET_VALUE] > 0].sort_values(
        ["_ratio", EXPECTED_NET_VALUE, CUSTOMER_ID],
        ascending=[False, False, True],
        kind="mergesort",
    )
    chosen = []
    spent = 0.0
    for index, row in candidates.iterrows():
        cost = float(row[TREATMENT_COST])
        if spent + cost > float(budget) + 1e-8:
            continue
        if max_customers is not None and len(chosen) >= max_customers:
            break
        chosen.append(index)
        spent += cost
    selected = df.loc[chosen].copy() if chosen else df.iloc[0:0].copy()
    return selected, _metrics(
        selected, budget, "greedy", "APPROXIMATE", False, len(df)
    )


def ilp_optimize(df: pd.DataFrame, budget: float, max_customers=None,
                 time_limit: int = 60):
    """Solve binary selection; never silently falls back or overstates optimality."""
    df = _validate_optimizer_input(df, budget, max_customers)
    if not isinstance(time_limit, int) or isinstance(time_limit, bool) or time_limit <= 0:
        raise Phase4Error("time_limit must be a positive integer")
    try:
        import pulp
    except ImportError as exc:
        raise Phase4Error("PuLP is required for ILP; no greedy fallback is permitted") from exc

    problem = pulp.LpProblem("EcomOpti_Synthetic_Value", pulp.LpMaximize)
    indices = list(df.index)
    x = {i: pulp.LpVariable("select_{}".format(j), cat="Binary")
         for j, i in enumerate(indices)}
    problem += pulp.lpSum(float(df.at[i, EXPECTED_NET_VALUE]) * x[i] for i in indices)
    problem += pulp.lpSum(float(df.at[i, TREATMENT_COST]) * x[i] for i in indices) <= float(budget)
    if max_customers is not None:
        problem += pulp.lpSum(x[i] for i in indices) <= max_customers

    # A zero relative MIP gap is requested, but a time limit can still leave a
    # feasible incumbent. In PuLP 2.x, LpStatus alone may not distinguish that
    # incumbent from a proven optimum: sol_status carries the solution proof.
    relative_gap_tolerance = 0.0
    solver = pulp.PULP_CBC_CMD(
        msg=False, timeLimit=time_limit, gapRel=relative_gap_tolerance
    )
    try:
        status_code = problem.solve(solver)
    except Exception as exc:
        raise Phase4Error(
            "ILP solver execution failed: {}. No fallback was performed.".format(exc)
        )
    status = pulp.LpStatus.get(status_code, "Unknown")
    solution_status_code = getattr(problem, "sol_status", None)
    solution_status = pulp.LpSolution.get(solution_status_code, "Unknown")
    proven_code = getattr(pulp, "LpSolutionOptimal", None)
    optimality_proven = (
        status == "Optimal"
        and proven_code is not None
        and solution_status_code == proven_code
    )
    if not optimality_proven:
        raise Phase4Error(
            "ILP did not prove optimality (problem_status: {}; solution_status: {}). "
            "A feasible incumbent is not an exact oracle. No fallback was performed.".format(
                status, solution_status
            )
        )
    selected_indices = [
        i for i in indices
        if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5
    ]
    selected = df.loc[selected_indices].copy() if selected_indices else df.iloc[0:0].copy()
    metrics = _metrics(
        selected, budget, "ilp", status, True, len(df)
    )
    metrics["solver_solution_status"] = solution_status
    metrics["relative_gap_tolerance_requested"] = relative_gap_tolerance
    return selected, metrics



def risk_only_baseline(df: pd.DataFrame, budget: float, max_customers=None):
    """Feasible baseline prioritizing baseline churn risk, not treatment effect."""
    df = _validate_optimizer_input(df, budget, max_customers)
    if BASE_CHURN not in df.columns:
        raise Phase4Error("risk-only baseline requires base_churn_probability")
    risk = pd.to_numeric(df[BASE_CHURN], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(risk).all() or ((risk < 0) | (risk > 1)).any():
        raise Phase4Error("base churn probabilities must be finite and within [0, 1]")
    df[BASE_CHURN] = risk
    ordered = df.sort_values(
        [BASE_CHURN, TREATMENT_COST, CUSTOMER_ID],
        ascending=[False, True, True],
        kind="mergesort",
    )
    selected_indices = []
    spent = 0.0
    for index, row in ordered.iterrows():
        cost = float(row[TREATMENT_COST])
        if spent + cost > float(budget) + 1e-8:
            continue
        if max_customers is not None and len(selected_indices) >= max_customers:
            break
        selected_indices.append(index)
        spent += cost
    selected = df.loc[selected_indices].copy() if selected_indices else df.iloc[0:0].copy()
    return selected, _metrics(
        selected, budget, "risk_only", "HEURISTIC_BASELINE", False, len(df)
    )


def evaluate_random_baseline(df: pd.DataFrame, budget: float, repetitions: int = 200,
                             seed: int = 42, max_customers=None) -> Dict:
    """Repeated random feasible allocations; descriptive baseline, not inference."""
    df = _validate_optimizer_input(df, budget, max_customers)
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions < 1:
        raise Phase4Error("repetitions must be positive")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        order = rng.permutation(len(df))
        spent, net, selected_count = 0.0, 0.0, 0
        for pos in order:
            if max_customers is not None and selected_count >= max_customers:
                break
            row = df.iloc[int(pos)]
            cost = float(row[TREATMENT_COST])
            if spent + cost <= budget + 1e-8:
                spent += cost
                net += float(row[EXPECTED_NET_VALUE])
                selected_count += 1
        values.append(net)
    return {
        "baseline": "random_feasible",
        "repetitions": repetitions,
        "seed": seed,
        "mean_expected_net_value": float(np.mean(values)),
        "p05_expected_net_value": float(np.quantile(values, 0.05)),
        "p95_expected_net_value": float(np.quantile(values, 0.95)),
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
    }


def run_phase4(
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
) -> Dict:
    """Execute the synthetic workflow with isolated, caller-selected output paths."""
    population = load_economic_population(prediction_artifact, split, margin_rate)
    risk_selected, risk_metrics = risk_only_baseline(population, budget, max_customers)
    greedy_selected, greedy_metrics = greedy_optimize(population, budget, max_customers)
    ilp_selected, ilp_metrics = ilp_optimize(
        population, budget, max_customers, ilp_time_limit
    )
    ilp_metrics["method"] = "oracle_upper_bound"
    random_metrics = evaluate_random_baseline(
        population, budget, random_repetitions, random_seed, max_customers
    )

    output_selection_dir = Path(selection_dir) if selection_dir is not None else DATA_DIR
    output_report_dir = Path(report_dir) if report_dir is not None else REPORTS_DIR
    output_selection_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)
    risk_path = output_selection_dir / "selected_{}_risk_only.csv".format(split)
    greedy_path = output_selection_dir / "selected_{}_greedy.csv".format(split)
    oracle_path = output_selection_dir / "selected_{}_oracle_upper_bound.csv".format(split)
    risk_selected.to_csv(risk_path, index=False)
    greedy_selected.to_csv(greedy_path, index=False)
    ilp_selected.to_csv(oracle_path, index=False)

    report = {
        "phase": "4",
        "status": "ENGINEERING_SIMULATION_COMPLETE",
        "split": split,
        "input_artifact": str(Path(prediction_artifact).resolve()),
        "input_artifact_type": ARTIFACT_TYPE,
        "source_commit": str(population.attrs.get("source_commit", "declared_in_input_artifact")),
        "prediction_artifact_sha256": str(population.attrs["prediction_artifact_sha256"]),
        "margin_rate_assumption": float(margin_rate),
        "horizon_months": 6,
        "budget": float(budget),
        "candidate_count": int(len(population)),
        "value_unit": "synthetic_value_unit",
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "economics": {
            "equations": {
                "delta_p": "p0 - p1",
                "contribution_at_risk": "MonthlyCharges * 6 * margin_rate",
                "gross": "delta_p * contribution_at_risk",
                "net": "gross - treatment_cost",
            },
            "signed_effects_preserved": True,
            "cost_subtracted_once": True,
            "eligibility_summary": summarize_synthetic_eligibility(population),
        },
        "risk_only_baseline": risk_metrics,
        "greedy_approximation": greedy_metrics,
        "oracle_upper_bound": ilp_metrics,
        "random_baseline": random_metrics,
        "artifacts": {
            "risk_only_selection": str(risk_path),
            "greedy_selection": str(greedy_path),
            "oracle_upper_bound_selection": str(oracle_path),
        },
    }
    report_path = output_report_dir / "economic_optimization_{}.json".format(split)
    report["artifacts"]["report"] = str(report_path)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report
