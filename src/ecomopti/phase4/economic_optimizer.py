"""Stage D economic optimizer.

All values are synthetic value units. This module deliberately does not
consume Phase 2 predicted CLV or claim observed margin, profit, or ROI.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


CUSTOMER_ID = "customerID"
BASELINE_RISK = "baseline_churn_probability"
ESTIMATED_REDUCTION = "estimated_absolute_churn_reduction"
TRUE_REDUCTION = "true_absolute_churn_reduction"
MONTHLY_CHARGES = "MonthlyCharges"
CONTRIBUTION_AT_RISK = "contribution_at_risk"
TREATMENT_COST = "treatment_cost"
GROSS_VALUE = "expected_incremental_retained_contribution"
NET_VALUE = "expected_incremental_net_value"
TRUE_NET_VALUE = "true_incremental_net_value"
RISK_SCORE = "risk_priority_score"


class EconomicOptimizationError(ValueError):
    """Raised when the economic input or optimization contract is invalid."""


def _validate_ids(values: pd.Series) -> None:
    if values.isna().any():
        raise EconomicOptimizationError("customerID contains null values")
    normalized = values.astype(str).str.strip()
    if normalized.eq("").any():
        raise EconomicOptimizationError("customerID contains empty values")
    if normalized.duplicated().any():
        raise EconomicOptimizationError("customerID must be unique")


def _finite_numeric(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise EconomicOptimizationError(f"{column} must contain finite numeric values")


def build_economic_candidates(
    customers: pd.DataFrame,
    margin_rate: Optional[float] = None,
    horizon_months: int = 6,
) -> pd.DataFrame:
    """Build six-month synthetic economics from customer-level inputs.

    Required columns:
      customerID, baseline_churn_probability,
      estimated_absolute_churn_reduction, treatment_cost

    Provide either contribution_at_risk directly, or MonthlyCharges plus
    margin_rate. If true_absolute_churn_reduction is present, it is retained
    solely for post-selection evaluation and never enters the predicted value.
    """
    required = [CUSTOMER_ID, BASELINE_RISK, ESTIMATED_REDUCTION, TREATMENT_COST]
    missing = [column for column in required if column not in customers.columns]
    if missing:
        raise EconomicOptimizationError(f"Missing required columns: {missing}")
    if CONTRIBUTION_AT_RISK not in customers.columns:
        if MONTHLY_CHARGES not in customers.columns or margin_rate is None:
            raise EconomicOptimizationError(
                "Provide contribution_at_risk or MonthlyCharges with margin_rate"
            )
        if not np.isfinite(float(margin_rate)) or not 0.0 <= float(margin_rate) <= 1.0:
            raise EconomicOptimizationError("margin_rate must be finite and in [0, 1]")
    elif margin_rate is not None:
        raise EconomicOptimizationError(
            "Do not provide margin_rate when contribution_at_risk is already supplied"
        )
    if isinstance(horizon_months, bool) or int(horizon_months) != horizon_months or horizon_months <= 0:
        raise EconomicOptimizationError("horizon_months must be a positive integer")

    result = customers.copy(deep=True)
    _validate_ids(result[CUSTOMER_ID])
    numeric = [BASELINE_RISK, ESTIMATED_REDUCTION, TREATMENT_COST]
    if CONTRIBUTION_AT_RISK in result.columns:
        numeric.append(CONTRIBUTION_AT_RISK)
    else:
        numeric.append(MONTHLY_CHARGES)
    if TRUE_REDUCTION in result.columns:
        numeric.append(TRUE_REDUCTION)
    _finite_numeric(result, numeric)

    result[BASELINE_RISK] = pd.to_numeric(result[BASELINE_RISK], errors="raise")
    result[ESTIMATED_REDUCTION] = pd.to_numeric(result[ESTIMATED_REDUCTION], errors="raise")
    result[TREATMENT_COST] = pd.to_numeric(result[TREATMENT_COST], errors="raise")
    if CONTRIBUTION_AT_RISK in result.columns:
        result[CONTRIBUTION_AT_RISK] = pd.to_numeric(result[CONTRIBUTION_AT_RISK], errors="raise")
    if TRUE_REDUCTION in result.columns:
        result[TRUE_REDUCTION] = pd.to_numeric(result[TRUE_REDUCTION], errors="raise")
    if ((result[BASELINE_RISK] <= 0) | (result[BASELINE_RISK] >= 1)).any():
        raise EconomicOptimizationError("baseline churn probabilities must be strictly between 0 and 1")
    if (result[TREATMENT_COST] < 0).any():
        raise EconomicOptimizationError("treatment_cost cannot be negative")

    estimated_p1 = result[BASELINE_RISK] - result[ESTIMATED_REDUCTION]
    if ((estimated_p1 <= 0) | (estimated_p1 >= 1)).any():
        raise EconomicOptimizationError(
            "estimated effects imply invalid treated churn probabilities; do not clip them"
        )

    if CONTRIBUTION_AT_RISK not in result.columns:
        result[CONTRIBUTION_AT_RISK] = (
            pd.to_numeric(result[MONTHLY_CHARGES], errors="raise")
            * int(horizon_months)
            * float(margin_rate)
        )
    if (result[CONTRIBUTION_AT_RISK] < 0).any():
        raise EconomicOptimizationError("contribution_at_risk cannot be negative")

    result[GROSS_VALUE] = result[ESTIMATED_REDUCTION] * result[CONTRIBUTION_AT_RISK]
    result[NET_VALUE] = result[GROSS_VALUE] - result[TREATMENT_COST]
    result[RISK_SCORE] = np.divide(
        result[BASELINE_RISK] * result[CONTRIBUTION_AT_RISK],
        result[TREATMENT_COST],
        out=np.full(len(result), np.inf, dtype=float),
        where=result[TREATMENT_COST].to_numpy(dtype=float) > 0,
    )

    if TRUE_REDUCTION in result.columns:
        true_p1 = result[BASELINE_RISK] - pd.to_numeric(result[TRUE_REDUCTION], errors="raise")
        if ((true_p1 <= 0) | (true_p1 >= 1)).any():
            raise EconomicOptimizationError(
                "true effects imply invalid treated churn probabilities; do not clip them"
            )
        result[TRUE_NET_VALUE] = (
            result[TRUE_REDUCTION] * result[CONTRIBUTION_AT_RISK] - result[TREATMENT_COST]
        )

    result.attrs["economic_contract"] = {
        "horizon_months": int(horizon_months),
        "margin_rate": None if margin_rate is None else float(margin_rate),
        "value_unit": "synthetic_value_units",
        "formula": "absolute_churn_reduction * contribution_at_risk - treatment_cost",
        "true_effect_used_for_selection": False,
    }
    return result


def _validate_problem(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int],
    value_column: str,
) -> None:
    if value_column not in candidates.columns or TREATMENT_COST not in candidates.columns:
        raise EconomicOptimizationError(
            f"Candidates must contain {value_column} and {TREATMENT_COST}"
        )
    if CUSTOMER_ID not in candidates.columns:
        raise EconomicOptimizationError(f"Candidates must contain {CUSTOMER_ID}")
    _validate_ids(candidates[CUSTOMER_ID])
    _finite_numeric(candidates, [value_column, TREATMENT_COST])
    if (pd.to_numeric(candidates[TREATMENT_COST]) < 0).any():
        raise EconomicOptimizationError("treatment_cost cannot be negative")
    if not np.isfinite(float(budget)) or float(budget) < 0:
        raise EconomicOptimizationError("budget must be finite and non-negative")
    if max_customers is not None:
        if isinstance(max_customers, bool) or int(max_customers) != max_customers or max_customers < 0:
            raise EconomicOptimizationError("max_customers must be a non-negative integer or None")


def _summarize(
    selected: pd.DataFrame,
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int],
    method: str,
    solver_status: str,
    optimality_proven: bool,
    value_column: str,
) -> dict:
    total_cost = float(selected[TREATMENT_COST].sum()) if not selected.empty else 0.0
    objective_value = (
        float(selected[value_column].sum()) if not selected.empty else 0.0
    )
    predicted_net = (
        float(selected[NET_VALUE].sum())
        if not selected.empty and NET_VALUE in selected.columns
        else None
    )
    result = {
        "method": method,
        "solver_status": solver_status,
        "optimality_proven": bool(optimality_proven),
        "candidate_count": int(len(candidates)),
        "selected_count": int(len(selected)),
        "total_cost": total_cost,
        "budget": float(budget),
        "budget_slack": float(budget - total_cost),
        "max_customers": max_customers,
        "objective_column": value_column,
        "objective_value": objective_value,
        "predicted_incremental_net_value": predicted_net,
        "value_unit": "synthetic_value_units",
        "business_interpretation": "simulation_only_not_actual_profit_or_roi",
    }
    if not selected.empty and TRUE_NET_VALUE in selected.columns:
        result["true_synthetic_net_value"] = float(selected[TRUE_NET_VALUE].sum())
    elif value_column == TRUE_NET_VALUE:
        result["true_synthetic_net_value"] = objective_value
    else:
        result["true_synthetic_net_value"] = None
    return result


def _ranked_feasible_selection(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int],
    priority_column: str,
    *,
    positive_net_value_only: bool,
    method: str,
) -> Tuple[pd.DataFrame, dict]:
    rows = candidates.reset_index(drop=True).copy()
    if positive_net_value_only:
        rows = rows[pd.to_numeric(rows[NET_VALUE]) > 0].copy()
    rows["_net_ratio"] = np.divide(
        rows[NET_VALUE].to_numpy(dtype=float),
        rows[TREATMENT_COST].to_numpy(dtype=float),
        out=np.full(len(rows), np.inf, dtype=float),
        where=rows[TREATMENT_COST].to_numpy(dtype=float) > 0,
    )
    if priority_column == "value_per_cost":
        rows["_priority"] = rows["_net_ratio"]
    else:
        rows["_priority"] = pd.to_numeric(rows[priority_column], errors="raise")
    if priority_column == RISK_SCORE:
        # Risk-only ties are resolved without consulting treatment-response
        # estimates or any treatment-effect-derived economic value.
        rows = rows.sort_values(
            ["_priority", TREATMENT_COST, CUSTOMER_ID],
            ascending=[False, True, True],
            kind="mergesort",
        )
    else:
        rows = rows.sort_values(
            ["_priority", "_net_ratio", NET_VALUE, CUSTOMER_ID],
            ascending=[False, False, False, True],
            kind="mergesort",
        )
    selected_indices = []
    spent = 0.0
    for index, row in rows.iterrows():
        if max_customers is not None and len(selected_indices) >= max_customers:
            break
        cost = float(row[TREATMENT_COST])
        if spent + cost <= budget + 1e-9:
            selected_indices.append(index)
            spent += cost
    selected = candidates.loc[selected_indices].copy()
    metrics = _summarize(
        selected, candidates, budget, max_customers, method,
        "heuristic_complete", False, NET_VALUE,
    )
    return selected, metrics


def greedy_optimizer(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Greedy value-per-cost heuristic; never claims global optimality."""
    _validate_problem(candidates, budget, max_customers, NET_VALUE)
    return _ranked_feasible_selection(
        candidates, float(budget), max_customers, "value_per_cost",
        positive_net_value_only=True, method="greedy_value_per_cost",
    )


def risk_priority_optimizer(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Risk-only comparator; ranks exposure and does not use treatment response."""
    _validate_problem(candidates, budget, max_customers, NET_VALUE)
    return _ranked_feasible_selection(
        candidates, float(budget), max_customers, RISK_SCORE,
        positive_net_value_only=False, method="risk_priority_heuristic",
    )


def ilp_optimizer(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int] = None,
    time_limit_seconds: int = 60,
    value_column: str = NET_VALUE,
) -> Tuple[pd.DataFrame, dict]:
    """Solve the complete binary knapsack problem with PuLP/CBC.

    No candidate truncation or silent greedy fallback is performed. A feasible
    incumbent may be returned on timeout, but optimality_proven remains false.
    """
    _validate_problem(candidates, budget, max_customers, value_column)
    if isinstance(time_limit_seconds, bool) or int(time_limit_seconds) != time_limit_seconds or time_limit_seconds <= 0:
        raise EconomicOptimizationError("time_limit_seconds must be a positive integer")
    try:
        import pulp
    except ImportError as exc:
        raise EconomicOptimizationError(
            "PuLP is required for ILP optimization; install phase4/requirements.txt"
        ) from exc

    frame = candidates.reset_index(drop=True).copy()
    problem = pulp.LpProblem("StageD_SyntheticEconomicKnapsack", pulp.LpMaximize)
    decision = {
        i: pulp.LpVariable(f"select_{i}", cat=pulp.LpBinary)
        for i in range(len(frame))
    }
    problem += pulp.lpSum(
        float(frame.iloc[i][value_column]) * decision[i] for i in range(len(frame))
    )
    problem += pulp.lpSum(
        float(frame.iloc[i][TREATMENT_COST]) * decision[i] for i in range(len(frame))
    ) <= float(budget)
    if max_customers is not None:
        problem += pulp.lpSum(decision.values()) <= int(max_customers)

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=int(time_limit_seconds))
    status_code = problem.solve(solver)
    status = pulp.LpStatus.get(status_code, str(status_code))
    optimal = status_code == pulp.LpStatusOptimal

    selected_positions = [
        i for i, variable in decision.items()
        if variable.value() is not None and float(variable.value()) > 0.5
    ]
    selected = frame.iloc[selected_positions].copy()
    total_cost = float(selected[TREATMENT_COST].sum()) if not selected.empty else 0.0
    feasible = (
        total_cost <= float(budget) + 1e-7
        and (max_customers is None or len(selected) <= int(max_customers))
    )
    if not feasible:
        selected = frame.iloc[0:0].copy()
        status = f"{status}; no_feasible_incumbent"
        optimal = False

    metrics = _summarize(
        selected, candidates, float(budget), max_customers,
        "ilp_cbc", status, optimal, value_column,
    )
    metrics["feasible_solution_available"] = bool(feasible)
    metrics["solver"] = "PuLP_CBC"
    return selected, metrics


def compare_policy_benchmarks(
    candidates: pd.DataFrame,
    budget: float,
    max_customers: Optional[int] = None,
    random_draws: int = 1000,
    seed: int = 2026,
    time_limit_seconds: int = 60,
) -> dict:
    """Compare risk-priority, random-feasible, and oracle policies.

    The oracle uses true simulator effects and is an evaluation-only upper
    bound. No uplift model is automatically connected: the Stage C v2
    central-economics policy gate was NO-GO, and Stage C v4 does not yet
    provide a validated customer-ID-keyed Phase 4 prediction artifact.
    """
    _validate_problem(candidates, budget, max_customers, NET_VALUE)
    if TRUE_NET_VALUE not in candidates.columns:
        raise EconomicOptimizationError(
            "true_absolute_churn_reduction is required for simulator policy evaluation"
        )
    if isinstance(random_draws, bool) or int(random_draws) != random_draws or random_draws < 1000:
        raise EconomicOptimizationError("random_draws must be an integer of at least 1000 per seed")
    if isinstance(seed, bool) or int(seed) != seed:
        raise EconomicOptimizationError("seed must be an integer")

    risk_selected, risk_metrics = risk_priority_optimizer(
        candidates, budget, max_customers
    )
    oracle_selected, oracle_metrics = ilp_optimizer(
        candidates,
        budget,
        max_customers,
        time_limit_seconds=time_limit_seconds,
        value_column=TRUE_NET_VALUE,
    )

    frame = candidates.reset_index(drop=True)
    rng = np.random.default_rng(int(seed))
    random_values = np.zeros(int(random_draws), dtype=float)
    random_costs = np.zeros(int(random_draws), dtype=float)
    random_counts = np.zeros(int(random_draws), dtype=int)

    costs = frame[TREATMENT_COST].to_numpy(dtype=float)
    values = frame[TRUE_NET_VALUE].to_numpy(dtype=float)
    for draw in range(int(random_draws)):
        order = rng.permutation(len(frame))
        spent = 0.0
        count = 0
        value = 0.0
        for position in order:
            if max_customers is not None and count >= int(max_customers):
                break
            cost = float(costs[position])
            if spent + cost <= float(budget) + 1e-9:
                spent += cost
                count += 1
                value += float(values[position])
        random_costs[draw] = spent
        random_counts[draw] = count
        random_values[draw] = value

    risk_true_value = (
        float(risk_selected[TRUE_NET_VALUE].sum()) if not risk_selected.empty else 0.0
    )
    oracle_true_value = (
        float(oracle_selected[TRUE_NET_VALUE].sum()) if not oracle_selected.empty else 0.0
    )
    random_interval = np.quantile(random_values, [0.025, 0.975])

    return {
        "protocol": {
            "budget": float(budget),
            "max_customers": max_customers,
            "random_draws": int(random_draws),
            "random_seed": int(seed),
            "value_unit": "synthetic_value_units",
            "locked_truth_used_for_selection": False,
            "uplift_policy_status": "disconnected_pending_validated_prediction_artifact",
        },
        "risk_priority": {
            "selected_count": int(len(risk_selected)),
            "total_cost": float(risk_selected[TREATMENT_COST].sum()) if not risk_selected.empty else 0.0,
            "true_synthetic_net_value": risk_true_value,
            "selection_method": risk_metrics["method"],
        },
        "random_feasible": {
            "mean_true_synthetic_net_value": float(random_values.mean()),
            "median_true_synthetic_net_value": float(np.median(random_values)),
            "distribution_interval_95_percentile": [
                float(random_interval[0]), float(random_interval[1])
            ],
            "min_true_synthetic_net_value": float(random_values.min()),
            "max_true_synthetic_net_value": float(random_values.max()),
            "mean_selected_count": float(random_counts.mean()),
            "mean_total_cost": float(random_costs.mean()),
        },
        "oracle": {
            "selected_count": int(len(oracle_selected)),
            "total_cost": float(oracle_selected[TREATMENT_COST].sum()) if not oracle_selected.empty else 0.0,
            "true_synthetic_net_value": oracle_true_value,
            "solver_status": oracle_metrics["solver_status"],
            "optimality_proven": oracle_metrics["optimality_proven"],
            "is_proven_upper_bound": oracle_metrics["optimality_proven"],
        },
    }
