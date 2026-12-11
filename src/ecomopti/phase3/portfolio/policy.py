"""Budget- and capacity-constrained policies for the synthetic portfolio demo."""
from __future__ import annotations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

def _validate(costs, budget: float, capacity: int) -> np.ndarray:
    values = np.asarray(costs, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("costs must be a non-empty, finite, positive vector")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and non-negative")
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError("capacity must be a non-negative integer")
    return values

def greedy_budget_selection(priority, costs, budget: float, capacity: int, *, positive_only: bool = False) -> np.ndarray:
    """Greedily select by priority-per-cost; this is a heuristic, not an optimizer."""
    cost = _validate(costs, budget, capacity)
    score = np.asarray(priority, dtype=float).reshape(-1)
    if score.shape != cost.shape or not np.isfinite(score).all():
        raise ValueError("priority must be finite and aligned with costs")
    chosen = np.zeros(len(cost), dtype=bool)
    eligible = np.flatnonzero(score > 0.0) if positive_only else np.arange(len(cost))
    order = eligible[np.lexsort((eligible, -(score[eligible] / cost[eligible])))]
    spend = 0.0
    for index in order:
        if int(chosen.sum()) >= capacity:
            break
        if spend + cost[index] <= budget + 1e-9:
            chosen[index] = True
            spend += float(cost[index])
    return chosen

def synthetic_oracle_selection(true_net_value, costs, budget: float, capacity: int) -> np.ndarray:
    """Solve the synthetic 0-1 knapsack exactly; truth is evaluation-only."""
    cost = _validate(costs, budget, capacity)
    value = np.asarray(true_net_value, dtype=float).reshape(-1)
    if value.shape != cost.shape or not np.isfinite(value).all():
        raise ValueError("true_net_value must be finite and aligned with costs")
    if capacity == 0 or budget == 0 or not (value > 0).any():
        return np.zeros(len(cost), dtype=bool)
    matrix = np.vstack((cost, np.ones(len(cost), dtype=float)))
    constraints = LinearConstraint(matrix, lb=np.zeros(2), ub=np.array([float(budget), float(capacity)]))
    result = milp(
        c=-value, integrality=np.ones(len(cost), dtype=np.int8),
        bounds=Bounds(np.zeros(len(cost)), np.ones(len(cost))),
        constraints=constraints, options={"time_limit": 30.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Synthetic oracle MILP failed to reach optimum: {result.message}")
    return result.x > 0.5

def evaluate_policy(selection, costs, budget, true_net_value, true_delta_p, estimated_net_value=None):
    selected = np.asarray(selection, dtype=bool).reshape(-1)
    cost = _validate(costs, budget, len(selected))
    truth = np.asarray(true_net_value, dtype=float).reshape(-1)
    delta = np.asarray(true_delta_p, dtype=float).reshape(-1)
    if selected.shape != cost.shape or truth.shape != cost.shape or delta.shape != cost.shape:
        raise ValueError("selection and evaluation vectors must be aligned")
    count = int(selected.sum())
    spend = float(cost[selected].sum())
    result = {
        "selected_count": count, "spend": spend, "budget": float(budget),
        "budget_utilization": float(spend / budget) if budget > 0 else 0.0,
        "budget_feasible": bool(spend <= budget + 1e-8),
        "true_expected_incremental_net_value": float(truth[selected].sum()),
        "harmful_action_share": float((delta[selected] < 0.0).mean()) if count else 0.0,
    }
    result["estimated_selected_net_value"] = (
        float(np.asarray(estimated_net_value, dtype=float)[selected].sum())
        if estimated_net_value is not None else None
    )
    return result
