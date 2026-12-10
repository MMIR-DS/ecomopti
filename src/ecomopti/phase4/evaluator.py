"""Phase 4 evaluation helpers using the canonical synthetic economic contract."""
import pandas as pd

from .engine import (
    Phase4Error,
    greedy_optimize,
    ilp_optimize,
    evaluate_random_baseline,
)


def run_budget_sweep(df, budgets=None, methods=None, max_customers=None):
    if budgets is None or len(budgets) == 0:
        raise Phase4Error("budget sweep requires an explicit non-empty budget list")
    budgets = list(budgets)
    methods = ["greedy", "ilp"] if methods is None else list(methods)
    rows = []
    for method in methods:
        if method not in {"greedy", "ilp"}:
            raise Phase4Error("supported methods are greedy and ilp")
        for budget in budgets:
            optimizer = greedy_optimize if method == "greedy" else ilp_optimize
            selected, metrics = optimizer(df, budget, max_customers=max_customers)
            rows.append(dict(metrics))
    return pd.DataFrame(rows)


def run_scenario_analysis(*args, **kwargs):
    raise Phase4Error(
        "Unregistered scenario perturbations are disabled. Scenario assumptions "
        "must be specified against the canonical p0/p1 and cost inputs."
    )


def run_method_comparison(df, budget, max_customers=None):
    rows = []
    for name, optimizer in (("greedy", greedy_optimize), ("ilp", ilp_optimize)):
        selected, metrics = optimizer(df, budget, max_customers=max_customers)
        rows.append(dict(metrics))
    rows.append(evaluate_random_baseline(df, budget, max_customers=max_customers))
    return pd.DataFrame(rows)
