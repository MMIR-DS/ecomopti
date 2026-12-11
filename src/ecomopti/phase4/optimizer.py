"""Phase 4 optimizer compatibility facade.

All optimization now uses the canonical synthetic expected-net-value contract.
"""
from .engine import Phase4Error, greedy_optimize, ilp_optimize


OptimizationError = Phase4Error


def greedy_optimizer(df, budget, enforce_fairness=False, max_customers=None):
    if enforce_fairness:
        raise Phase4Error(
            "Segment minimums are not enabled by default. Optional fairness constraints "
            "require a separately specified and tested policy."
        )
    return greedy_optimize(df, budget, max_customers=max_customers)


def ilp_optimizer(df, budget, time_limit=60, max_customers=None):
    return ilp_optimize(
        df, budget, max_customers=max_customers, time_limit=time_limit
    )
