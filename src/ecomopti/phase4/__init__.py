"""Phase 4 synthetic economic optimization.

Keep the CLI module lazily imported so `python -m ecomopti.phase4.build`
does not preload its own target module.
"""


def run_optimization_workflow(*args, **kwargs):
    from .build import run_optimization_workflow as run
    return run(*args, **kwargs)


from .engine import (
    Phase4Error,
    load_economic_population,
    greedy_optimize,
    ilp_optimize,
    risk_only_baseline,
    evaluate_random_baseline,
    run_phase4,
)
from .estimated import load_estimated_economic_population, run_estimated_phase4
from .config import DATA_DIR, REPORTS_DIR

__all__ = [
    "run_optimization_workflow",
    "Phase4Error",
    "load_economic_population",
    "load_estimated_economic_population",
    "greedy_optimize",
    "ilp_optimize",
    "risk_only_baseline",
    "evaluate_random_baseline",
    "run_phase4",
    "run_estimated_phase4",
    "DATA_DIR",
    "REPORTS_DIR",
]
