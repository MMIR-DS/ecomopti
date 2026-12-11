"""Phase 4 synthetic economic optimization.

Keep workflow modules lazily imported to avoid package cycles and preserve
`python -m ecomopti.phase4.build` behavior.
"""


def run_optimization_workflow(*args, **kwargs):
    from .build import run_optimization_workflow as run
    return run(*args, **kwargs)


def run_estimated_phase4(*args, **kwargs):
    from .estimated import run_estimated_phase4 as run
    return run(*args, **kwargs)


def load_estimated_economic_population(*args, **kwargs):
    from .estimated import load_estimated_economic_population as load
    return load(*args, **kwargs)


from .engine import (
    Phase4Error,
    load_economic_population,
    greedy_optimize,
    ilp_optimize,
    risk_only_baseline,
    evaluate_random_baseline,
    run_phase4,
)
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
