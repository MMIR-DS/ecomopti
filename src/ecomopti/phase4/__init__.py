"""Phase 4: Six-month synthetic economic optimization."""

from .build import run_optimization_workflow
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
    "greedy_optimize",
    "ilp_optimize",
    "risk_only_baseline",
    "evaluate_random_baseline",
    "run_phase4",
    "DATA_DIR",
    "REPORTS_DIR",
]
