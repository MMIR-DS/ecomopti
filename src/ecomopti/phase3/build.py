# src/ecomopti/phase3/build.py
"""
Phase 3 Build Script: Complete uplift pipeline with ensemble.
Enforces strict dependency order and runs comprehensive diagnostics.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ecomopti.phase3 import generate_semi_synthetic, estimate_propensity, train_uplift, eval_uplift, plots
from ecomopti.phase3.config import ensure_dirs
from ecomopti.phase3.diagnostics import run_phase3_diagnostics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("phase3.build")

def check_phase_dependencies():
    """Ensure Phase 2 artifacts exist."""
    required = [
        Path("data/splits/train.csv"),
        Path("models/phase2/cox_model.pkl"),
        Path("models/phase2/rsf_model.pkl"),
        Path("models/phase2/clv_model.pkl"),
    ]
    missing = [f for f in required if not f.exists()]
    if missing:
        logger.error(f"Missing dependencies: {missing}")
        raise FileNotFoundError(f"Run Phase 2 first. Missing: {missing}")
    logger.info("✅ Phase 2 dependencies verified")

def main():
    """Disabled legacy entry point: its stored uplift field has the wrong estimand."""
    raise RuntimeError(
        "The legacy Phase 3 build pipeline is quarantined. Its historical "
        "true_uplift field is relative churn reduction, not E[Y(1)-Y(0)]. "
        "Use scripts/run_phase3_exploratory_pilot.py for the current research path."
    )

if __name__ == "__main__":
    main()