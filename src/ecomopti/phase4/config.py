"""Filesystem configuration for Phase 4 synthetic economic simulations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase4"
ARTIFACTS_DIR = ROOT / "artifacts" / "phase4"


def ensure_dirs():
    """Create Phase 4 output directories when the workflow starts."""
    for path in (DATA_DIR, REPORTS_DIR, ARTIFACTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
