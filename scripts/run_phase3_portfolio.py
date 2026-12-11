"""Run the applied, explicitly synthetic Phase 3 portfolio demonstration."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from ecomopti.phase3.portfolio import run_portfolio_workflow
from ecomopti.phase3.research.dgp_v2 import generate_v2_splits

ROOT = Path(".")
SPLITS_DIR = ROOT / "data" / "splits"
BASE_DIR = ROOT / "artifacts" / "phase3" / "portfolio_demo" / "base"
OUTPUT_DIR = ROOT / "reports" / "phase3" / "portfolio_demo"

def main() -> None:
    historical = {name: pd.read_csv(SPLITS_DIR / f"{name}.csv") for name in ("train", "val", "test")}
    base = generate_v2_splits(
        historical, BASE_DIR, seed=20261210, baseline_target=0.18,
        assignment_rate=0.35, harmful_fraction=0.35,
        contribution_margin_rate=0.30, treatment_cost=5.0,
    )
    report = run_portfolio_workflow(
        base["splits"], historical["train"], base["manifest"]["feature_names"],
        output_dir=OUTPUT_DIR, random_seed=20261212, model_seed=42,
        capacity_fraction=0.10, budget_fraction=0.10,
    )
    print(
        "Phase 3 synthetic portfolio demonstration complete. "
        f"Scenarios={len(report['scenario_names'])}; "
        f"validation_rows={report['validation_rows']}; report={OUTPUT_DIR / 'README.md'}"
    )

if __name__ == "__main__":
    main()
