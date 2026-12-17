"""Run the Phase 3 Monte Carlo precision pilot on Phase 1 covariate splits.

The historical churn labels E and duration T are excluded from the simulator
feature frames. Only pre-treatment encoded covariates and customer IDs remain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.monte_carlo_precision_v1 import (
    DEFAULT_DATA_SEEDS,
    DEFAULT_MODEL_SEEDS,
    run_monte_carlo_precision_pilot,
)


ROOT = Path(".")
SPLITS_DIR = ROOT / "data" / "splits"
REPORT_PATH = ROOT / "reports" / "phase3" / "monte_carlo_precision_v1" / "precision_report.json"


def _read_covariates(split_name: str) -> pd.DataFrame:
    frame = pd.read_csv(SPLITS_DIR / f"{split_name}.csv")
    required = {"customerID", "E", "T"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{split_name}: missing required Phase 1 columns {sorted(missing)}")
    features = frame.drop(columns=["E", "T"])
    if "customerID" not in features:
        raise ValueError(f"{split_name}: customerID must be retained as an identifier")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run two data seeds × one model seed")
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    development = _read_covariates("train")
    validation = _read_covariates("val")
    data_seeds = (101, 211) if args.smoke else DEFAULT_DATA_SEEDS
    model_seeds = (41,) if args.smoke else DEFAULT_MODEL_SEEDS

    report = run_monte_carlo_precision_pilot(
        development,
        validation,
        id_column="customerID",
        capacity_fractions=(0.10, 0.20),
        data_seeds=data_seeds,
        model_seeds=model_seeds,
        n_splits=5,
        output_path=args.output,
    )
    summary = {
        "status": report["status"],
        "replicate_count": report["replicate_count"],
        "data_seed_count": len(data_seeds),
        "model_seed_count": len(model_seeds),
        "development_rows": len(development),
        "validation_rows": len(validation),
        "report_path": str(args.output),
        "locked_test_generated": report["locked_test_generated"],
        "locked_test_evaluated": report["locked_test_evaluated"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
