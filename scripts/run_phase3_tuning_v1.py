"""Run the development-only Phase 3 learner tuning search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.tuning_v1 import (
    DEFAULT_CANDIDATE_BUDGET,
    DEFAULT_DATA_SEEDS,
    run_development_hyperparameter_search,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase3/hyperparameter_tuning_v1/tuning_report.json"),
    )
    parser.add_argument("--smoke", action="store_true", help="one data seed and two candidates per learner")
    args = parser.parse_args()

    frame = pd.read_csv(args.development_csv)
    if "customerID" not in frame:
        raise ValueError("development CSV must contain customerID")
    excluded = [column for column in ("E", "T", "Churn") if column in frame]
    features = frame.drop(columns=excluded)

    report = run_development_hyperparameter_search(
        features,
        id_column="customerID",
        capacity_fractions=(0.10,),
        data_seeds=(DEFAULT_DATA_SEEDS[0],) if args.smoke else DEFAULT_DATA_SEEDS,
        candidate_budget=2 if args.smoke else DEFAULT_CANDIDATE_BUDGET,
        output_path=args.output,
    )
    print(json.dumps({
        "status": report["status"],
        "candidate_budget_per_learner": report["candidate_budget_per_learner"],
        "trial_count": len(report["trials"]),
        "successful_trials": sum(trial["failure"] is None for trial in report["trials"]),
        "validation_generated": report["validation_generated"],
        "locked_test_generated": report["locked_test_generated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
