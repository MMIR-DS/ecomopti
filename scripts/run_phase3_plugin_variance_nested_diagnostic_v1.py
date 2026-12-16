"""CLI for the development-only plug-in variance nested diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.nested_training_eval_plugin_variance_benchmark_v1 import (
    run_nested_training_eval_diagnostic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument(
        "--selected-config",
        type=Path,
        default=Path("configs/phase3_tuning_selected_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase3/plugin_variance_nested_diagnostic_v1/report.json"),
    )
    args = parser.parse_args()
    covariates = pd.read_csv(args.covariates_csv)
    report = run_nested_training_eval_diagnostic(
        covariates,
        selected_config_path=args.selected_config,
        output_path=args.output,
    )
    print(json.dumps({
        "status": report["status"],
        "scenarios": list(report["scenario_summaries"]),
        "training_draws_per_scenario": report["design"]["training_draws_per_mechanism"],
        "evaluation_draws_per_training": report["design"]["evaluation_draws_per_training"],
        "total_evaluation_draws": (
            report["design"]["evaluation_draws_per_mechanism"]
            * len(report["design"]["development_scenario_ids"])
        ),
        "validation_generated": report["validation_generated"],
        "locked_test_generated": report["locked_test_generated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
