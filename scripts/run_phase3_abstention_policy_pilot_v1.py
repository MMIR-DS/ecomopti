"""Run the Phase 3 development-only abstention policy pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.abstention_policy_v1 import run_abstention_policy_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument(
        "--selected-config",
        type=Path,
        default=Path("configs/phase3_tuning_selected_v1.json"),
    )
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--replicate-start", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase3/abstention_policy_v1/pilot.json"),
    )
    args = parser.parse_args()
    frame = pd.read_csv(args.covariates_csv)
    report = run_abstention_policy_pilot(
        frame,
        id_column="customerID",
        selected_config_path=args.selected_config,
        replicates=args.replicates,
        replicate_start=args.replicate_start,
        output_path=args.output,
    )
    print(json.dumps({
        "status": report["status"],
        "primary_confidence_level": report["primary_confidence_level"],
        "sensitivity_confidence_levels": report["sensitivity_confidence_levels"],
        "development_scenarios": report["development_scenario_ids"],
        "replicates_per_scenario": report["replicates_per_development_mechanism"],
        "replicate_index_start": report["replicate_index_start"],
        "replicate_index_stop_exclusive": report["replicate_index_stop_exclusive"],
        "primary_null_false_action_rate": report["primary_null_false_action_rate"],
        "primary_null_replicates": report["primary_null_replicates"],
        "validation_generated": report["validation_generated"],
        "locked_test_generated": report["locked_test_generated"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
