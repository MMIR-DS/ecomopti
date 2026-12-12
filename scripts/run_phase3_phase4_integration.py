"""Run a reproducible Version A Phase 3 -> Phase 4 synthetic integration."""
from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import pandas as pd

from ecomopti.phase3.portfolio import run_phase3_to_phase4
from ecomopti.phase3.research.dgp_v2 import generate_v2_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(
        "exact_null", "constant_benefit", "smooth_heterogeneous", "mixed_benefit_harm"
    ), default="smooth_heterogeneous")
    parser.add_argument("--learner", choices=("s", "t"), default="t")
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--margin-rate", type=float, required=True)
    parser.add_argument("--max-customers", type=int, default=100)
    parser.add_argument("--random-seed", type=int, default=20261212)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--random-repetitions", type=int, default=20)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("reports/phase3/phase4_integration"),
    )
    args = parser.parse_args()

    split_dir = Path("data/splits")
    historical = {
        name: pd.read_csv(split_dir / "{}.csv".format(name))
        for name in ("train", "val", "test")
    }
    run_id = uuid.uuid4().hex
    run_root = args.output_dir / "runs" / run_id
    base_dir = run_root / "base"
    base = generate_v2_splits(
        historical,
        base_dir,
        seed=20261210,
        baseline_target=0.18,
        assignment_rate=0.35,
        harmful_fraction=0.35,
        contribution_margin_rate=0.30,
        treatment_cost=5.0,
    )
    result = run_phase3_to_phase4(
        base["splits"],
        base["manifest"]["feature_names"],
        output_dir=run_root / "integration",
        source_commit=os.environ.get("SOURCE_COMMIT", "local-uncommitted"),
        scenario=args.scenario,
        learner_name=args.learner,
        model_seed=args.model_seed,
        random_seed=args.random_seed,
        budget=args.budget,
        margin_rate=args.margin_rate,
        max_customers=args.max_customers,
        random_repetitions=args.random_repetitions,
        run_id=run_id,
    )
    print(
        "Phase 3 -> Phase 4 Version A complete: "
        "scenario={}, learner={}, decision_grade={}, report={}".format(
            result["scenario"], result["learner"], result["decision_grade"],
            result["artifacts"]["integration_report"],
        )
    )


if __name__ == "__main__":
    main()
