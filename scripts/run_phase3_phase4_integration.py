"""Run a reproducible Version A Phase 3 -> Phase 4 synthetic integration."""
from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import pandas as pd

from ecomopti.phase3.portfolio import run_phase3_to_phase4
from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)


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
    split_names = ("train", "val", "test")
    excluded = {"customerID", "E", "T", "Churn"}
    feature_names = tuple(
        column for column in historical["train"].columns if column not in excluded
    )
    if (
        not feature_names
        or "MonthlyCharges" not in feature_names
        or "tenure" not in feature_names
    ):
        raise ValueError(
            "Phase 1 splits must provide numeric pre-treatment features including "
            "MonthlyCharges and tenure"
        )

    base_config = SimulatorConfig(
        assignment_regime="observed_confounding",
        effect_regime="exact_null",
        assignment_rate=0.35,
        treatment_value=100.0,
        treatment_cost=5.0,
        seed=20261210,
    )
    development_features = historical["train"].loc[
        :, ["customerID", *feature_names]
    ].copy()
    calibration = fit_simulator_calibration(
        development_features, base_config, id_column="customerID"
    )

    base_splits = {}
    validation_simulator_manifest = None
    for split_index, split_name in enumerate(split_names):
        split_features = historical[split_name].loc[
            :, ["customerID", *feature_names]
        ].copy()
        split_config = SimulatorConfig(
            assignment_regime="observed_confounding",
            effect_regime="exact_null",
            assignment_rate=0.35,
            treatment_value=100.0,
            treatment_cost=5.0,
            seed=20261210 + split_index,
        )
        generated = generate_causal_dataset(
            split_features,
            split_config,
            id_column="customerID",
            calibration=calibration,
        )
        factual = generated["factual"].rename(columns={"unit_id": "customerID"})
        oracle = generated["oracle"].set_index("unit_id")
        factual["true_propensity"] = oracle["true_propensity"].to_numpy(dtype=float)
        factual["true_p0"] = oracle["true_p0"].to_numpy(dtype=float)
        factual["synthetic_value_at_risk"] = (
            factual["MonthlyCharges"].to_numpy(dtype=float) * 6.0 * args.margin_rate
        )
        factual["synthetic_treatment_cost"] = 5.0
        base_splits[split_name] = factual
        if split_name == "val":
            validation_simulator_manifest = generated["manifest"]

    if validation_simulator_manifest is None:
        raise RuntimeError("validation simulator manifest was not generated")

    result = run_phase3_to_phase4(
        base_splits,
        feature_names,
        simulator_manifest=validation_simulator_manifest,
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
