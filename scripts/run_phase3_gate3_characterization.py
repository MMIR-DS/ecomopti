"""Run the Gate 3 exploratory DGP characterization pilot (not inference validation)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecomopti.phase3.research.gate3_protocol_v1 import (
    CALIBRATION_STREAM,
    GENERATION_STREAM,
    REPLICATE_START,
    REPLICATE_STOP,
    ROOT_SEED,
    SCENARIOS,
    assignment_diagnostics,
    derive_gate3_seed,
    protocol_manifest,
)
from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)


def load_raw_covariates(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if "customerID" not in raw or "Churn" not in raw:
        raise ValueError("raw Telco input must contain customerID and Churn columns")
    frame = raw.drop(columns=["Churn"]).copy()
    if frame["customerID"].isna().any() or frame["customerID"].astype(str).duplicated().any():
        raise ValueError("customerID must be non-null and unique")
    if "TotalCharges" in frame:
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    ids = frame["customerID"].astype(str)
    features = frame.drop(columns=["customerID"])
    features = pd.get_dummies(features, dummy_na=True, dtype=float)
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True)).fillna(0.0)
    if features.empty or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("pre-treatment feature matrix must be finite and non-empty")
    return pd.concat([ids.rename("customerID"), features.reset_index(drop=True)], axis=1)


def _config(row, seed: int) -> SimulatorConfig:
    return SimulatorConfig(
        assignment_regime=row.assignment_regime,
        effect_regime=row.effect_regime,
        seed=seed,
    )


def run_pilot(covariates: pd.DataFrame) -> dict:
    rows = []
    scenario_summaries = {}
    seed_registry = set()
    for scenario_index, scenario in enumerate(SCENARIOS):
        calibration_seed = derive_gate3_seed(
            scenario_index, REPLICATE_START, CALIBRATION_STREAM
        )
        calibration_config = _config(scenario, calibration_seed)
        calibration = fit_simulator_calibration(
            covariates, calibration_config, id_column="customerID"
        )
        replicate_metrics = []
        for replicate in range(REPLICATE_START, REPLICATE_STOP):
            generation_seed = derive_gate3_seed(
                scenario_index, replicate, GENERATION_STREAM
            )
            if generation_seed in seed_registry:
                raise AssertionError("Gate 3 generation seed collision")
            seed_registry.add(generation_seed)
            generated = generate_causal_dataset(
                covariates,
                _config(scenario, generation_seed),
                id_column="customerID",
                calibration=calibration,
            )
            factual, oracle = generated["factual"], generated["oracle"]
            assignment = assignment_diagnostics(
                factual["A"].to_numpy(dtype=int),
                oracle["true_propensity"].to_numpy(dtype=float),
            )
            delta = oracle["true_delta_p"].to_numpy(dtype=float)
            net = oracle["true_incremental_net_value"].to_numpy(dtype=float)
            metrics = {
                **assignment,
                "mean_true_delta_p": float(delta.mean()),
                "beneficial_fraction": float(np.mean(delta > 0.0)),
                "harmful_fraction": float(np.mean(delta < 0.0)),
                "null_fraction": float(np.mean(delta == 0.0)),
                "mean_true_net_value": float(net.mean()),
                "factual_oracle_unit_count_match": len(factual) == len(oracle),
                "oracle_columns_absent_from_factual": not any(
                    name.startswith("true_") or name == "hidden_u"
                    for name in factual.columns
                ),
            }
            replicate_metrics.append(metrics)
        def mean_metric(name):
            return float(np.mean([item[name] for item in replicate_metrics]))
        scenario_summaries[scenario.scenario_id] = {
            "partition_origin": scenario.partition_origin,
            "exposure_class": scenario.exposure_class,
            "assignment_regime": scenario.assignment_regime,
            "effect_regime": scenario.effect_regime,
            "identification_status": scenario.identification_status,
            "replicates": len(replicate_metrics),
            "mean_observed_treatment_rate": mean_metric("observed_treatment_rate"),
            "mean_propensity_min": mean_metric("propensity_min"),
            "mean_propensity_max": mean_metric("propensity_max"),
            "mean_fraction_propensity_below_0_05": mean_metric("fraction_propensity_below_0_05"),
            "mean_fraction_propensity_above_0_95": mean_metric("fraction_propensity_above_0_95"),
            "mean_fraction_structural_zero_or_one": mean_metric("fraction_structural_zero_or_one"),
            "mean_treated_weight_ess": mean_metric("treated_weight_ess"),
            "mean_control_weight_ess": mean_metric("control_weight_ess"),
            "mean_true_delta_p": mean_metric("mean_true_delta_p"),
            "mean_beneficial_fraction": mean_metric("beneficial_fraction"),
            "mean_harmful_fraction": mean_metric("harmful_fraction"),
            "mean_null_fraction": mean_metric("null_fraction"),
            "mean_true_net_value": mean_metric("mean_true_net_value"),
            "all_factual_oracle_separation_checks_pass": all(
                item["factual_oracle_unit_count_match"]
                and item["oracle_columns_absent_from_factual"]
                for item in replicate_metrics
            ),
        }
        rows.append({
            "scenario_id": scenario.scenario_id,
            "calibration_seed": calibration_seed,
            "generation_seeds": [
                derive_gate3_seed(scenario_index, rep, GENERATION_STREAM)
                for rep in range(REPLICATE_START, REPLICATE_STOP)
            ],
        })
    manifest = protocol_manifest()
    report = {
        **manifest,
        "status": "exploratory_dgp_characterization_complete",
        "design": {
            "covariate_population": "raw Telco rows; Churn outcome removed; categorical features one-hot encoded",
            "covariate_rows": int(len(covariates)),
            "feature_count": int(covariates.shape[1] - 1),
            "covariates_sha256": hashlib.sha256(
                covariates.to_csv(index=False, lineterminator="\\n").encode("utf-8")
            ).hexdigest(),
            "unique_generation_seeds": len(seed_registry),
            "expected_generation_seeds": len(SCENARIOS) * (REPLICATE_STOP - REPLICATE_START),
        },
        "scenario_summaries": scenario_summaries,
        "seed_manifest": rows,
        "limitations": [
            "This is DGP/assignment characterization only; no learner was fitted.",
            "Candidate B coverage, false-action rates, policy value, and regret were not evaluated.",
            "The raw Telco covariate matrix is not asserted to be identical to the fixed Phase 1 Gate 2 feature matrix.",
            "Exposed validation and formerly locked scenarios are stress-only, not blind confirmation.",
            "No real-customer causal identification or production claim is supported.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates-csv", type=Path, default=Path("data/raw/telco.csv"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/phase3/gate3_characterization_v1/report.json"),
    )
    args = parser.parse_args()
    covariates = load_raw_covariates(args.covariates_csv)
    report = run_pilot(covariates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "scenario_count": len(report["scenario_summaries"]),
        "replicates_per_scenario": REPLICATE_STOP - REPLICATE_START,
        "total_units": report["design"]["unique_generation_seeds"],
        "all_separation_checks_pass": all(
            row["all_factual_oracle_separation_checks_pass"]
            for row in report["scenario_summaries"].values()
        ),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
