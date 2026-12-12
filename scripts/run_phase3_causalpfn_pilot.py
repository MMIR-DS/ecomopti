"""Run an optional CausalPFN semi-synthetic Phase 3 validation pilot.

Requires the optional phase3-causal dependency (Python 3.10+). This is an
exploratory validation-only experiment, not a confirmatory study or deployment
gate. The contaminated Phase 1 test split is generated for DGP provenance but
never passed to the benchmark evaluator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ecomopti.phase3.research.dgp_v2 import generate_v2_splits
from ecomopti.phase3.research.foundation_benchmark import run_causalpfn_benchmark_suite
from ecomopti.phase3.research.scenarios import SCENARIOS


ROOT = Path(".")
PHASE1_SPLITS_DIR = ROOT / "data" / "splits"
BASE_OUTPUT_DIR = ROOT / "artifacts" / "phase3" / "causalpfn_pilot" / "base"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "phase3" / "causalpfn_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="cpu, cuda:0, or omit for automatic selection")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="run three scenarios with one seed pair")
    args = parser.parse_args()

    phase1_splits = {
        name: pd.read_csv(PHASE1_SPLITS_DIR / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    base = generate_v2_splits(
        phase1_splits,
        BASE_OUTPUT_DIR,
        seed=20261212,
        baseline_target=0.18,
        assignment_rate=0.35,
        harmful_fraction=0.35,
        contribution_margin_rate=0.30,
        treatment_cost=5.0,
    )

    scenarios = (
        ("exact_null", "constant_benefit", "mixed_benefit_harm")
        if args.smoke else SCENARIOS
    )
    parameter_seeds = (101,) if args.smoke else (101, 202)
    random_seeds = (11,) if args.smoke else (11, 22)
    suite = run_causalpfn_benchmark_suite(
        base_splits=base["splits"],
        historical_train=phase1_splits["train"],
        feature_names=base["manifest"]["feature_names"],
        scenarios=scenarios,
        parameter_seeds=parameter_seeds,
        random_seeds=random_seeds,
        capacity_fractions=(0.05, 0.10, 0.20),
        output_dir=args.output_dir,
        effect_amplitude=0.035,
        sparse_quantile=0.70,
        mechanism_shift=0.50,
        random_policy_replicates=50,
        device=args.device,
    )

    expected = len(scenarios) * len(parameter_seeds) * len(random_seeds)
    if suite["replicate_count"] != expected:
        raise RuntimeError(f"replicate count mismatch: {suite['replicate_count']} != {expected}")
    if suite["decision_grade"] or suite["confirmatory"] or suite["test_split_evaluated"]:
        raise RuntimeError("CausalPFN pilot violated its exploratory validation-only evidence contract")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "exploratory_validation_only",
        "decision_grade": False,
        "confirmatory": False,
        "test_split_evaluated": False,
        "base_dgp_manifest": base["manifest"],
        "suite_report": suite,
        "source_data_note": (
            "Fixed Phase 1 Telco covariate rows; test split is never evaluated. "
            "Repeated DGP seeds do not establish external-population generalization."
        ),
    }
    path = args.output_dir / "pilot_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "status": suite["benchmark_status"],
        "model": suite["model"],
        "replicate_count": suite["replicate_count"],
        "summary_file": suite["summary_file"],
        "pilot_manifest": str(path),
    }, indent=2))


if __name__ == "__main__":
    main()
