"""Side-by-side Phase 3 benchmark for classical meta-learners and CausalPFN."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from .benchmark import run_meta_learner_benchmark
from .foundation_benchmark import run_causalpfn_benchmark


def run_meta_and_causalpfn_comparison(
    scenario_splits: Mapping[str, pd.DataFrame],
    historical_train: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    capacity_fractions: Sequence[float],
    random_seed: int = 20261212,
    model_seed: int = 42,
    random_policy_replicates: int = 50,
    n_splits: int = 5,
    device: str | None = None,
    model_path: str = "vdblm/causalpfn",
    output_path: Path | str | None = None,
    estimator_factory=None,
) -> dict:
    """Run S/T/X/R/DR and CausalPFN on identical train/validation inputs.

    All six learners use the same feature contract, validation rows, policy
    score, capacity fractions, and random-policy seed. The optional factory is
    intended only for deterministic tests; leave unset for real CausalPFN.
    """
    meta = run_meta_learner_benchmark(
        scenario_splits,
        historical_train,
        feature_names,
        capacity_fractions=capacity_fractions,
        random_seed=random_seed,
        model_seed=model_seed,
        random_policy_replicates=random_policy_replicates,
        n_splits=n_splits,
    )
    foundation = run_causalpfn_benchmark(
        scenario_splits,
        historical_train,
        feature_names,
        capacity_fractions=capacity_fractions,
        random_seed=random_seed,
        risk_model_seed=model_seed,
        random_policy_replicates=random_policy_replicates,
        device=device,
        model_path=model_path,
        estimator_factory=estimator_factory,
    )

    report = dict(meta)
    report["learners"] = {
        **meta["learners"],
        **foundation["learners"],
    }
    report["foundation_model_metadata"] = {
        "causalpfn": {
            "model_source": foundation["model_source"],
            "package_version": foundation["learners"]["causalpfn"]["package_version"],
            "runtime_seconds_fit_and_validation_prediction": foundation["learners"]["causalpfn"]["runtime_seconds_fit_and_validation_prediction"],
            "model_seed_axis": foundation["model_seed_axis"],
            "diagnostics": foundation["learners"]["causalpfn"]["diagnostics"],
        }
    }
    report["comparison_models"] = ["s", "t", "x", "r", "dr", "causalpfn"]
    report["limitations"] = list(meta["limitations"]) + [
        "CausalPFN is a pretrained model and has no per-fit model-seed axis.",
        "CausalPFN results are exploratory and use the same validation-only evidence boundary.",
    ]
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    return report
