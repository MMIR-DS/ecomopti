"""Split-stratified customer bootstrap with a refit in every replicate.

The Phase 1 train/validation/test partitions are treated as fixed strata.
Customers are resampled with replacement independently within each partition.
A fresh S-Learner is fitted on each bootstrap training sample, then evaluated
on independently resampled validation and locked-test customers. The selected
capacity is frozen at 7 leaves; no capacity retuning occurs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from ecomopti.phase3.config import META_COLUMNS, ROOT
from ecomopti.phase3.generate_semi_synthetic import generate_split
from ecomopti.phase3.stage_c3_experiments import (
    _fit_s_learner,
    _predict_s_learner,
    evaluate_policy_budgets,
)

BOOTSTRAP_REPLICATES = 500
SELECTED_CAPACITY = 7
TARGET_BUDGET = 0.20
DGP_SEEDS = {"train": 71001, "val": 71002, "test": 71003}
BOOTSTRAP_SEED = 20261210


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resample_split(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Sample n customer rows with replacement from one fixed split."""
    if frame.empty or "customerID" not in frame:
        raise ValueError("A non-empty split with customerID is required.")
    indices = rng.integers(0, len(frame), size=len(frame))
    # Duplicate customer IDs are expected in a bootstrap sample. The learner
    # consumes rows/features and does not require unique IDs.
    return frame.iloc[indices].reset_index(drop=True)


def percentile_summary(values: list[float] | np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite bootstrap values are required.")
    return {
        "replicates": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "sd": float(values.std(ddof=1)),
        "percentile_ci95": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
        "fraction_below_zero": float(np.mean(values < 0.0)),
    }


def primary_bootstrap_rule_pass(validation: dict, test: dict) -> bool:
    """Diagnostic robustness rule: upper percentile bound below zero on both."""
    return (
        validation["percentile_ci95"][1] < 0.0
        and test["percentile_ci95"][1] < 0.0
    )


def main() -> None:
    split_frames = {
        split: pd.read_csv(ROOT / "data" / "splits" / f"{split}.csv")
        for split in ("train", "val", "test")
    }
    raw_path = ROOT / "data" / "raw" / "telco.csv"
    if not raw_path.exists():
        raise FileNotFoundError("Customer bootstrap requires Phase 1 source data.")

    # Generate one fixed semi-synthetic realization, then bootstrap its
    # customer rows. This isolates finite-sample customer composition and
    # training-sample variation conditional on this declared DGP realization.
    generated = {
        split: generate_split(frame, split, DGP_SEEDS[split])
        for split, frame in split_frames.items()
    }
    feature_names = [
        column for column in generated["train"].columns
        if column not in META_COLUMNS
    ]
    for split, frame in generated.items():
        current = [column for column in frame.columns if column not in META_COLUMNS]
        if current != feature_names:
            raise ValueError(f"Feature schema/order differs in {split} split.")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows: list[dict] = []
    for replicate in range(BOOTSTRAP_REPLICATES):
        train = resample_split(generated["train"], rng)
        validation = resample_split(generated["val"], rng)
        test = resample_split(generated["test"], rng)

        model = _fit_s_learner(
            train, feature_names, seed=BOOTSTRAP_SEED + replicate,
            max_leaf_nodes=SELECTED_CAPACITY,
        )
        for split, frame in (("val", validation), ("test", test)):
            prediction = _predict_s_learner(model, frame, feature_names)
            policy = evaluate_policy_budgets(
                prediction,
                frame["p0_churn"].to_numpy(float),
                frame["p1_churn"].to_numpy(float),
                budgets=(TARGET_BUDGET,),
            )[0]
            rows.append({
                "replicate": int(replicate),
                "split": split,
                "selected_capacity": SELECTED_CAPACITY,
                "budget": TARGET_BUDGET,
                "n_customers": int(len(frame)),
                "n_unique_customers_resampled": int(frame["customerID"].nunique()),
                **policy,
            })

    results = pd.DataFrame(rows)
    summaries = {
        split: percentile_summary(
            results.loc[results["split"] == split, "model_minus_risk"].to_numpy(float)
        )
        for split in ("val", "test")
    }
    robustness_pass = primary_bootstrap_rule_pass(summaries["val"], summaries["test"])

    output_dir = ROOT / "artifacts" / "phase3" / "stage_c3_customer_bootstrap"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "bootstrap_results.csv", index=False)

    report = {
        "stage": "C3 split-stratified customer bootstrap with model refitting",
        "scientific_status": "robustness analysis; fixed synthetic DGP realization",
        "source_data_sha256": sha256_file(raw_path),
        "git_sha": os.environ.get("GITHUB_SHA"),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "design": {
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "dgp_generation_seeds": DGP_SEEDS,
            "resampling": "independent n-out-of-n customer resampling with replacement within train, validation, and test partitions",
            "model_refit_each_replicate": True,
            "capacity_frozen_before_bootstrap": SELECTED_CAPACITY,
            "capacity_retuning": False,
            "target_budget": TARGET_BUDGET,
            "policy_estimand": "selected model minus risk-only expected churn; lower is better",
            "inference": "two-sided 95% percentile intervals over 500 bootstrap replicates",
            "fixed_dgp_realization": True,
        },
        "results_by_split": summaries,
        "acceptance": {
            "bootstrap_robustness_rule": "95% percentile upper bound below zero on both validation and test",
            "bootstrap_robustness_rule_pass": bool(robustness_pass),
            "this_rule_does_not_replace_the_existing_30_seed_student_t_gate": True,
            "automatic_go_promotion": False,
            "phase4_remains_blocked_pending_separate_review": True,
        },
        "limitations": [
            "This bootstrap resamples customers within the existing Phase 1 partitions; it does not represent a newly sourced customer population.",
            "A single fixed treatment-assignment/outcome realization is resampled. The intervals condition on this synthetic DGP realization and do not include fresh assignment/outcome randomization uncertainty.",
            "The experiment is synthetic and cannot establish real retention-campaign effects or economic value.",
            "Capacity is fixed at 7 leaves; the bootstrap does not reselect or retune hyperparameters.",
            "The bootstrap rule is a robustness diagnostic and cannot override the existing Stage C2 NO-GO or authorize Phase 4.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "environment.txt").write_text(
        json.dumps(report["environment"], indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "replicates": BOOTSTRAP_REPLICATES,
        "selected_capacity": SELECTED_CAPACITY,
        "validation_ci95": summaries["val"]["percentile_ci95"],
        "test_ci95": summaries["test"]["percentile_ci95"],
        "bootstrap_robustness_rule_pass": robustness_pass,
        "git_sha": report["git_sha"],
    }, indent=2))


if __name__ == "__main__":
    main()
