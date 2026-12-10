"""Independent Stage C3 capacity selection and 30-seed confirmation.

Capacity selection uses its own 30 validation randomization seeds. A disjoint
30-seed confirmation set evaluates the selected capacity on both validation
and locked test splits. No test outcomes are accessed during selection.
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
from scipy.stats import t

from ecomopti.phase3.config import META_COLUMNS, ROOT
from ecomopti.phase3.generate_semi_synthetic import generate_split
from ecomopti.phase3.stage_c3_experiments import (
    BASE_PARAMS,
    _fit_s_learner,
    _predict_s_learner,
    evaluate_policy_budgets,
)

SELECTION_SEEDS = tuple(range(4000, 4030))
CONFIRMATION_SEEDS = tuple(range(5000, 5030))
CAPACITIES = (7, 15, 31)
TARGET_BUDGET = 0.20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def student_t_interval(values: list[float] | np.ndarray) -> dict:
    """Two-sided 95% Student-t interval over independent randomization seeds."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite seed-level values are required.")
    n = int(len(values))
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {
        "n_seeds": n,
        "mean": mean,
        "sd": sd,
        "ci95_student_t": [mean - half_width, mean + half_width],
    }


def select_capacity_from_validation(selection_rows: list[dict]) -> tuple[int, dict]:
    """Choose the lowest mean validation policy delta; deterministic tie-break."""
    frame = pd.DataFrame(selection_rows)
    required = {"capacity", "seed", "model_minus_risk"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Selection rows must include capacity, seed, and model_minus_risk.")
    if not np.isfinite(frame["model_minus_risk"].to_numpy(dtype=float)).all():
        raise ValueError("Capacity-selection policy deltas must be finite.")
    seed_sets = [set(g["seed"].tolist()) for _, g in frame.groupby("capacity")]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError("Every capacity must be evaluated on the same selection seeds.")
    means = {
        int(capacity): float(group["model_minus_risk"].mean())
        for capacity, group in frame.groupby("capacity")
    }
    if set(means) != set(CAPACITIES):
        raise ValueError("Selection must include every predeclared capacity.")
    selected = min(CAPACITIES, key=lambda capacity: (means[capacity], capacity))
    return int(selected), means


def primary_policy_rule_pass(validation: dict, test: dict) -> bool:
    """Original gate: 95% upper bound below zero on both validation and test."""
    return (
        validation["model_minus_risk"]["ci95_student_t"][1] < 0.0
        and test["model_minus_risk"]["ci95_student_t"][1] < 0.0
    )


def _generate_frames(split_frames: dict[str, pd.DataFrame], seed: int) -> dict[str, pd.DataFrame]:
    return {
        split: generate_split(frame, split, seed + offset * 10000)
        for offset, (split, frame) in enumerate(split_frames.items())
    }


def _summarize_split(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    output = {}
    for column in (
        "model_minus_risk",
        "model_expected_churn",
        "risk_only_expected_churn",
        "random_expected_churn",
        "oracle_expected_churn",
        "cate_rank_spearman",
        "pehe",
    ):
        output[column] = student_t_interval(frame[column].to_numpy(dtype=float))
    output["seeds_favoring_model"] = int((frame["model_minus_risk"] < 0).sum())
    output["all_seed_values_finite"] = bool(
        np.isfinite(frame[["model_minus_risk", "cate_rank_spearman", "pehe"]].to_numpy()).all()
    )
    return output


def main() -> None:
    split_frames = {
        split: pd.read_csv(ROOT / "data" / "splits" / (split + ".csv"))
        for split in ("train", "val")
    }
    raw_path = ROOT / "data" / "raw" / "telco.csv"
    if not raw_path.exists():
        raise FileNotFoundError("Stage C3 confirmation requires Phase 1 source data.")

    selection_rows: list[dict] = []
    feature_names = None

    # Phase A: select capacity using only validation outcomes from a dedicated
    # seed set. Test rows are not generated or read in this phase.
    for seed in SELECTION_SEEDS:
        train = generate_split(split_frames["train"], "train", seed)
        val = generate_split(split_frames["val"], "val", seed + 10000)
        current_features = [c for c in train.columns if c not in META_COLUMNS]
        if feature_names is None:
            feature_names = current_features
        elif current_features != feature_names:
            raise ValueError("Feature schema/order changed across selection seeds.")
        for capacity in CAPACITIES:
            model = _fit_s_learner(train, feature_names, seed + 30, capacity)
            prediction = _predict_s_learner(model, val, feature_names)
            policy = evaluate_policy_budgets(
                prediction,
                val["p0_churn"].to_numpy(float),
                val["p1_churn"].to_numpy(float),
                budgets=(TARGET_BUDGET,),
            )[0]
            selection_rows.append({
                "seed": int(seed),
                "capacity": int(capacity),
                "split": "validation_selection",
                "budget": TARGET_BUDGET,
                "model_minus_risk": float(policy["model_minus_risk"]),
            })

    selected_capacity, selection_means = select_capacity_from_validation(selection_rows)

    # Load the test split only after capacity selection has been finalized.
    split_frames["test"] = pd.read_csv(ROOT / "data" / "splits" / "test.csv")

    # Phase B: independent confirmation. The selected capacity is frozen.
    # Each confirmation seed evaluates validation and test; test never affects
    # capacity selection or any model/hyperparameter choice.
    confirmation_rows: list[dict] = []
    for seed in CONFIRMATION_SEEDS:
        generated = _generate_frames(split_frames, seed)
        train = generated["train"]
        current_features = [c for c in train.columns if c not in META_COLUMNS]
        if current_features != feature_names:
            raise ValueError("Feature schema/order changed in confirmation.")
        model = _fit_s_learner(train, feature_names, seed + 30, selected_capacity)
        for split in ("val", "test"):
            frame = generated[split]
            prediction = _predict_s_learner(model, frame, feature_names)
            policy = evaluate_policy_budgets(
                prediction,
                frame["p0_churn"].to_numpy(float),
                frame["p1_churn"].to_numpy(float),
                budgets=(TARGET_BUDGET,),
            )[0]
            confirmation_rows.append({
                "seed": int(seed),
                "selected_capacity": int(selected_capacity),
                "split": split,
                "budget": TARGET_BUDGET,
                **policy,
            })

    confirmation = pd.DataFrame(confirmation_rows)
    summaries = {
        split: _summarize_split(
            confirmation[confirmation["split"] == split].to_dict("records")
        )
        for split in ("val", "test")
    }
    primary_pass = primary_policy_rule_pass(summaries["val"], summaries["test"])
    secondary_pass = all(
        summaries[split]["cate_rank_spearman"]["ci95_student_t"][0] > 0.0
        and summaries[split]["all_seed_values_finite"]
        for split in ("val", "test")
    )

    output_dir = ROOT / "artifacts" / "phase3" / "stage_c3_confirmation"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selection_rows).to_csv(output_dir / "capacity_selection.csv", index=False)
    confirmation.to_csv(output_dir / "confirmation_results.csv", index=False)

    report = {
        "stage": "C3 independent capacity confirmation",
        "scientific_status": "confirmatory randomization-seed study; fixed covariate sample",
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
            "selection_seeds": list(SELECTION_SEEDS),
            "confirmation_seeds": list(CONFIRMATION_SEEDS),
            "selection_and_confirmation_seeds_disjoint": not bool(
                set(SELECTION_SEEDS) & set(CONFIRMATION_SEEDS)
            ),
            "n_capacity_selection_seeds": len(SELECTION_SEEDS),
            "n_confirmation_seeds_per_split": len(CONFIRMATION_SEEDS),
            "predeclared_capacities": list(CAPACITIES),
            "capacity_selection_rule": (
                "minimum mean validation model-minus-risk-only expected churn "
                "at 20%; deterministic lower-capacity tie-break"
            ),
            "confirmation": (
                "freeze selected capacity; fit on confirmation-seed training data; "
                "evaluate both validation and locked test at 20%"
            ),
            "fixed_phase1_covariate_splits": True,
            "model_parameters": dict(BASE_PARAMS, max_leaf_nodes=selected_capacity),
            "target_budget": TARGET_BUDGET,
            "interval": "two-sided 95% Student-t over 30 independent randomization seeds",
        },
        "selected_capacity": int(selected_capacity),
        "selection_mean_validation_policy_delta": {
            str(capacity): value for capacity, value in selection_means.items()
        },
        "confirmation_by_split": summaries,
        "acceptance": {
            "primary_rule": (
                "selected model minus risk-only 20% expected churn must have "
                "95% Student-t upper confidence bound below zero on both validation and test"
            ),
            "primary_policy_rule_pass": bool(primary_pass),
            "secondary_rank_and_finite_pehe_rule_pass": bool(secondary_pass),
            "overall_evidence_supports_primary_gate": bool(primary_pass and secondary_pass),
            "automatic_go_promotion": False,
            "phase4_remains_blocked_pending_separate_review": True,
        },
        "limitations": [
            "Capacity selection and confirmation use disjoint randomization seed sets, preventing reuse of selection outcomes in the confirmatory intervals.",
            "The same fixed Phase 1 covariate rows are reused; intervals quantify treatment/outcome randomization variability conditional on this sample.",
            "This experiment does not establish uncertainty over independently sampled customer populations or alternative DGPs.",
            "All outcomes and policy values are synthetic expected churn probabilities, not observed campaign effects, revenue, CLV, contribution margin, or ROI.",
            "Passing the numerical rule is evidence for this synthetic benchmark only and does not authorize Phase 4 or production use.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "environment.txt").write_text(
        json.dumps(report["environment"], indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "selection_rows": len(selection_rows),
        "confirmation_rows": len(confirmation_rows),
        "selected_capacity": selected_capacity,
        "primary_policy_rule_pass": primary_pass,
        "secondary_rank_and_finite_pehe_rule_pass": secondary_pass,
        "git_sha": report["git_sha"],
    }, indent=2))


if __name__ == "__main__":
    main()
