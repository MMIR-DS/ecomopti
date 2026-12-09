"""Repeated-seed stress test with beneficial, null, and harmful treatment subgroups."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from ecomopti.phase3.config import ARTIFACTS_DIR
from ecomopti.phase3.generate_semi_synthetic import generate_split
from ecomopti.phase3.benchmark_multiseed import (
    SEEDS, _fit_models, _features, _predict, _summary, _sha256
)


def main():
    root = Path(__file__).resolve().parents[3]
    split_frames = {s: pd.read_csv(root / "data" / "splits" / (s + ".csv"))
                    for s in ("train", "val", "test")}
    rows, feature_order = [], None
    group_counts = None
    for seed in SEEDS:
        generated = {split: generate_split(frame, split, seed + offset * 10000,
                                            response_scenario="mixed")
                     for offset, (split, frame) in enumerate(split_frames.items())}
        if group_counts is None:
            train = generated["train"]
            sec = train["OnlineSecurity_No"].to_numpy(bool)
            monthly = train["Contract_Month-to-month"].to_numpy(bool)
            beneficial = (~sec) & (~monthly)
            harmful = sec & monthly
            neutral = ~(beneficial | harmful)
            group_counts = {"beneficial": int(beneficial.sum()),
                            "null": int(neutral.sum()), "harmful": int(harmful.sum())}
        train = generated["train"]
        features, s_model, dr_model, _ = _fit_models(train, seed)
        if feature_order is None:
            feature_order = features
        elif features != feature_order:
            raise ValueError("Feature schema/order changed across replications.")
        for split in ("val", "test"):
            frame = generated[split]
            X = _features(frame, features)
            pred_s, pred_dr = _predict(s_model, dr_model, X)
            for model, pred in (("s_learner", pred_s), ("dr_learner", pred_dr)):
                result = __import__("ecomopti.phase3.metrics_uplift", fromlist=["evaluate_cate_and_policy"]).evaluate_cate_and_policy(
                    pred, frame.p0_churn, frame.p1_churn, target_fraction=.20,
                    random_repeats=100, random_state=seed + 7)
                rows.append({"seed": seed, "split": split, "model": model,
                    "pehe": result["pehe"],
                    "normalized_pehe": result["pehe_normalized_by_true_std"],
                    "rank_spearman": result["cate_rank_spearman"],
                    "model_policy": result["model_expected_churn_rate"],
                    "risk_only_policy": result["risk_only_expected_churn_rate"],
                    "oracle_policy": result["oracle_expected_churn_rate"],
                    "policy_delta_vs_risk_only": result["model_policy_regret_vs_risk_only"],
                    "policy_regret_vs_oracle": result["policy_regret_vs_oracle"]})
    details = pd.DataFrame(rows)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(ARTIFACTS_DIR / "mixed_multiseed_results.csv", index=False)
    grouped = {}
    for (model, split), group in details.groupby(["model", "split"]):
        grouped[model + "_" + split] = _summary(
            group.drop(columns=["seed", "model", "split"]).to_dict("records"))
    source = root / "data" / "raw" / "telco.csv"
    report = {
        "purpose": "Stage C2 heterogeneous-response stress scenario; synthetic only",
        "response_scenario": "beneficial/null/harmful subgroups from pre-treatment covariates",
        "group_definition": {
            "beneficial": "OnlineSecurity_No=0 and Contract_Month-to-month=0; relative churn reduction +0.30",
            "null": "all remaining customers outside the harmful subgroup; relative churn reduction 0",
            "harmful": "OnlineSecurity_No=1 and Contract_Month-to-month=1; relative churn reduction -0.20"
        },
        "group_counts_first_train_split": group_counts,
        "seeds": list(SEEDS), "n_seeds": len(SEEDS),
        "fixed_model_parameters": {"max_iter": 100, "learning_rate": 0.06,
            "max_leaf_nodes": 15, "min_samples_leaf": 25, "l2_regularization": 1.0},
        "assignment_and_outcome_randomized_per_seed": True,
        "feature_contract": feature_order,
        "source_data_sha256": _sha256(source),
        "git_sha": os.environ.get("GITHUB_SHA"),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "metrics": grouped,
        "acceptance_policy": {
            "primary": "S-Learner policy delta vs risk-only upper 95% CI below zero on validation and test",
            "secondary": "CATE rank correlation lower 95% CI above zero and finite PEHE",
            "guardrail": "Do not promote if policy is worse than risk-only",
            "status": "computed_not_automatically_promoted"
        }
    }
    (ARTIFACTS_DIR / "mixed_multiseed_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
