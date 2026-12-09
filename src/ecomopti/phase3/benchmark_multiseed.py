"""Repeated-seed Stage C2 validation on fixed covariates and randomized assignments/outcomes."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from ecomopti.phase3.config import META_COLUMNS, RANDOM_STATE, PROCESSED_DIR, ARTIFACTS_DIR
from ecomopti.phase3.generate_semi_synthetic import generate_split
from ecomopti.phase3.train_uplift import cross_fitted_dr_pseudo_outcome
from ecomopti.phase3.metrics_uplift import evaluate_cate_and_policy


SEEDS = tuple(range(1000, 1030))
MODEL_PARAMS = {"max_iter": 100, "learning_rate": 0.06, "max_leaf_nodes": 15,
                "min_samples_leaf": 25, "l2_regularization": 1.0}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _features(frame, ordered_features):
    return frame.loc[:, ordered_features].to_numpy(dtype=float)


def _fit_models(train, seed):
    features = [c for c in train.columns if c not in META_COLUMNS]
    X = _features(train, features)
    A, Y = train.A.to_numpy(int), train.Y.to_numpy(int)
    s_model = HistGradientBoostingRegressor(**MODEL_PARAMS, random_state=seed)
    s_model.fit(np.column_stack([X, A]), Y)
    dr_score, dr_diag = cross_fitted_dr_pseudo_outcome(X, A, Y, n_splits=5,
                                                        random_state=seed + 100)
    dr_model = HistGradientBoostingRegressor(**MODEL_PARAMS, random_state=seed + 1)
    dr_model.fit(X, dr_score)
    return features, s_model, dr_model, dr_diag


def _predict(s_model, dr_model, X):
    s = s_model.predict(np.column_stack([X, np.ones(len(X))])) - s_model.predict(
        np.column_stack([X, np.zeros(len(X))]))
    return s, dr_model.predict(X)


def _summary(rows):
    frame = pd.DataFrame(rows)
    metrics = [c for c in frame.columns if c not in ("seed", "model", "split")]
    output = {}
    for metric in metrics:
        values = frame[metric].to_numpy(float)
        mean = float(values.mean())
        sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        half = 1.96 * sd / np.sqrt(len(values))
        output[metric] = {"mean": mean, "sd": sd,
                          "ci95_normal_approx": [float(mean - half), float(mean + half)],
                          "n_seeds": int(len(values))}
    return output


def main():
    root = Path(__file__).resolve().parents[3]
    split_frames = {s: pd.read_csv(root / "data" / "splits" / (s + ".csv"))
                    for s in ("train", "val", "test")}
    feature_order = None
    rows = []
    for seed in SEEDS:
        generated = {split: generate_split(frame, split, seed + offset * 10000)
                     for offset, (split, frame) in enumerate(split_frames.items())}
        train = generated["train"]
        features, s_model, dr_model, dr_diag = _fit_models(train, seed)
        if feature_order is None:
            feature_order = features
        elif features != feature_order:
            raise ValueError("Feature schema/order changed across replications.")
        for split in ("val", "test"):
            frame = generated[split]
            X = _features(frame, features)
            pred_s, pred_dr = _predict(s_model, dr_model, X)
            for model, pred in (("s_learner", pred_s), ("dr_learner", pred_dr)):
                result = evaluate_cate_and_policy(pred, frame.p0_churn, frame.p1_churn,
                    target_fraction=.20, random_repeats=100, random_state=seed + 7)
                rows.append({"seed": seed, "split": split, "model": model,
                    "pehe": result["pehe"],
                    "normalized_pehe": result["pehe_normalized_by_true_std"],
                    "rank_spearman": result["cate_rank_spearman"],
                    "model_policy": result["model_expected_churn_rate"],
                    "risk_only_policy": result["risk_only_expected_churn_rate"],
                    "oracle_policy": result["oracle_expected_churn_rate"],
                    "policy_delta_vs_risk_only": result["model_policy_regret_vs_risk_only"],
                    "policy_regret_vs_oracle": result["policy_regret_vs_oracle"],
                })
    details = pd.DataFrame(rows)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(ARTIFACTS_DIR / "multiseed_results.csv", index=False)
    grouped = {}
    for (model, split), group in details.groupby(["model", "split"]):
        grouped[model + "_" + split] = _summary(group.drop(columns=["seed", "model", "split"]).to_dict("records"))
    # Paired comparisons use same seed/split and are summarized separately.
    paired = {}
    for split in ("val", "test"):
        s = details[(details.model == "s_learner") & (details.split == split)].set_index("seed")
        d = details[(details.model == "dr_learner") & (details.split == split)].set_index("seed")
        paired["s_minus_dr_" + split] = _summary((s[["pehe", "policy_delta_vs_risk_only"]] -
            d[["pehe", "policy_delta_vs_risk_only"]]).reset_index(drop=True).to_dict("records"))
    source = root / "data" / "raw" / "telco.csv"
    report = {
        "purpose": "Stage C2 synthetic estimator stability; not real campaign effect evidence",
        "seeds": list(SEEDS), "n_seeds": len(SEEDS),
        "fixed_model_parameters": MODEL_PARAMS,
        "assignment_and_outcome_randomized_per_seed": True,
        "same_seed_used_for_paired_model_comparison": True,
        "feature_contract": feature_order,
        "source_data_sha256": _sha256(source),
        "git_sha": os.environ.get("GITHUB_SHA"),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "metrics": grouped, "paired_model_differences": paired,
        "acceptance_policy": {
            "primary": "S-Learner policy delta vs risk-only must have upper 95% CI below zero on both validation and test",
            "secondary": "CATE rank correlation lower 95% CI above zero and PEHE finite on both splits",
            "guardrail": "No model may be promoted if its test policy delta is worse than risk-only",
            "status": "computed_not_automatically_promoted"
        }
    }
    (ARTIFACTS_DIR / "multiseed_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
