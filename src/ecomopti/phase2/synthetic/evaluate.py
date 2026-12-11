"""Evaluate Phase 2 synthetic generators against their known data-generating truth."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv


def _classification_metrics(y, probability, truth_probability):
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier_observed_label": float(brier_score_loss(y, probability)),
        "log_loss_observed_label": float(log_loss(y, probability, labels=[0, 1])),
        "mse_vs_known_conditional_probability": float(
            np.mean(np.square(probability - truth_probability))
        ),
        "mae_vs_known_conditional_probability": float(
            np.mean(np.abs(probability - truth_probability))
        ),
    }


def evaluate_classification(input_dir):
    input_dir = Path(input_dir)
    train = pd.read_csv(input_dir / "train.csv")
    val = pd.read_csv(input_dir / "val.csv")
    test = pd.read_csv(input_dir / "test.csv")
    with (input_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    features = manifest["feature_columns"]
    candidates = {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, C=1.0, random_state=42)),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=200, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42,
        ),
    }
    fitted, validation = {}, {}
    for name, model in candidates.items():
        model.fit(train[features], train["Churn"])
        val_probability = model.predict_proba(val[features])[:, 1]
        validation[name] = _classification_metrics(
            val["Churn"].to_numpy(), val_probability,
            val["churn_probability_true"].to_numpy(),
        )
        fitted[name] = model
    selected = sorted(
        candidates,
        key=lambda name: (
            -validation[name]["pr_auc"],
            validation[name]["mse_vs_known_conditional_probability"],
            name,
        ),
    )[0]
    test_probability = fitted[selected].predict_proba(test[features])[:, 1]
    return {
        "selected_model": selected,
        "selection_rule": "validation PR-AUC; known-probability MSE breaks ties",
        "validation": validation,
        "test_selected_model": _classification_metrics(
            test["Churn"].to_numpy(), test_probability,
            test["churn_probability_true"].to_numpy(),
        ),
        "test_rows": int(len(test)),
        "evidence_class": "synthetic_known_truth",
        "interpretation": "Recovery metrics apply only to this declared synthetic DGP.",
    }


def _survival_target(frame):
    return Surv.from_dataframe(
        event="event_observed", time="time", data=frame
    )


def _survival_metrics(model, test, features, horizons):
    functions = model.predict_survival_function(test[features], return_array=False)
    predictions = np.vstack([
        np.asarray([fn(float(horizon)) for fn in functions], dtype=float)
        for horizon in horizons
    ]).T
    if not np.isfinite(predictions).all() or ((predictions < 0) | (predictions > 1)).any():
        raise ValueError("Synthetic survival model returned invalid probabilities.")
    result = {}
    for horizon_index, horizon in enumerate(horizons):
        truth = test[f"survival_true_{horizon:g}"].to_numpy(dtype=float)
        estimate = predictions[:, horizon_index]
        result[str(horizon)] = {
            "brier_vs_known_conditional_survival": float(np.mean(np.square(estimate - truth))),
            "mae_vs_known_conditional_survival": float(np.mean(np.abs(estimate - truth))),
            "mean_predicted_survival": float(estimate.mean()),
            "mean_true_survival": float(truth.mean()),
        }
    return result


def evaluate_survival(input_dir):
    input_dir = Path(input_dir)
    train = pd.read_csv(input_dir / "train.csv")
    test = pd.read_csv(input_dir / "test.csv")
    with (input_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    features = manifest["feature_columns"]
    horizons = manifest["parameters"]["horizons"]
    y_train = _survival_target(train)
    candidates = {
        "cox_ph": CoxPHSurvivalAnalysis(alpha=0.01),
        "random_survival_forest": RandomSurvivalForest(
            n_estimators=100, min_samples_split=10, min_samples_leaf=5,
            max_features="sqrt", n_jobs=1, random_state=42,
        ),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(train[features], y_train)
        results[name] = _survival_metrics(model, test, features, horizons)
    return {
        "scenario": manifest["scenario"],
        "models": results,
        "test_rows": int(len(test)),
        "test_event_fraction": float(test["event_observed"].mean()),
        "test_censoring_fraction": float(1.0 - test["event_observed"].mean()),
        "evidence_class": "synthetic_known_truth",
        "interpretation": (
            "Brier/MAE compare predicted conditional survival with exact per-row "
            "survival truth from the declared DGP; these are not real Telco metrics."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parents[4] / "artifacts" / "phase2" / "synthetic",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "schema_version": "phase2.synthetic.evaluation.v1",
        "classification": evaluate_classification(args.input_dir / "classification"),
        "survival_ph": evaluate_survival(args.input_dir / "survival_ph"),
        "survival_non_ph": evaluate_survival(args.input_dir / "survival_non_ph"),
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Synthetic model evaluation written to {output_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
