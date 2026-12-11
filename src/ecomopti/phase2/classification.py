"""Snapshot churn classification for the public Telco dataset.

This module predicts the current Churn label in a cross-sectional snapshot.
It does not produce a prospective next-month or next-six-month forecast.
"""
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ROOT, SPLITS_DIR, ensure_dirs

logger = logging.getLogger("phase2.classification")
EXCLUDED_COLUMNS = {"E", "T", "customerID", "Churn"}


def _load_split(split):
    path = SPLITS_DIR / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 1 {split} split not found: {path}")
    return pd.read_csv(path)


def _prepare_splits(splits):
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("splits must contain exactly train, val and test.")
    columns, prepared, ids = None, {}, {}
    for name in ("train", "val", "test"):
        frame = splits[name].copy()
        if not {"E", "customerID"}.issubset(frame.columns):
            raise ValueError(f"{name} split requires E and customerID.")
        if frame["customerID"].isna().any() or frame["customerID"].duplicated().any():
            raise ValueError(f"{name} customerID values must be non-null and unique.")
        if frame["E"].isna().any() or not frame["E"].isin([0, 1]).all():
            raise ValueError(f"{name} target E must contain only non-null 0/1 values.")
        feature_columns = [c for c in frame.columns if c not in EXCLUDED_COLUMNS]
        if not feature_columns:
            raise ValueError("No predictive features remain after excluding metadata.")
        if columns is None:
            columns = feature_columns
        elif feature_columns != columns:
            raise ValueError("Feature columns/order differ between Phase 1 splits.")
        X = frame.loc[:, columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} feature matrix contains missing/non-finite values.")
        prepared[name] = (X, frame["E"].astype(int).to_numpy())
        ids[name] = frame["customerID"].astype(str).to_numpy()
    all_ids = np.concatenate(list(ids.values()))
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Customer IDs overlap across train/validation/test splits.")
    for name, (_, y) in prepared.items():
        if len(np.unique(y)) != 2:
            raise ValueError(f"{name} split must contain both churn classes.")
    return prepared, ids, columns


def _expected_calibration_error(y_true, probabilities, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.digitize(probabilities, edges[1:-1], right=False)
    rows, ece = [], 0.0
    for index in range(n_bins):
        mask = bins == index
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        observed = float(y_true[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(confidence - observed)
        rows.append({
            "bin_lower": float(edges[index]), "bin_upper": float(edges[index + 1]),
            "count": int(mask.sum()),
            "mean_predicted_probability": confidence,
            "observed_churn_rate": observed,
        })
    return float(ece), rows


def _metrics(y_true, probabilities, threshold):
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) != len(y_true) or not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities must be finite and aligned.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must lie in [0, 1].")
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    ece, calibration = _expected_calibration_error(y_true, probabilities)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "expected_calibration_error_10_bins": ece,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_bins": calibration,
    }


def _select_f1_threshold(y_true, probabilities):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2.0 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = np.flatnonzero(np.isclose(f1, f1.max()))
    return float(thresholds[best[-1]])


def _model_candidates(seed):
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=seed)),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=200, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=seed,
        ),
    }


def train_telco_classifier(splits, output_dir, random_state=42):
    """Fit candidates on train, select on validation, evaluate winner on test."""
    prepared, ids, features = _prepare_splits(splits)
    X_train, y_train = prepared["train"]
    X_val, y_val = prepared["val"]
    X_test, y_test = prepared["test"]
    candidates = _model_candidates(random_state)
    validation_results, fitted = {}, {}

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        probabilities = estimator.predict_proba(X_val)[:, 1]
        validation_results[name] = {
            "metrics_at_0_5": _metrics(y_val, probabilities, 0.5),
            "pr_auc": float(average_precision_score(y_val, probabilities)),
            "brier_score": float(brier_score_loss(y_val, probabilities)),
        }
        fitted[name] = estimator

    selected_name = sorted(
        candidates,
        key=lambda name: (
            -validation_results[name]["pr_auc"],
            validation_results[name]["brier_score"],
            name,
        ),
    )[0]
    selected_model = fitted[selected_name]
    val_probabilities = selected_model.predict_proba(X_val)[:, 1]
    threshold = _select_f1_threshold(y_val, val_probabilities)
    validation_metrics = _metrics(y_val, val_probabilities, threshold)

    # The held-out test set is evaluated once, after model and threshold selection.
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_metrics = _metrics(y_test, test_probabilities, threshold)

    output_dir = Path(output_dir)
    model_dir, artifact_dir = output_dir / "models", output_dir / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_dir / "churn_classifier.pkl")

    for split, probabilities, y in (
        ("val", val_probabilities, y_val), ("test", test_probabilities, y_test)
    ):
        pd.DataFrame({
            "customerID": ids[split], "observed_churn": y,
            "snapshot_churn_probability": probabilities,
            "model": selected_name, "split": split,
        }).to_csv(artifact_dir / f"churn_predictions_{split}.csv", index=False)

    metrics = {
        "schema_version": "phase2.snapshot_churn_classification.v1",
        "source_commit": os.environ.get("GITHUB_SHA", os.environ.get("SOURCE_COMMIT", "unknown")),
        "target": "current_snapshot_Churn_label",
        "target_interpretation": (
            "Cross-sectional snapshot classification; not a prospective future-churn forecast."
        ),
        "selected_model": selected_name,
        "model_parameters": {
            "logistic_regression": {"C": 1.0, "max_iter": 2000, "scaler": "StandardScaler"},
            "hist_gradient_boosting": {
                "learning_rate": 0.06, "max_iter": 200, "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
            },
        },
        "selection_metric": "validation PR-AUC; Brier score is the tie-break",
        "threshold_selection": "validation maximum F1; highest threshold breaks ties",
        "threshold": threshold,
        "feature_columns": list(features),
        "excluded_columns": sorted(EXCLUDED_COLUMNS),
        "validation_candidates": validation_results,
        "validation_selected_model": validation_metrics,
        "test_selected_model": test_metrics,
        "data_splits": {
            name: {
                "rows": int(len(prepared[name][1])),
                "churn_rate": float(prepared[name][1].mean()),
            }
            for name in ("train", "val", "test")
        },
        "evidence_class": "estimated_from_observed_snapshot",
        "decision_grade": False,
        "limitations": [
            "The Telco data is a cross-sectional snapshot without a prediction timestamp or prospective follow-up.",
            "Scores classify the observed snapshot label and are not validated next-month or next-six-month forecasts.",
            "Prediction is not a treatment effect; these scores do not estimate intervention benefit or ROI.",
        ],
    }
    (model_dir / "churn_classification_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metrics


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ensure_dirs()
    splits = {name: _load_split(name) for name in ("train", "val", "test")}
    result = train_telco_classifier(
        splits, ROOT / "artifacts" / "phase2" / "classification"
    )
    logger.info(
        "Selected %s; validation PR-AUC=%.4f; test PR-AUC=%.4f",
        result["selected_model"],
        result["validation_selected_model"]["pr_auc"],
        result["test_selected_model"]["pr_auc"],
    )


if __name__ == "__main__":
    main()
