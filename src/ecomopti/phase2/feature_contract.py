"""Ordered feature contract shared by Phase 2 survival models."""

import json
from pathlib import Path

EXCLUDED_SURVIVAL_COLUMNS = ("E", "T", "customerID", "tenure")


def survival_feature_frame(df, expected_features=None):
    """Return the model feature matrix, enforcing persisted column order."""
    X = df.drop(columns=list(EXCLUDED_SURVIVAL_COLUMNS), errors="ignore")
    if X.empty:
        raise ValueError("Survival feature matrix is empty.")
    if X.columns.duplicated().any():
        raise ValueError("Survival feature matrix contains duplicate columns.")
    if expected_features is not None:
        expected = list(expected_features)
        missing = [name for name in expected if name not in X.columns]
        unexpected = [name for name in X.columns if name not in expected]
        if missing or unexpected:
            raise ValueError(
                "Survival feature schema mismatch: "
                f"missing={missing}, unexpected={unexpected}"
            )
        X = X.loc[:, expected]
    if any(name in X.columns for name in EXCLUDED_SURVIVAL_COLUMNS):
        raise ValueError("Outcome, duration, ID, and raw tenure must not be model features.")
    return X


def save_feature_contract(models_dir, model_name, feature_names):
    """Persist the exact ordered feature names used to fit a model."""
    path = Path(models_dir) / f"{model_name}_features.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_name, "features": list(feature_names)}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_feature_contract(models_dir, model_name):
    """Load a fitted model's feature names; fail if provenance is absent."""
    path = Path(models_dir) / f"{model_name}_features.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature contract missing for {model_name}: {path}. Retrain the model."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features")
    if not isinstance(features, list) or not features or not all(
        isinstance(item, str) and item for item in features
    ):
        raise ValueError(f"Invalid feature contract in {path}.")
    if len(features) != len(set(features)):
        raise ValueError(f"Duplicate feature names in {path}.")
    return features
