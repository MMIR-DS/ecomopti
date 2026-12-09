"""Leakage-free Phase 3 split loader with ordered feature-contract validation."""
import json
import numpy as np
import pandas as pd
from ecomopti.phase3.config import DGP_VERSION, META_COLUMNS, PROCESSED_DIR

def load_feature_contract():
    path = PROCESSED_DIR / "feature_contract.json"
    if not path.exists():
        raise FileNotFoundError("Phase 3 feature contract missing; regenerate DGP artifacts.")
    contract = json.loads(path.read_text(encoding="utf-8"))
    features = contract.get("features")
    if contract.get("dgp_version") != DGP_VERSION or not isinstance(features, list) or not features:
        raise ValueError("Invalid or unsupported Phase 3 feature contract.")
    if len(features) != len(set(features)) or set(features).intersection(META_COLUMNS):
        raise ValueError("Feature contract contains duplicates or causal truth leakage.")
    return features

def load_processed_split(split):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val, or test.")
    path = PROCESSED_DIR / (split + "_uplift.csv")
    if not path.exists():
        raise FileNotFoundError("Missing Phase 3 split: {}".format(path))
    frame = pd.read_csv(path)
    features = load_feature_contract()
    if frame.empty or set(frame.dgp_version.unique()) != {DGP_VERSION}:
        raise ValueError("Split DGP version does not match the current contract.")
    missing = [c for c in features if c not in frame]
    unexpected = [c for c in frame if c not in features and c not in META_COLUMNS]
    if missing or unexpected:
        raise ValueError("Feature schema mismatch: missing={}, unexpected={}".format(missing, unexpected))
    X = frame.loc[:, features].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite model features.")
    required = ("A", "Y", "true_propensity", "p0_churn", "p1_churn", "tau_cate_churn", "absolute_churn_reduction")
    if any(c not in frame for c in required):
        raise ValueError("Missing potential-outcome or assignment truth columns.")
    return {"X": X, "A": frame.A.to_numpy(int), "Y": frame.Y.to_numpy(int),
            "propensity": frame.true_propensity.to_numpy(float),
            "meta": {c: frame[c].to_numpy(float) for c in
                     ("p0_churn", "p1_churn", "tau_cate_churn", "absolute_churn_reduction")}}
