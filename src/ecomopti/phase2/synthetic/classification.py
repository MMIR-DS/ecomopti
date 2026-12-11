"""Known-truth synthetic churn classification data-generating processes."""
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import (
    GENERATOR_VERSION, SPLIT_NAMES, sha256_file, source_commit,
    stratified_split_indices, write_manifest,
)


def generate_classification_data(
    n=5000, seed=42, intercept=-1.65, noise_sd=0.0,
    scenario="nonlinear_interaction",
):
    """Generate cross-sectional labels with known conditional probabilities."""
    if not isinstance(n, int) or n < 300:
        raise ValueError("n must be an integer >= 300.")
    if not np.isfinite(intercept):
        raise ValueError("intercept must be finite.")
    if not np.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("noise_sd must be finite and non-negative.")
    if scenario not in {"linear", "nonlinear_interaction"}:
        raise ValueError("Unsupported classification scenario.")

    rng = np.random.default_rng(seed)
    x_contract = rng.normal(size=n)
    x_service = rng.normal(size=n)
    x_price = rng.normal(size=n)
    x_tenure = rng.uniform(-1.0, 1.0, size=n)
    x_auto_pay = rng.binomial(1, 0.58, size=n).astype(float)
    x_noise = rng.normal(0.0, noise_sd, size=n)

    latent = (
        0.85 * x_contract - 0.65 * x_service + 0.35 * x_price
        - 0.55 * x_auto_pay + 0.20 * x_tenure + x_noise
    )
    if scenario == "nonlinear_interaction":
        latent += 0.75 * np.square(x_price) - 0.55 * x_contract * x_service
        latent += 0.45 * np.sin(1.5 * x_tenure)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(intercept + latent, -30.0, 30.0)))
    outcomes = rng.binomial(1, probabilities, size=n)

    return pd.DataFrame({
        "customerID": [f"syn-cls-{i:07d}" for i in range(n)],
        "x_contract": x_contract, "x_service": x_service,
        "x_price": x_price, "x_tenure": x_tenure,
        "x_auto_pay": x_auto_pay, "x_noise": x_noise,
        "churn_probability_true": probabilities, "Churn": outcomes.astype(int),
    })


def write_classification_dataset(
    output_dir, n=5000, seed=42, intercept=-1.65,
    noise_sd=0.0, scenario="nonlinear_interaction",
):
    """Generate, stratify and persist train/val/test CSVs plus provenance."""
    output_dir = Path(output_dir)
    frame = generate_classification_data(
        n=n, seed=seed, intercept=intercept, noise_sd=noise_sd, scenario=scenario
    )
    split_indices = stratified_split_indices(frame["Churn"].to_numpy(), seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in SPLIT_NAMES:
        path = output_dir / f"{split}.csv"
        part = frame.iloc[split_indices[split]].reset_index(drop=True)
        part.to_csv(path, index=False)
        files[split] = {
            "path": path.name, "rows": int(len(part)),
            "sha256": sha256_file(path), "churn_rate": float(part["Churn"].mean()),
        }
    manifest = {
        "schema_version": "phase2.synthetic.classification.v1",
        "generator_version": GENERATOR_VERSION,
        "source_commit": source_commit(),
        "generator": "known_conditional_probability_logistic_dgp",
        "scenario": scenario, "seed": int(seed), "n": int(n),
        "parameters": {
            "intercept": float(intercept), "noise_sd": float(noise_sd),
            "split_fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        },
        "feature_columns": [
            "x_contract", "x_service", "x_price", "x_tenure",
            "x_auto_pay", "x_noise",
        ],
        "target": "Churn", "truth_column": "churn_probability_true",
        "files": files,
    }
    write_manifest(output_dir / "manifest.json", manifest)
    return manifest
