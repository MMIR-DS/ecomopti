"""Known-truth synthetic survival data with censoring and PH/non-PH scenarios."""
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import (
    GENERATOR_VERSION, SPLIT_NAMES, sha256_file, source_commit,
    stratified_split_indices, write_manifest,
)


def _cumulative_hazard(time, x1, x2, x3, scenario, scale, shape):
    time = np.maximum(np.asarray(time, dtype=float), 0.0)
    base = np.power(time / scale, shape)
    if scenario == "weibull_ph":
        linear = 0.75 * x1 - 0.45 * x2 + 0.30 * x3
        return base * np.exp(linear)
    if scenario == "weibull_non_ph":
        return base * np.exp(-0.45 * x2 + 0.30 * x3 + 0.45 * x1 * np.log1p(time))
    raise ValueError("Unsupported survival scenario.")


def _invert_cumulative_hazard(target, x1, x2, x3, scenario, scale, shape):
    """Vectorized bisection inversion of monotone cumulative hazard."""
    lo = np.zeros_like(target, dtype=float)
    hi = np.full_like(target, scale, dtype=float)
    for _ in range(32):
        needs_expand = _cumulative_hazard(hi, x1, x2, x3, scenario, scale, shape) < target
        if not needs_expand.any():
            break
        hi[needs_expand] *= 2.0
    if (_cumulative_hazard(hi, x1, x2, x3, scenario, scale, shape) < target).any():
        raise RuntimeError("Could not bracket all generated event times.")
    for _ in range(70):
        mid = (lo + hi) / 2.0
        below = _cumulative_hazard(mid, x1, x2, x3, scenario, scale, shape) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return (lo + hi) / 2.0


def generate_survival_data(
    n=5000, seed=42, scenario="weibull_ph", scale=18.0,
    shape=1.5, censoring_rate=0.04, horizons=(6.0, 12.0, 24.0),
):
    """Generate event/censoring times and exact conditional survival truth."""
    if not isinstance(n, int) or n < 300:
        raise ValueError("n must be an integer >= 300.")
    if scenario not in {"weibull_ph", "weibull_non_ph"}:
        raise ValueError("Unsupported survival scenario.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite.")
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("shape must be positive and finite.")
    if scenario == "weibull_non_ph" and shape <= 0.45:
        raise ValueError("non-PH scenario requires shape > 0.45 for monotone cumulative hazard.")
    if not np.isfinite(censoring_rate) or censoring_rate <= 0:
        raise ValueError("censoring_rate must be positive and finite.")
    horizons = tuple(float(h) for h in horizons)
    if not horizons or any(not np.isfinite(h) or h <= 0 for h in horizons):
        raise ValueError("horizons must contain positive finite times.")

    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.0, 1.0, size=n)
    x2 = rng.normal(size=n)
    x3 = rng.binomial(1, 0.5, size=n).astype(float)
    target_hazard = -np.log(np.clip(rng.uniform(size=n), 1e-12, 1.0))
    event_time = _invert_cumulative_hazard(
        target_hazard, x1, x2, x3, scenario, scale, shape
    )
    censor_time = rng.exponential(scale=1.0 / censoring_rate, size=n)
    event_observed = (event_time <= censor_time).astype(int)
    observed_time = np.minimum(event_time, censor_time)

    data = {
        "customerID": [f"syn-surv-{i:07d}" for i in range(n)],
        "x1": x1, "x2": x2, "x3": x3,
        "event_time_true": event_time, "censor_time": censor_time,
        "time": observed_time, "event_observed": event_observed,
    }
    for horizon in horizons:
        survival = np.exp(-_cumulative_hazard(
            np.full(n, horizon), x1, x2, x3, scenario, scale, shape
        ))
        data[f"survival_true_{horizon:g}"] = survival
    return pd.DataFrame(data)


def write_survival_dataset(
    output_dir, n=5000, seed=42, scenario="weibull_ph",
    scale=18.0, shape=1.5, censoring_rate=0.04, horizons=(6.0, 12.0, 24.0),
):
    """Generate, stratify by event indicator and persist data/manifests."""
    output_dir = Path(output_dir)
    frame = generate_survival_data(
        n=n, seed=seed, scenario=scenario, scale=scale, shape=shape,
        censoring_rate=censoring_rate, horizons=horizons,
    )
    split_indices = stratified_split_indices(frame["event_observed"].to_numpy(), seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in SPLIT_NAMES:
        path = output_dir / f"{split}.csv"
        part = frame.iloc[split_indices[split]].reset_index(drop=True)
        part.to_csv(path, index=False)
        files[split] = {
            "path": path.name, "rows": int(len(part)),
            "sha256": sha256_file(path),
            "event_fraction": float(part["event_observed"].mean()),
            "censoring_fraction": float(1.0 - part["event_observed"].mean()),
        }
    manifest = {
        "schema_version": "phase2.synthetic.survival.v1",
        "generator_version": GENERATOR_VERSION,
        "source_commit": source_commit(),
        "generator": "weibull_known_cumulative_hazard_with_right_censoring",
        "scenario": scenario, "seed": int(seed), "n": int(n),
        "parameters": {
            "scale": float(scale), "shape": float(shape),
            "censoring_rate": float(censoring_rate), "horizons": list(horizons),
            "split_fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        },
        "feature_columns": ["x1", "x2", "x3"],
        "event_time_column": "event_time_true",
        "observed_time_column": "time",
        "event_indicator_column": "event_observed",
        "truth_columns": [f"survival_true_{h:g}" for h in horizons],
        "files": files,
    }
    write_manifest(output_dir / "manifest.json", manifest)
    return manifest
