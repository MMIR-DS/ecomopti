"""Shared deterministic utilities for Phase 2 synthetic generators."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

GENERATOR_VERSION = "0.1.0"
SPLIT_NAMES = ("train", "val", "test")


def source_commit():
    """Return CI-provided source revision when available."""
    return os.environ.get("GITHUB_SHA", os.environ.get("SOURCE_COMMIT", "unknown"))


def stratified_split_indices(y, seed):
    """Return disjoint 70/15/15 indices while preserving class proportions."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts.min() < 8:
        raise ValueError(
            "Stratified 70/15/15 splitting requires at least 8 rows per class."
        )
    indices = np.arange(len(y))
    train_idx, holdout_idx = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=y
    )
    val_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.50, random_state=seed + 1,
        stratify=y[holdout_idx],
    )
    result = {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }
    combined = np.concatenate(list(result.values()))
    if len(combined) != len(indices) or len(np.unique(combined)) != len(indices):
        raise RuntimeError("Synthetic split indices are not a disjoint partition.")
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
