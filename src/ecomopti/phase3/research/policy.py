"""Deterministic fractional top-k policy weights for tied scores.

Weights represent expected inclusion under uniform randomization among
customers tied at the capacity cutoff. They sum exactly to k and avoid
row-order-dependent tie breaking in policy-value calculations.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


def fractional_top_k_weights(scores, k: int, *, largest: bool = False) -> np.ndarray:
    """Return inclusion weights for exactly k expected selections."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Policy scores must be non-empty and finite.")
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= int(k) <= len(values):
        raise ValueError("k must be an integer between 1 and the number of scores.")

    ordered = -values if largest else values
    cutoff = np.partition(ordered, int(k) - 1)[int(k) - 1]
    strictly_better = ordered < cutoff
    tied = ordered == cutoff
    remaining = int(k) - int(strictly_better.sum())

    weights = strictly_better.astype(float)
    weights[tied] = remaining / int(tied.sum())
    return weights
