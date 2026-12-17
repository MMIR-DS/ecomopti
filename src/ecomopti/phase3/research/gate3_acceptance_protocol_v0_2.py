"""Gate 3 v0.2 acceptance calculations.

These helpers calculate exact binomial operating thresholds and Holm-adjusted
one-sided tests for positive mean selected-policy value. They do not execute
the acceptance study or authorize a Gate 3 decision.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.stats import beta, t


def minimum_coverage_successes(
    n: int,
    *,
    family_size: int,
    family_alpha: float = 0.05,
    lower_bound_floor: float = 0.90,
) -> tuple[int, float]:
    """Return minimum successes and exact one-sided CP lower limit."""
    _validate_common(n, family_size, family_alpha)
    if not 0.0 < lower_bound_floor < 1.0:
        raise ValueError("lower_bound_floor must be between 0 and 1")
    alpha = family_alpha / family_size
    for successes in range(n + 1):
        lower = 0.0 if successes == 0 else float(
            beta.ppf(alpha, successes, n - successes + 1)
        )
        if lower >= lower_bound_floor:
            return successes, lower
    raise ValueError("No attainable success count meets the requested floor")


def maximum_false_actions(
    n: int,
    *,
    family_size: int,
    family_alpha: float = 0.05,
    upper_bound_ceiling: float = 0.05,
) -> tuple[int, float]:
    """Return maximum events and exact one-sided CP upper limit."""
    _validate_common(n, family_size, family_alpha)
    if not 0.0 < upper_bound_ceiling < 1.0:
        raise ValueError("upper_bound_ceiling must be between 0 and 1")
    alpha = family_alpha / family_size
    best: tuple[int, float] | None = None
    for events in range(n + 1):
        upper = 1.0 if events == n else float(
            beta.ppf(1.0 - alpha, events + 1, n - events)
        )
        if upper <= upper_bound_ceiling:
            best = (events, upper)
        else:
            break
    if best is None:
        raise ValueError("No attainable event count meets the requested ceiling")
    return best


def holm_adjusted_positive_mean_tests(
    samples: Iterable[Iterable[float]],
    *,
    family_alpha: float = 0.05,
) -> list[dict[str, float | int | bool]]:
    """Test each mean > 0 using one-sided Student-t tests and Holm adjustment.

    Each input iterable is replicate-level selected-policy net value for one
    prespecified positive-effect mechanism. The returned list preserves input
    order and includes raw and Holm-adjusted p-values. This is a Monte Carlo
    operating-characteristic test, not a customer-level confidence interval.
    """
    if not 0.0 < family_alpha < 1.0:
        raise ValueError("family_alpha must be between 0 and 1")

    rows: list[dict[str, float | int | bool]] = []
    for sample in samples:
        values = np.asarray(list(sample), dtype=float)
        if values.ndim != 1 or values.size < 2:
            raise ValueError("Each mechanism requires at least two replicate values")
        if not np.all(np.isfinite(values)):
            raise ValueError("Replicate values must all be finite")
        n = int(values.size)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        if sd == 0.0:
            p_value = 0.0 if mean > 0.0 else (1.0 if mean < 0.0 else 0.5)
        else:
            statistic = mean / (sd / np.sqrt(n))
            p_value = float(t.sf(statistic, df=n - 1))
        rows.append(
            {
                "n": n,
                "mean": mean,
                "standard_deviation": sd,
                "monte_carlo_standard_error": sd / np.sqrt(n),
                "one_sided_p_value": p_value,
            }
        )

    order = sorted(range(len(rows)), key=lambda index: rows[index]["one_sided_p_value"])
    adjusted = [1.0] * len(rows)
    running_max = 0.0
    count = len(rows)
    for rank, index in enumerate(order):
        raw = float(rows[index]["one_sided_p_value"])
        candidate = min(1.0, (count - rank) * raw)
        running_max = max(running_max, candidate)
        adjusted[index] = running_max

    for index, row in enumerate(rows):
        row["holm_adjusted_p_value"] = adjusted[index]
        row["positive_value_demonstrated"] = adjusted[index] <= family_alpha
    return rows


def _validate_common(n: int, family_size: int, family_alpha: float) -> None:
    if n < 1:
        raise ValueError("n must be positive")
    if family_size < 1:
        raise ValueError("family_size must be positive")
    if not 0.0 < family_alpha < 1.0:
        raise ValueError("family_alpha must be between 0 and 1")
