"""Tests for the split-stratified customer bootstrap protocol."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.stage_c3_customer_bootstrap import (
    percentile_summary,
    primary_bootstrap_rule_pass,
    resample_split,
)


def test_resample_split_preserves_size_and_samples_with_replacement():
    frame = pd.DataFrame({
        "customerID": [f"c{i}" for i in range(100)],
        "feature": np.arange(100),
    })
    sample = resample_split(frame, np.random.default_rng(11))
    assert len(sample) == len(frame)
    assert sample["customerID"].nunique() < len(frame)
    assert set(sample["customerID"]).issubset(set(frame["customerID"]))


def test_resample_split_rejects_empty_or_missing_id():
    with pytest.raises(ValueError, match="customerID"):
        resample_split(pd.DataFrame({"x": [1, 2]}), np.random.default_rng(1))
    with pytest.raises(ValueError, match="non-empty"):
        resample_split(pd.DataFrame({"customerID": []}), np.random.default_rng(1))


def test_percentile_summary_reports_interval_and_fraction():
    result = percentile_summary([-0.4, -0.3, -0.2, -0.1, 0.0])
    assert result["replicates"] == 5
    assert result["percentile_ci95"][0] <= result["median"] <= result["percentile_ci95"][1]
    assert result["fraction_below_zero"] == pytest.approx(0.8)


def test_percentile_summary_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        percentile_summary([-0.1, np.nan])


def test_bootstrap_rule_requires_both_splits_to_pass():
    passing = {"percentile_ci95": [-0.4, -0.1]}
    failing = {"percentile_ci95": [-0.3, 0.01]}
    assert primary_bootstrap_rule_pass(passing, passing)
    assert not primary_bootstrap_rule_pass(passing, failing)
    assert not primary_bootstrap_rule_pass(failing, passing)
