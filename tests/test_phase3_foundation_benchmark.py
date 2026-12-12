"""Tests for the CausalPFN validation-only benchmark contract."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.foundation_benchmark import run_causalpfn_benchmark


class FakeCATEEstimator:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, treatment, outcome):
        self.n_train = len(X)
        return self

    def estimate_cate(self, X):
        return np.full(len(X), -0.15, dtype=np.float32)


def _frames(seed=13):
    rng = np.random.default_rng(seed)
    n_train, n_val = 240, 80
    train_x = rng.normal(size=(n_train, 3))
    val_x = rng.normal(size=(n_val, 3))

    def make_frame(X, prefix):
        n = len(X)
        treatment = np.tile([0, 1], n // 2)
        rng.shuffle(treatment)
        outcome = rng.binomial(1, 0.25, n)
        delta = np.full(n, 0.12)
        value = np.full(n, 10.0)
        cost = np.full(n, 0.2)
        return pd.DataFrame({
            "customerID": [f"{prefix}-{i}" for i in range(n)],
            "x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2],
            "A": treatment, "Y": outcome,
            "true_delta_p": delta,
            "true_effect_y1_minus_y0": -delta,
            "true_incremental_net_value": delta * value - cost,
            "synthetic_value_at_risk": value,
            "synthetic_treatment_cost": cost,
        })

    train = make_frame(train_x, "train")
    val = make_frame(val_x, "val")
    historical = train[["customerID", "x0", "x1", "x2"]].copy()
    historical["E"] = rng.binomial(1, 0.3, n_train)
    return {"train": train, "val": val}, historical


def test_causalpfn_benchmark_matches_shared_metrics_and_marks_evidence_limits(tmp_path):
    splits, historical = _frames()
    report = run_causalpfn_benchmark(
        splits,
        historical,
        ["x0", "x1", "x2"],
        capacity_fractions=[0.1, 0.2],
        random_policy_replicates=3,
        estimator_factory=FakeCATEEstimator,
        output_path=tmp_path / "benchmark.json",
    )
    assert report["test_split_evaluated"] is False
    assert report["decision_grade"] is False
    assert report["model_selection_performed"] is False
    result = report["learners"]["causalpfn"]["validation"]
    assert result["effect_metrics"]["cate_rmse_pehe"] >= 0.0
    assert set(result["policy_comparison"]) == {"0.100000", "0.200000"}
    assert "no_action" in result["policy_comparison"]["0.100000"]["policies"]
    assert (tmp_path / "benchmark.json").is_file()


def test_causalpfn_benchmark_rejects_test_split_and_bad_inputs():
    splits, historical = _frames()
    with pytest.raises(ValueError, match="exactly train and val"):
        run_causalpfn_benchmark(
            {**splits, "test": splits["val"]},
            historical,
            ["x0", "x1", "x2"],
            capacity_fractions=[0.1],
            estimator_factory=FakeCATEEstimator,
        )
