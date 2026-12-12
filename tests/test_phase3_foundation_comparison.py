"""Tests for the six-model side-by-side Phase 3 comparison."""
import numpy as np

from ecomopti.phase3.research.comparison import run_meta_and_causalpfn_comparison


class FakeCATEEstimator:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, treatment, outcome):
        return self

    def estimate_cate(self, X):
        return np.full(len(X), -0.1, dtype=np.float32)


def _inputs(seed=41):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 600), ("val", 180)):
        X = rng.normal(size=(n, 4))
        A = rng.binomial(1, 0.5, n)
        Y = rng.binomial(1, 0.28, n)
        delta = np.full(n, 0.10)
        value = np.full(n, 8.0)
        cost = np.full(n, 0.2)
        import pandas as pd
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "f0": X[:, 0], "f1": X[:, 1], "f2": X[:, 2], "f3": X[:, 3],
            "A": A, "Y": Y,
            "true_delta_p": delta,
            "true_effect_y1_minus_y0": -delta,
            "true_incremental_net_value": delta * value - cost,
            "synthetic_value_at_risk": value,
            "synthetic_treatment_cost": cost,
        })
    historical = result["train"][["customerID", "f0", "f1", "f2", "f3"]].copy()
    historical["E"] = rng.binomial(1, 0.3, len(historical))
    return result, historical


def test_comparison_runs_all_six_estimators_on_same_validation_contract(tmp_path):
    splits, historical = _inputs()
    report = run_meta_and_causalpfn_comparison(
        splits,
        historical,
        ["f0", "f1", "f2", "f3"],
        capacity_fractions=[0.1],
        random_seed=11,
        model_seed=7,
        random_policy_replicates=2,
        n_splits=3,
        estimator_factory=FakeCATEEstimator,
        output_path=tmp_path / "six_models.json",
    )
    assert report["comparison_models"] == ["s", "t", "x", "r", "dr", "causalpfn"]
    assert set(report["learners"]) == set(report["comparison_models"])
    assert report["test_split_evaluated"] is False
    assert report["decision_grade"] is False
    assert report["foundation_model_metadata"]["causalpfn"]["model_seed_axis"] == "not_applicable_pretrained_model"
    assert (tmp_path / "six_models.json").is_file()
