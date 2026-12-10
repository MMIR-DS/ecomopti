"""Unit tests for the isolated Phase 3 DGP v2 contract."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase3.dgp_v2 import generate_v2_splits


def _splits(seed=3):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 1200), ("val", 400), ("test", 400)):
        tenure = rng.integers(1, 73, n)
        charges = rng.uniform(20, 120, n)
        monthly = (rng.random(n) < 0.55).astype(float)
        # Historical E is deliberately only a noisy risk label.
        logits = -1.4 - 0.012 * tenure + 0.012 * charges + 0.35 * monthly
        e = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": e,
            "T": tenure,
            "tenure": tenure.astype(float),
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


def _generate(tmp_path, seed=2026, baseline=0.18):
    return generate_v2_splits(
        _splits(), tmp_path, seed=seed, baseline_target=baseline,
        assignment_rate=0.35, harmful_fraction=0.35,
    )


def test_v2_is_reproducible_and_split_schema_is_id_keyed(tmp_path):
    first = _generate(tmp_path / "a", seed=41)
    second = _generate(tmp_path / "b", seed=41)
    for split in ("train", "val", "test"):
        pd.testing.assert_frame_equal(first["splits"][split], second["splits"][split])
        frame = first["splits"][split]
        assert frame["customerID"].is_unique
        assert frame["customerID"].notna().all()
        assert "E" not in frame and "T" not in frame
        assert frame["A"].isin([0, 1]).all()
        assert frame["Y"].isin([0, 1]).all()


def test_truth_sign_units_and_probability_bounds(tmp_path):
    result = _generate(tmp_path)
    for frame in result["splits"].values():
        np.testing.assert_allclose(
            frame["true_effect_y1_minus_y0"],
            frame["true_p1"] - frame["true_p0"],
        )
        np.testing.assert_allclose(
            frame["true_delta_p"], frame["true_p0"] - frame["true_p1"]
        )
        assert frame["true_p0"].between(0.05, 0.35, inclusive="neither").all()
        assert frame["true_p1"].between(0, 1, inclusive="both").all()
        assert frame["true_propensity"].between(0.10, 0.60, inclusive="neither").all()


def test_train_only_baseline_calibration_hits_requested_mean(tmp_path):
    result = _generate(tmp_path, baseline=0.18)
    assert result["splits"]["train"]["true_p0"].mean() == pytest.approx(0.18, abs=1e-6)
    assert result["manifest"]["baseline_risk"]["calibration_method"] == "out_of_fold_train_logit_intercept"
    assert result["manifest"]["baseline_risk"]["probability_bounds"] == [0.05, 0.35]


@pytest.mark.parametrize("baseline", [0.12, 0.18, 0.24])
def test_baseline_sensitivity_scenarios_are_parameterized(tmp_path, baseline):
    result = _generate(tmp_path / str(baseline), baseline=baseline)
    assert result["splits"]["train"]["true_p0"].mean() == pytest.approx(baseline, abs=1e-6)


def test_treatment_is_bernoulli_not_fixed_quota(tmp_path):
    frame = _generate(tmp_path)["splits"]["train"]
    expected = frame["true_propensity"].sum()
    variance = (frame["true_propensity"] * (1 - frame["true_propensity"])).sum()
    assert frame["A"].sum() != round(expected)
    assert abs(frame["A"].sum() - expected) < 6 * np.sqrt(variance)


def test_effect_has_beneficial_and_harmful_customers_without_individual_noise(tmp_path):
    result = _generate(tmp_path)
    train = result["splits"]["train"]
    assert (train["true_delta_p"] > 0).any()
    assert (train["true_delta_p"] < 0).any()
    # Same customer features have exactly the same potential effect across reruns.
    rerun = _generate(tmp_path / "rerun", seed=2026)["splits"]["train"]
    np.testing.assert_array_equal(train["true_delta_p"], rerun["true_delta_p"])


def test_invalid_customer_ids_and_split_feature_drift_fail_closed(tmp_path):
    splits = _splits()
    splits["val"].loc[0, "customerID"] = None
    with pytest.raises(ValueError, match="customerID"):
        generate_v2_splits(splits, tmp_path)
    splits = _splits()
    splits["test"]["leaked_truth"] = 1.0
    with pytest.raises(ValueError, match="schema differs"):
        generate_v2_splits(splits, tmp_path)


def test_two_seed_end_to_end_benchmark_smoke(tmp_path):
    from ecomopti.phase3.benchmark_v2 import run_benchmark

    summary = run_benchmark(
        _splits(),
        tmp_path / "benchmark",
        seeds=2,
        bootstrap_replicates=0,
        random_draws=10,
    )
    metrics = pd.read_csv(tmp_path / "benchmark" / "seed_metrics.csv")
    assert len(metrics) == 8  # 2 seeds x 2 splits x 2 estimators
    assert set(metrics["model"]) == {"s_learner", "dr_learner"}
    assert set(metrics["split"]) == {"val", "test"}
    assert np.isfinite(metrics["cate_rmse"]).all()
    assert np.isfinite(metrics["policy_delta_vs_risk"]).all()
    assert summary["decision"]["seeds"] == 2
    assert summary["decision"]["absolute_net_value_gate"] in {"GO", "NO-GO"}
    assert "true_policy_net_value" in summary["val"]["s_learner"]
    assert summary["decision"]["customer_bootstrap_gate"] == "NO-GO / NOT RUN"
    prediction_path = tmp_path / "benchmark" / "predictions" / "seed_10000_val.csv"
    predictions = pd.read_csv(prediction_path)
    assert predictions["customerID"].is_unique
    assert predictions["customerID"].tolist() == _splits()["val"]["customerID"].tolist()
    assert "s_learner_predicted_delta_p" in predictions
    assert "dr_learner_predicted_delta_p" in predictions
    assert "s_learner_selected" in predictions
    assert not (predictions.loc[predictions["s_learner_selected"], "s_learner_expected_net_value"] <= 0).any()
    assert predictions["s_learner_selected"].sum() <= int(np.floor(len(predictions) * 0.20))
    assert (tmp_path / "benchmark" / "calibration_bins.csv").exists()
    assert (tmp_path / "benchmark" / "subgroup_metrics.csv").exists()
    assert (tmp_path / "benchmark" / "overlap_diagnostics.csv").exists()
    assert {"true_effect_auuc", "true_effect_qini"}.issubset(metrics.columns)


def test_validation_and_test_historical_labels_do_not_change_generated_truth(tmp_path):
    original = _splits()
    changed = _splits()
    changed["val"]["E"] = 1 - changed["val"]["E"]
    changed["test"]["E"] = 1 - changed["test"]["E"]
    first = generate_v2_splits(original, tmp_path / "original", seed=77)
    second = generate_v2_splits(changed, tmp_path / "changed", seed=77)
    for split in ("val", "test"):
        for column in ("true_p0", "true_p1", "true_delta_p", "true_propensity"):
            np.testing.assert_array_equal(
                first["splits"][split][column], second["splits"][split][column]
            )


def test_assignment_rate_outside_bounded_link_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="assignment_rate"):
        generate_v2_splits(_splits(), tmp_path, assignment_rate=0.65)


def test_policy_selector_uses_maximum_capacity_and_no_action_option():
    from ecomopti.phase3.benchmark_v2 import _select

    all_negative = np.array([-4.0, -2.0, -1.0, -0.5])
    assert _select(all_negative, 0.5).sum() == 0
    scores = np.array([-2.0, 0.0, 0.1, 0.5, 2.0, 3.0])
    selected = _select(scores, 0.5)
    assert selected.sum() <= 3
    assert (scores[selected] > 0).all()
    assert selected.tolist() == [False, False, False, True, True, True]
