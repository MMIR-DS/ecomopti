"""Tests for isolated Phase 3 DGP and policy-evaluation foundations."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.dgp_v2 import generate_v2_splits
from ecomopti.phase3.research.dgp_v3 import generate_v3_splits
from ecomopti.phase3.research.policy import fractional_top_k_weights


def _splits(seed=3):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 1200), ("val", 400), ("test", 400)):
        tenure = rng.integers(1, 73, n)
        charges = rng.uniform(20, 120, n)
        monthly = (rng.random(n) < 0.55).astype(float)
        logits = -1.4 - 0.012 * tenure + 0.012 * charges + 0.35 * monthly
        event = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": event,
            "T": tenure,
            "tenure": tenure.astype(float),
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


def test_dgp_v2_is_reproducible_and_preserves_truth_contract(tmp_path):
    first = generate_v2_splits(_splits(), tmp_path / "a", seed=41)
    second = generate_v2_splits(_splits(), tmp_path / "b", seed=41)
    for split in ("train", "val", "test"):
        pd.testing.assert_frame_equal(first["splits"][split], second["splits"][split])
        frame = first["splits"][split]
        assert frame["customerID"].is_unique
        assert frame["customerID"].notna().all()
        assert "E" not in frame and "T" not in frame
        assert frame["A"].isin([0, 1]).all()
        assert frame["Y"].isin([0, 1]).all()
        np.testing.assert_allclose(
            frame["true_effect_y1_minus_y0"], frame["true_p1"] - frame["true_p0"]
        )
        np.testing.assert_allclose(
            frame["true_delta_p"], frame["true_p0"] - frame["true_p1"]
        )
        assert frame["true_p0"].between(0.05, 0.35, inclusive="neither").all()
        assert frame["true_p1"].between(0, 1, inclusive="both").all()
        assert frame["true_propensity"].between(0.10, 0.60, inclusive="neither").all()
    assert first["manifest"]["baseline_risk"]["calibration_method"] == "out_of_fold_train_logit_intercept"
    assert first["splits"]["train"]["true_p0"].mean() == pytest.approx(0.18, abs=1e-6)


def test_dgp_v2_rejects_customer_id_overlap_between_splits(tmp_path):
    splits = _splits()
    splits["val"].loc[0, "customerID"] = splits["train"].loc[0, "customerID"]
    with pytest.raises(ValueError, match="overlaps another split"):
        generate_v2_splits(splits, tmp_path)


def test_dgp_v3_separates_parameter_and_assignment_outcome_randomness(tmp_path):
    first = generate_v3_splits(
        _splits(), tmp_path / "a", random_seed=11, dgp_seed=22
    )["splits"]["val"]
    second_random = generate_v3_splits(
        _splits(), tmp_path / "b", random_seed=12, dgp_seed=22
    )["splits"]["val"]
    second_dgp = generate_v3_splits(
        _splits(), tmp_path / "c", random_seed=11, dgp_seed=23
    )["splits"]["val"]

    for column in ("true_p0", "true_p1", "true_delta_p", "true_propensity"):
        np.testing.assert_array_equal(first[column], second_random[column])
    assert not np.array_equal(first["A"], second_random["A"])
    assert not np.array_equal(first["Y"], second_random["Y"])
    assert not np.allclose(first["true_delta_p"], second_dgp["true_delta_p"])
    np.testing.assert_array_equal(first["A"], second_dgp["A"])


def test_dgp_v3_economic_identity_and_single_manifest_provenance(tmp_path):
    result = generate_v3_splits(
        _splits(), tmp_path, random_seed=11, dgp_seed=22,
        economic_scenario="low_cost_sensitivity",
    )
    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    assert (tmp_path / "_base_dgp_v2" / "manifest.json").exists()
    assert not (tmp_path / "manifest_v3.json").exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dgp_version"] == "3.0"
    assert manifest["economics"]["scenario"] == "low_cost_sensitivity"
    for split in ("train", "val", "test"):
        frame = result["splits"][split]
        np.testing.assert_allclose(
            frame["true_incremental_net_value"],
            frame["true_delta_p"] * frame["synthetic_value_at_risk"]
            - frame["synthetic_treatment_cost"],
        )
        filename = f"{split}_uplift.csv"
        digest = hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        assert manifest["output_files_sha256"][filename] == digest


def test_fractional_top_k_weights_share_cutoff_ties_and_sum_to_k():
    scores = np.array([1.0, 1.0, 1.0, 0.0])
    weights = fractional_top_k_weights(scores, 2)
    np.testing.assert_allclose(weights, [1 / 3, 1 / 3, 1 / 3, 1.0])
    assert weights.sum() == pytest.approx(2.0)
    assert ((weights >= 0.0) & (weights <= 1.0)).all()


def test_fractional_top_k_weights_support_descending_and_row_order_invariance():
    scores = np.array([2.0, 2.0, 1.0, 3.0])
    weights = fractional_top_k_weights(scores, 2, largest=True)
    np.testing.assert_allclose(weights, [0.5, 0.5, 0.0, 1.0])

    tau = np.array([-0.2, -0.4, -0.1, -0.3])
    selected_value = np.mean(0.2 + weights * tau)
    permutation = np.array([3, 1, 0, 2])
    permuted_weights = fractional_top_k_weights(scores[permutation], 2, largest=True)
    permuted_value = np.mean(0.2 + permuted_weights * tau[permutation])
    assert permuted_value == pytest.approx(selected_value)


@pytest.mark.parametrize("scores,k", [
    ([], 1), ([1.0, np.nan], 1), ([1.0, np.inf], 1),
    ([1.0, 2.0], 0), ([1.0, 2.0], 3), ([1.0, 2.0], 1.5),
])
def test_fractional_top_k_weights_reject_invalid_inputs(scores, k):
    with pytest.raises(ValueError):
        fractional_top_k_weights(scores, k)
