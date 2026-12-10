from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.benchmark_crossfit import (
    _generate_context,
    _inner_oof_predictions,
    build_nested_folds,
    evaluate_context,
    validate_phase1_reconciliation,
)
from ecomopti.phase3.dgp_v2 import generate_v2_splits


def _phase1_splits(seed=71):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 500), ("val", 150), ("test", 150)):
        tenure = rng.integers(1, 73, n).astype(float)
        charges = rng.uniform(20, 120, n)
        monthly = (rng.random(n) < 0.55).astype(float)
        logits = -1.6 - 0.012 * tenure + 0.014 * charges + 0.35 * monthly
        event = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": event,
            "tenure": tenure,
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


@pytest.fixture()
def reconciled():
    return validate_phase1_reconciliation(_phase1_splits())


@pytest.fixture()
def base(tmp_path):
    return generate_v2_splits(
        _phase1_splits(), tmp_path / "baseline",
        seed=85001, baseline_target=0.18, assignment_rate=0.35,
    )["splits"]


def test_phase1_reconciliation_preserves_every_customer_once(reconciled):
    assert len(reconciled) == 800
    assert reconciled["customerID"].is_unique
    assert reconciled["phase1_split"].value_counts().to_dict() == {
        "train": 500, "val": 150, "test": 150
    }


def test_phase1_reconciliation_rejects_cross_split_duplicate_ids():
    splits = _phase1_splits()
    splits["val"].loc[0, "customerID"] = splits["train"].loc[0, "customerID"]
    with pytest.raises(ValueError, match="overlap"):
        validate_phase1_reconciliation(splits)


def test_nested_folds_partition_outer_test_exactly_once(reconciled):
    folds = build_nested_folds(reconciled, seed=123)
    visits = np.zeros(len(reconciled), dtype=int)
    for train_idx, test_idx, inner_parts in folds:
        assert not np.intersect1d(train_idx, test_idx).size
        visits[test_idx] += 1
        inner_visits = np.zeros(len(train_idx), dtype=int)
        for inner_train, inner_val in inner_parts:
            assert not np.intersect1d(inner_train, inner_val).size
            assert len(np.union1d(inner_train, inner_val)) == len(train_idx)
            inner_visits[inner_val] += 1
        assert np.all(inner_visits == 1)
    assert np.all(visits == 1)


def test_inner_oof_predictions_cover_each_outer_training_row_once(reconciled, base):
    frame = pd.concat([base["train"], base["val"], base["test"]], ignore_index=True)
    frame["E"] = reconciled["E"].to_numpy(dtype=int)
    train_idx, _, inner_parts = build_nested_folds(frame, seed=9)[0]
    outer_train = frame.iloc[train_idx].reset_index(drop=True)
    excluded = {
        "customerID", "E", "T", "Churn", "A", "Y", "true_propensity",
        "true_p0", "true_p1", "true_delta_p", "true_effect_y1_minus_y0",
        "synthetic_value_at_risk", "synthetic_treatment_cost",
        "true_incremental_net_value", "phase1_split",
    }
    features = [c for c in outer_train.columns if c not in excluded]
    mu0, mu1 = _inner_oof_predictions(
        outer_train, features, inner_parts, seed=17, kind="interaction_logistic"
    )
    assert len(mu0) == len(outer_train)
    assert np.isfinite(mu0).all()
    assert np.isfinite(mu1).all()


def test_context_generates_one_treatment_and_outcome_per_original_customer(reconciled, base):
    phase1_all = reconciled.copy()
    lookup = {}
    for split in ("train", "val", "test"):
        for _, row in base[split].iterrows():
            lookup[str(row["customerID"])] = row
    base_all = pd.DataFrame([lookup[str(cid)] for cid in phase1_all["customerID"]])
    base_all["E"] = phase1_all["E"].to_numpy(dtype=int)
    base_all["phase1_split"] = phase1_all["phase1_split"].to_numpy()
    generated = _generate_context(
        base, base_all, context_id=0, seed=1234,
        scenario="heterogeneous_2pp", target_mean=0.02, shape="heterogeneous",
    )
    assert len(generated) == len(reconciled)
    assert generated["customerID"].is_unique
    assert generated["A"].isin([0, 1]).all()
    assert generated["Y"].isin([0, 1]).all()
    assert generated["true_propensity"].between(0, 1, inclusive="neither").all()
    assert np.allclose(
        generated["true_delta_p"],
        generated["true_p0"] - generated["true_p1"],
    )


def test_full_crossfit_context_returns_out_of_fold_metrics(reconciled, base):
    lookup = {}
    for split in ("train", "val", "test"):
        for _, row in base[split].iterrows():
            lookup[str(row["customerID"])] = row
    base_all = pd.DataFrame([lookup[str(cid)] for cid in reconciled["customerID"]])
    base_all["E"] = reconciled["E"].to_numpy(dtype=int)
    base_all["phase1_split"] = reconciled["phase1_split"].to_numpy()
    generated = _generate_context(
        base, base_all, context_id=1, seed=9876,
        scenario="null_effect", target_mean=0.0, shape="null",
    )
    result = evaluate_context(
        generated, seed=333, context_id=1,
        scenario="null_effect", target_mean=0.0,
    )
    assert result["n_customers"] == len(reconciled)
    assert result["n_selected"] <= int(np.floor(len(reconciled) * 0.20))
    assert "policy_value_dr_ci_covers_truth" in result or "dr_ci_covers_truth" in result
    assert np.isfinite(result["policy_value_truth_per_1000"])
    assert np.isfinite(result["policy_value_dr_per_1000"])
