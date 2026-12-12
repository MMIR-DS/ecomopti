"""Artifact-independent Phase 2 contract and metric tests."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase2.feature_contract import (
    survival_feature_frame, save_feature_contract, load_feature_contract,
)
from ecomopti.phase2.metrics import (
    compute_brier_at_horizon, compute_dynamic_auc, validate_evaluation_horizon,
    supported_auc_horizons, truncate_test_to_censoring_support,
)


def _survival_frame(n=120, offset=0.0):
    time = np.tile([2.0, 8.0, 14.0, 20.0], n // 4)
    return pd.DataFrame({
        "E": np.tile([1, 0, 1, 1], n // 4),
        "T": time + offset,
        "customerID": [f"id-{i}" for i in range(n)],
        "tenure": np.arange(n),
        "feature_a": np.linspace(0, 1, n),
        "feature_b": np.cos(np.linspace(0, 4, n)),
    })


def test_survival_feature_contract_excludes_outcomes_id_and_raw_tenure(tmp_path):
    frame = _survival_frame()
    X = survival_feature_frame(frame)
    assert list(X.columns) == ["feature_a", "feature_b"]
    path = save_feature_contract(tmp_path, "cox", X.columns)
    assert path.exists()
    assert load_feature_contract(tmp_path, "cox") == ["feature_a", "feature_b"]
    assert list(survival_feature_frame(frame, ["feature_b", "feature_a"]).columns) == [
        "feature_b", "feature_a"
    ]


def test_survival_feature_contract_fails_on_schema_drift():
    frame = _survival_frame().drop(columns=["feature_b"])
    with pytest.raises(ValueError, match="schema mismatch"):
        survival_feature_frame(frame, ["feature_a", "feature_b"])


def test_ipcw_metrics_return_finite_scores():
    train = _survival_frame(120)
    test = _survival_frame(80, offset=-0.5)
    survival = np.linspace(0.98, 0.4, len(test))
    brier = compute_brier_at_horizon(train, test, survival, 6.0)
    aucs, mean_auc = compute_dynamic_auc(
        train, test, np.linspace(0.1, 2.0, len(test)), [6.0, 12.0]
    )
    assert np.isfinite(brier) and 0 <= brier <= 1
    assert np.isfinite(aucs).all() and np.isfinite(mean_auc)
    assert ((aucs >= 0) & (aucs <= 1)).all()


def test_ipcw_metrics_reject_unsupported_horizon():
    train = _survival_frame()
    test = _survival_frame(80, offset=0.5)
    with pytest.raises(ValueError, match="censoring support"):
        validate_evaluation_horizon(train, test, 100.0)


def test_ipcw_brier_rejects_misaligned_or_invalid_predictions():
    train = _survival_frame()
    test = _survival_frame(80, offset=0.5)
    with pytest.raises(ValueError, match="not aligned"):
        compute_brier_at_horizon(train, test, np.ones(3), 6.0)
    with pytest.raises(ValueError, match="probabilities"):
        compute_brier_at_horizon(train, test, np.full(len(test), 1.2), 6.0)


def test_zero_censoring_survival_truncates_test_followup_without_extrapolation():
    train = pd.DataFrame({"E": [1, 1, 1, 0], "T": [1.0, 2.0, 3.0, 4.0]})
    test = pd.DataFrame({"E": [1, 1, 0], "T": [1.5, 2.5, 8.0]})
    truncated, limit = truncate_test_to_censoring_support(train, test)
    assert limit == pytest.approx(3.0)
    assert truncated["T"].tolist() == [1.5, 2.5, 3.0]
    assert truncated["E"].tolist() == [1, 1, 0]



def test_common_dynamic_auc_horizons_are_selected_from_shared_support():
    train = _survival_frame(120)
    test = _survival_frame(80, offset=-0.5)
    horizons = supported_auc_horizons(train, test)
    assert horizons == [6.0, 12.0, 18.0]
    aucs, mean_auc = compute_dynamic_auc(
        train, test, np.linspace(0.1, 2.0, len(test)), horizons
    )
    assert len(aucs) == len(horizons)
    assert np.isfinite(mean_auc)
