"""Tests for the Version A Phase 3 -> Phase 4 artifact boundary."""
import json

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.portfolio.phase4_adapter import (
    Phase34ArtifactError,
    build_estimated_prediction_artifact as _build_estimated_prediction_artifact,
)
from ecomopti.phase4 import estimated


def _simulator_manifest(regime="randomized"):
    latent = regime == "latent_confounding"
    return {
        "outcome": {
            "estimand": "six_month_churn_probability",
            "type": "static_binary",
            "horizon_months": 6,
            "survival_time_model": False,
        },
        "baseline_risk": {
            "design": "generic_synthetic",
            "conditioning": "X_and_hidden_U" if latent else "X",
            "observed_x_only": not latent,
            "historical_churn_calibration": False,
        },
        "config": {"assignment_regime": regime},
    }


def build_estimated_prediction_artifact(*args, **kwargs):
    kwargs.setdefault("simulator_manifest", _simulator_manifest())
    return _build_estimated_prediction_artifact(*args, **kwargs)


def _scenario():
    return pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "true_p0": [0.30, 0.20, 0.10],
        "true_p1": [0.20, 0.25, 0.15],  # evaluation truth; adapter must not export it
        "synthetic_treatment_cost": [4.0, 3.0, 2.0],
    })


def test_adapter_converts_effect_sign_to_treated_probability_and_excludes_truth():
    artifact = build_estimated_prediction_artifact(
        _scenario(),
        np.array([-0.10, 0.05, 0.00]),
        split="val",
        source_commit="abc123",
        model_name="T-Learner",
    )
    np.testing.assert_allclose(artifact["base_churn_probability"], [0.30, 0.20, 0.10])
    np.testing.assert_allclose(artifact["treated_churn_probability"], [0.20, 0.25, 0.10])
    np.testing.assert_allclose(
        artifact["treated_churn_probability"] - artifact["base_churn_probability"],
        artifact["estimated_tau"],
    )
    assert "true_p1" not in artifact.columns
    assert set(artifact["evidence_status"]) == {"estimated_effect_known_synthetic_baseline"}


@pytest.mark.parametrize(
    "tau, message",
    [
        ([-0.50, 0.05, 0.00], "fall outside"),
        ([0.0, 0.0], "align exactly"),
        ([0.0, np.nan, 0.0], "must be finite"),
    ],
)
def test_adapter_rejects_invalid_effect_predictions_without_clipping(tau, message):
    with pytest.raises(Phase34ArtifactError, match=message):
        build_estimated_prediction_artifact(
            _scenario(), tau, split="val", source_commit="abc123", model_name="S-Learner"
        )


def test_adapter_rejects_duplicate_ids_and_invalid_baseline():
    duplicate = _scenario()
    duplicate.loc[1, "customerID"] = "C1"
    with pytest.raises(Phase34ArtifactError, match="unique"):
        build_estimated_prediction_artifact(
            duplicate, [0.0, 0.0, 0.0], split="val",
            source_commit="abc123", model_name="S-Learner"
        )
    invalid = _scenario()
    invalid.loc[0, "true_p0"] = 1.2
    with pytest.raises(Phase34ArtifactError, match="within"):
        build_estimated_prediction_artifact(
            invalid, [0.0, 0.0, 0.0], split="val",
            source_commit="abc123", model_name="S-Learner"
        )


def _write_phase1_split(path):
    pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "MonthlyCharges": [100.0, 80.0, 50.0],
    }).to_csv(path / "val.csv", index=False)


def test_estimated_loader_checks_schema_math_and_exact_id_join(tmp_path, monkeypatch):
    monkeypatch.setattr(estimated, "SPLITS_DIR", tmp_path)
    _write_phase1_split(tmp_path)
    artifact = build_estimated_prediction_artifact(
        _scenario(), [-0.10, 0.05, 0.00], split="val",
        source_commit="abc123", model_name="T-Learner",
    )
    artifact.to_csv(tmp_path / "estimated.csv", index=False)
    population = estimated.load_estimated_economic_population(
        str(tmp_path / "estimated.csv"), "val", margin_rate=0.25
    )
    rows = population.set_index("customerID")
    assert rows.loc["C1", "absolute_churn_reduction"] == pytest.approx(0.10)
    assert rows.loc["C2", "absolute_churn_reduction"] == pytest.approx(-0.05)
    assert population.attrs["evidence_status"] == "estimated_effect_known_synthetic_baseline"

    bad = artifact.copy()
    bad.loc[0, "treated_churn_probability"] += 0.01
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(estimated.Phase4Error, match="must equal"):
        estimated.load_estimated_economic_population(
            str(tmp_path / "bad.csv"), "val", margin_rate=0.25
        )


def test_estimated_optimizer_labels_ilp_as_conditional_optimum_not_oracle(tmp_path, monkeypatch):
    pytest.importorskip("pulp")
    monkeypatch.setattr(estimated, "SPLITS_DIR", tmp_path / "splits")
    estimated.SPLITS_DIR.mkdir()
    _write_phase1_split(estimated.SPLITS_DIR)
    artifact = build_estimated_prediction_artifact(
        _scenario(), [-0.10, 0.05, 0.00], split="val",
        source_commit="abc123", model_name="T-Learner",
    )
    artifact_path = tmp_path / "estimated.csv"
    artifact.to_csv(artifact_path, index=False)
    report = estimated.run_estimated_phase4(
        str(artifact_path), "val", budget=20.0, margin_rate=0.25,
        random_repetitions=5, report_dir=tmp_path / "reports",
        selection_dir=tmp_path / "selections",
    )
    assert report["decision_grade"] is False
    assert report["oracle_available"] is False
    assert report["estimated_input_ilp_optimum"]["method"] == "estimated_input_ilp_optimum"
    assert report["estimated_input_ilp_optimum"]["optimality_proven"] is True
    assert "synthetic_truth_oracle" not in report
    assert "oracle_upper_bound" not in report
    saved = json.loads((tmp_path / "reports" / "economic_optimization_estimated_val.json").read_text())
    assert saved["optimization_interpretation"].startswith("The ILP is exact conditional")



def test_estimated_loader_uses_the_supplied_validation_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(estimated, "SPLITS_DIR", tmp_path / "splits")
    estimated.SPLITS_DIR.mkdir()
    _write_phase1_split(estimated.SPLITS_DIR)
    artifact = build_estimated_prediction_artifact(
        _scenario(), [-0.10, 0.05, 0.00], split="val",
        source_commit="abc123", model_name="T-Learner",
    )
    artifact_path = tmp_path / "estimated.csv"
    artifact.to_csv(artifact_path, index=False)

    supplied = pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "MonthlyCharges": [200.0, 160.0, 100.0],
    })
    population = estimated.load_estimated_economic_population(
        str(artifact_path), "val", margin_rate=0.25, base_customers=supplied
    )
    rows = population.set_index("customerID")
    assert rows.loc["C1", "MonthlyCharges"] == pytest.approx(200.0)
    assert rows.loc["C1", "synthetic_six_month_contribution_at_risk"] == pytest.approx(300.0)

    mismatched = supplied.iloc[:-1].copy()
    with pytest.raises(estimated.Phase4Error, match="coverage mismatch"):
        estimated.load_estimated_economic_population(
            str(artifact_path), "val", margin_rate=0.25, base_customers=mismatched
        )



def test_adapter_rejects_horizon_mismatch_and_latent_u_baseline():
    with pytest.raises(Phase34ArtifactError, match="six-month static binary"):
        _build_estimated_prediction_artifact(
            _scenario(), [-0.10, 0.05, 0.00], split="val",
            source_commit="abc123", model_name="S-Learner",
            simulator_manifest={
                **_simulator_manifest(),
                "outcome": {
                    "estimand": "six_month_churn_probability",
                    "type": "static_binary",
                    "horizon_months": 12,
                    "survival_time_model": False,
                },
            },
        )

    with pytest.raises(Phase34ArtifactError, match="latent-U conditional"):
        _build_estimated_prediction_artifact(
            _scenario(), [-0.10, 0.05, 0.00], split="val",
            source_commit="abc123", model_name="S-Learner",
            simulator_manifest=_simulator_manifest("latent_confounding"),
        )


def test_adapter_requires_manifest_and_preserves_canonical_sign():
    with pytest.raises(Phase34ArtifactError, match="simulator_manifest is required"):
        _build_estimated_prediction_artifact(
            _scenario(), [-0.10, 0.05, 0.00], split="val",
            source_commit="abc123", model_name="S-Learner",
        )
    artifact = build_estimated_prediction_artifact(
        _scenario(), [-0.10, 0.05, 0.00], split="val",
        source_commit="abc123", model_name="S-Learner",
    )
    np.testing.assert_allclose(
        artifact["treated_churn_probability"] - artifact["base_churn_probability"],
        [-0.10, 0.05, 0.00],
    )
    assert artifact["horizon_months"].eq(6).all()
