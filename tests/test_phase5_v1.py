import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ecomopti.phase5 import main as api
from ecomopti.phase5 import v1
from ecomopti.phase5.job_coordinator import GLOBAL_JOB_COORDINATOR


class ClientAddressOverride:
    def __init__(self, app, address):
        self.app = app
        self.address = address

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope)
            scope["client"] = self.address
        await self.app(scope, receive, send)


@pytest.fixture
def client():
    return TestClient(ClientAddressOverride(api.app, ("127.0.0.1", 12345)))


@pytest.fixture(autouse=True)
def reset_v1_jobs(monkeypatch):
    GLOBAL_JOB_COORDINATOR.reset_for_tests()
    monkeypatch.delenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", raising=False)
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0
    yield
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0
    GLOBAL_JOB_COORDINATOR.reset_for_tests()


class FixedScoreClassifier:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, X):
        positive = np.asarray(X, dtype=float)[:, 0]
        return np.column_stack([1.0 - positive, positive])


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_sha256(frame):
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def configure_classifier(tmp_path, monkeypatch):
    root = tmp_path
    classification_dir = root / "artifacts/phase2/classification"
    metrics_dir = classification_dir / "models"
    predictions_dir = classification_dir / "artifacts"
    split_dir = root / "data/splits"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "E": [1, 0, 1],
        "T": [12, 24, 36],
        "feature_x": [0.9, 0.4, 0.7],
    })
    split_path = split_dir / "val.csv"
    validation.to_csv(split_path, index=False)
    phase1_manifest_path = root / "artifacts/phase1/manifest.json"
    phase1_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    phase1_manifest_path.write_text(json.dumps({
        "split_artifacts": {
            "val": {"rows": 3, "sha256": _sha256(split_path)}
        }
    }), encoding="utf-8")
    model_path = metrics_dir / "churn_classifier.pkl"
    joblib.dump(FixedScoreClassifier(), model_path)
    prediction_path = predictions_dir / "churn_predictions_val.csv"
    pd.DataFrame({
        "customerID": validation["customerID"],
        "observed_churn": validation["E"],
        "snapshot_churn_probability": validation["feature_x"],
        "model": ["fixed_score_test_model"] * 3,
        "split": ["val"] * 3,
    }).to_csv(prediction_path, index=False)
    metadata = {
        "schema_version": "phase2.snapshot_churn_classification.v1",
        "source_commit": "abc123",
        "selected_model": "fixed_score_test_model",
        "target": "current_snapshot_Churn_label",
        "feature_columns": ["feature_x"],
        "data_splits": {"val": {"rows": 3}},
        "test_selected_model": {"roc_auc": 0.83, "pr_auc": 0.65},
        "limitations": ["snapshot classification only"],
        "artifact_provenance": {
            "phase1_manifest_sha256": _sha256(phase1_manifest_path),
            "validation_split_sha256": _frame_sha256(validation),
            "validation_prediction_sha256": _sha256(prediction_path),
            "selected_model_sha256": _sha256(model_path),
            "feature_schema_sha256": hashlib.sha256(
                json.dumps(["feature_x"], separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "validation_customer_ids_sha256": hashlib.sha256(
                "\n".join(validation["customerID"]).encode("utf-8")
            ).hexdigest(),
        },
    }
    metrics_path = metrics_dir / "churn_classification_metrics.json"
    metrics_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(v1, "PROJECT_ROOT", root)
    monkeypatch.setattr(v1, "CLASSIFICATION_DIR", classification_dir)
    monkeypatch.setattr(v1, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(v1, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(v1, "SPLITS_DIR", split_dir)
    return metadata


def test_v1_churn_analytics_returns_grounded_aggregate_and_candidates(tmp_path, monkeypatch, client):
    configure_classifier(tmp_path, monkeypatch)
    summary = client.get("/v1/analytics/churn/summary").json()
    assert summary["candidate_count"] == 3
    assert summary["model"] == "fixed_score_test_model"
    assert summary["score_mean"] == pytest.approx(2.0 / 3.0)
    assert summary["evidence_class"] == "estimated_from_observed_snapshot"
    assert summary["decision_grade"] is False

    candidates = client.get("/v1/analytics/churn/candidates").json()
    assert [row["customer_id"] for row in candidates["candidates"]] == ["C1", "C2", "C3"]
    assert "crm" in candidates["note"].lower()
    assert "name" not in json.dumps(candidates).lower()


def test_risk_priority_allocation_respects_budget_capacity_and_returns_aggregate_only(
    tmp_path, monkeypatch, client
):
    configure_classifier(tmp_path, monkeypatch)
    response = client.post("/v1/simulations/risk-priority", json={
        "split": "val",
        "budget": 2.0,
        "max_customers": 2,
        "default_intervention_cost": 1.0,
        "cost_overrides": {"C1": 2.0},
    })
    assert response.status_code == 202
    job = client.get(response.json()["status_url"]).json()
    assert job["status"] == "completed"
    result = job["result"]
    assert result["optimality_proven"] is True
    assert result["budget_used"] <= 2.0
    assert result["selected_count"] <= 2
    assert result["selected_snapshot_score_mass"] == pytest.approx(1.1)
    assert result["no_action_baseline"]["selected_count"] == 0
    assert job["report_path"].startswith("reports/phase5/jobs/")
    report_path = tmp_path / job["report_path"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["request_assumptions"]["budget"] == 2.0
    assert "customerID" not in json.dumps(job)
    assert "selected_ids" not in json.dumps(job)


def test_risk_priority_rejects_unknown_cost_override_ids(tmp_path, monkeypatch):
    configure_classifier(tmp_path, monkeypatch)
    with pytest.raises(Exception):
        v1._risk_priority_result({
            "split": "val", "budget": 10.0, "max_customers": None,
            "default_intervention_cost": 1.0, "cost_overrides": {"UNKNOWN": 2.0},
        })


def test_synthetic_benefit_uses_cost_overrides_without_mutating_source(
    tmp_path, monkeypatch
):
    configure_classifier(tmp_path, monkeypatch)
    artifact = tmp_path / "artifacts/phase4/truth.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("synthetic truth fixture", encoding="utf-8")
    monkeypatch.setenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", str(artifact))
    population = pd.DataFrame({
        "customerID": ["S1", "S2", "S3"],
        "base_churn_probability": [0.6, 0.4, 0.5],
        "treated_churn_probability": [0.3, 0.5, 0.2],
        "MonthlyCharges": [100.0, 80.0, 60.0],
        "treatment_cost": [1.0, 1.0, 1.0],
    })
    population.attrs["source_commit"] = "synthetic-source"
    population.attrs["prediction_artifact_sha256"] = "a" * 64
    monkeypatch.setattr(v1.engine, "load_economic_population", lambda *args: population.copy())
    before = population["treatment_cost"].tolist()
    result = v1._synthetic_benefit_result({
        "split": "val", "budget": 20.0, "margin_rate": 0.25,
        "max_customers": 2, "default_intervention_cost": 3.0,
        "cost_overrides": {"S1": 5.0},
    })
    assert result["decision_grade"] is False
    assert result["phase3_policy_status"] == "NO_GO"
    assert result["artifact_digest"] == "a" * 64
    assert result["oracle_upper_bound"]["optimality_proven"] is True
    assert "synthetic_truth_risk_only_baseline" in result
    assert "risk_only_baseline" not in result
    assert population["treatment_cost"].tolist() == before


def test_synthetic_benefit_job_contract_and_invalid_inputs(client, monkeypatch, tmp_path):
    # Isolate the negative-path contract from the artifact-populated CI workspace.
    monkeypatch.setattr(v1, "PHASE4_DEFAULT", tmp_path / "missing-known-truth.csv")
    response = client.post("/v1/simulations/synthetic-benefit", json={
        "budget": 100, "margin_rate": 0.25, "default_intervention_cost": 5.0,
    })
    assert response.status_code == 202
    job = client.get(response.json()["status_url"]).json()
    assert job["status"] == "failed"  # No synthetic-truth artifact is configured in this fixture.
    assert job["decision_grade"] is False

    bad = client.post("/v1/simulations/synthetic-benefit", json={
        "budget": 100, "margin_rate": 0.25, "default_intervention_cost": -1.0,
    })
    assert bad.status_code == 422


def test_survival_summary_is_explicitly_exploratory(tmp_path, monkeypatch, client):
    model_dir = tmp_path / "models/phase2"
    model_dir.mkdir(parents=True)
    (model_dir / "val_metrics.json").write_text(json.dumps({
        "c_index": 0.84, "brier_ipcw_at_horizon": 0.08,
        "mean_cumulative_dynamic_auc": 0.86,
    }), encoding="utf-8")
    (model_dir / "rsf_metrics.json").write_text(json.dumps({
        "val": {"c_index": 0.83, "integrated_brier_score_ipcw": 0.09,
                "mean_cumulative_dynamic_auc": 0.84},
    }), encoding="utf-8")
    monkeypatch.setattr(v1, "PROJECT_ROOT", tmp_path)
    result = client.get("/v1/analytics/survival/summary")
    assert result.status_code == 200
    body = result.json()
    assert body["mode"] == "exploratory_survival_analysis"
    assert body["decision_grade"] is False
    assert "exploratory" in body["limitations"][1].lower()


def test_risk_priority_budget_sensitivity_is_monotone_and_aggregate_only(tmp_path, monkeypatch):
    configure_classifier(tmp_path, monkeypatch)
    result = v1._budget_sensitivity_result({
        "mode": "risk_priority",
        "budget_min": 1.0,
        "budget_max": 3.0,
        "budget_points": 3,
        "default_intervention_cost": 1.0,
        "cost_overrides": {},
        "max_customers": None,
    })
    assert result["mode"] == "risk_priority"
    assert len(result["points"]) == 3
    masses = [point["selected_snapshot_score_mass"] for point in result["points"]]
    assert masses == sorted(masses)
    assert all(point["optimality_proven"] for point in result["points"])
    assert result["decision_grade"] is False
    assert "customerID" not in json.dumps(result)
    assert "saved churn" in " ".join(result["limitations"]).lower()


def test_synthetic_budget_sensitivity_uses_fixed_costs_and_known_truth(
    tmp_path, monkeypatch
):
    configure_classifier(tmp_path, monkeypatch)
    artifact = tmp_path / "artifacts/phase4/truth.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("synthetic truth fixture", encoding="utf-8")
    monkeypatch.setenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", str(artifact))
    population = pd.DataFrame({
        "customerID": ["S1", "S2", "S3"],
        "base_churn_probability": [0.6, 0.4, 0.5],
        "treated_churn_probability": [0.3, 0.5, 0.2],
        "MonthlyCharges": [100.0, 80.0, 60.0],
        "treatment_cost": [1.0, 1.0, 1.0],
    })
    population.attrs["source_commit"] = "synthetic-source"
    population.attrs["prediction_artifact_sha256"] = "b" * 64
    monkeypatch.setattr(v1.engine, "load_economic_population", lambda *args: population.copy())
    result = v1._budget_sensitivity_result({
        "mode": "synthetic_benefit",
        "budget_min": 1.0,
        "budget_max": 3.0,
        "budget_points": 3,
        "default_intervention_cost": 1.0,
        "cost_overrides": {"S1": 2.0},
        "margin_rate": 0.25,
        "max_customers": None,
    })
    values = [point["expected_net_value"] for point in result["points"]]
    assert values == sorted(values)
    assert all(point["optimality_proven"] for point in result["points"])
    assert result["artifact_digest"] == "b" * 64
    assert result["value_unit"] == "synthetic_value_unit"
    assert result["decision_grade"] is False


def test_budget_sensitivity_endpoint_rejects_invalid_range(client):
    response = client.post("/v1/simulations/budget-sensitivity", json={
        "mode": "risk_priority",
        "budget_min": 100,
        "budget_max": 100,
        "budget_points": 5,
        "default_intervention_cost": 10.0,
    })
    assert response.status_code == 422


def test_budget_sensitivity_endpoint_runs_as_opaque_job(tmp_path, monkeypatch, client):
    configure_classifier(tmp_path, monkeypatch)
    response = client.post("/v1/simulations/budget-sensitivity", json={
        "mode": "risk_priority",
        "budget_min": 1.0,
        "budget_max": 3.0,
        "budget_points": 3,
        "default_intervention_cost": 1.0,
    })
    assert response.status_code == 202
    job = client.get(response.json()["status_url"]).json()
    assert job["status"] == "completed", job
    assert len(job["result"]["points"]) == 3
    assert job["result"]["decision_grade"] is False
    assert job["report_path"].startswith("reports/phase5/jobs/")



def _refresh_prediction_digest(metadata, prediction_path):
    metadata["artifact_provenance"]["validation_prediction_sha256"] = _sha256(
        prediction_path
    )
    metrics_path = prediction_path.parent.parent / "models" / "churn_classification_metrics.json"
    metrics_path.write_text(json.dumps(metadata), encoding="utf-8")


def test_v1_rejects_disjoint_or_truncated_prediction_cohorts(tmp_path, monkeypatch):
    metadata = configure_classifier(tmp_path, monkeypatch)
    prediction_path = v1.PREDICTIONS_DIR / "churn_predictions_val.csv"
    frame = pd.read_csv(prediction_path)
    frame.loc[0, "customerID"] = "OUTSIDE"
    frame.to_csv(prediction_path, index=False)
    _refresh_prediction_digest(metadata, prediction_path)
    with pytest.raises(Exception, match="do not exactly match"):
        v1._load_classifier("val")

    metadata = configure_classifier(tmp_path, monkeypatch)
    prediction_path = v1.PREDICTIONS_DIR / "churn_predictions_val.csv"
    frame = pd.read_csv(prediction_path).iloc[:-1]
    frame.to_csv(prediction_path, index=False)
    _refresh_prediction_digest(metadata, prediction_path)
    with pytest.raises(Exception, match="truncated or stale"):
        v1._load_classifier("val")


def test_v1_rejects_inverted_scores_even_if_prediction_digest_is_updated(tmp_path, monkeypatch):
    metadata = configure_classifier(tmp_path, monkeypatch)
    prediction_path = v1.PREDICTIONS_DIR / "churn_predictions_val.csv"
    frame = pd.read_csv(prediction_path)
    frame["snapshot_churn_probability"] = 1.0 - frame["snapshot_churn_probability"]
    frame.to_csv(prediction_path, index=False)
    _refresh_prediction_digest(metadata, prediction_path)
    with pytest.raises(Exception, match="do not match the saved classifier"):
        v1._load_classifier("val")


def test_v1_rejects_stale_validation_split_digest(tmp_path, monkeypatch):
    configure_classifier(tmp_path, monkeypatch)
    split_path = v1.SPLITS_DIR / "val.csv"
    validation = pd.read_csv(split_path)
    validation.loc[0, "feature_x"] = 0.1
    validation.to_csv(split_path, index=False)
    with pytest.raises(Exception, match="stale or does not match its manifest"):
        v1._load_classifier("val")
