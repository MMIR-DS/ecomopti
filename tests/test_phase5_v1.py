import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ecomopti.phase5 import main as api
from ecomopti.phase5 import v1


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
def reset_v1_jobs():
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0
    yield
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0


def configure_classifier(tmp_path, monkeypatch):
    root = tmp_path
    metrics_dir = root / "artifacts/phase2/classification/models"
    predictions_dir = root / "artifacts/phase2/classification/artifacts"
    metrics_dir.mkdir(parents=True)
    predictions_dir.mkdir(parents=True)
    metadata = {
        "schema_version": "phase2.snapshot_churn_classification.v1",
        "source_commit": "abc123",
        "selected_model": "hist_gradient_boosting",
        "target": "current_snapshot_Churn_label",
        "test_selected_model": {"roc_auc": 0.83, "pr_auc": 0.65},
        "limitations": ["snapshot classification only"],
    }
    (metrics_dir / "churn_classification_metrics.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "observed_churn": [1, 0, 1],
        "snapshot_churn_probability": [0.9, 0.4, 0.7],
        "model": ["hist_gradient_boosting"] * 3,
        "split": ["val"] * 3,
    }).to_csv(predictions_dir / "churn_predictions_val.csv", index=False)
    monkeypatch.setattr(v1, "PROJECT_ROOT", root)
    monkeypatch.setattr(v1, "CLASSIFICATION_DIR", root / "artifacts/phase2/classification")
    monkeypatch.setattr(v1, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(v1, "METRICS_PATH", metrics_dir / "churn_classification_metrics.json")
    return metadata


def test_v1_churn_analytics_returns_grounded_aggregate_and_candidates(tmp_path, monkeypatch, client):
    configure_classifier(tmp_path, monkeypatch)
    summary = client.get("/v1/analytics/churn/summary").json()
    assert summary["candidate_count"] == 3
    assert summary["model"] == "hist_gradient_boosting"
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


def test_synthetic_benefit_job_contract_and_invalid_inputs(client):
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
