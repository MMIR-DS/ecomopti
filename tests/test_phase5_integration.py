"""Real API-to-Phase-4 subprocess smoke test using the documented synthetic example.

This runs after the Phase 1/2/4 integration setup. It exercises the FastAPI
request, background job lifecycle, actual Phase 4 CLI subprocess, report
validation, and aggregate-only response boundary.
"""
from pathlib import Path

from fastapi.testclient import TestClient

from ecomopti.phase5 import main as api


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "artifacts" / "phase4" / "known_synthetic_truth_val.csv"


class ClientAddressOverride:
    """ASGI wrapper to provide a loopback client address on pinned Starlette."""

    def __init__(self, app, address):
        self.app = app
        self.address = address

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope)
            scope["client"] = self.address
        await self.app(scope, receive, send)


def test_real_api_request_runs_phase4_subprocess_and_returns_aggregate_only():
    assert FIXTURE.is_file(), "CI known-synthetic-truth fixture must be built first"

    with api._jobs_lock:
        api._jobs.clear()
        api._active_jobs = 0

    client = TestClient(ClientAddressOverride(api.app, ("127.0.0.1", 12345)))
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    response = client.post(
        "/phase4/simulations",
        json={"split": "val", "budget": 5000, "margin_rate": 0.25},
    )
    assert response.status_code == 202
    queued = response.json()
    assert queued["decision_grade"] is False
    assert queued["phase3_policy_status"] == "NO_GO"

    # TestClient waits for the registered background task, which launches the
    # actual Phase 4 CLI as a subprocess.
    result = client.get(queued["status_url"])
    assert result.status_code == 200
    job = result.json()
    assert job["status"] == "completed", job
    assert job["result"]["status"] == "ENGINEERING_SIMULATION_COMPLETE"
    assert job["result"]["decision_grade"] is False
    assert job["result"]["phase3_policy_status"] == "NO_GO"
    assert job["result"]["candidate_count"] > 0
    assert job["result"]["oracle_upper_bound"]["optimality_proven"] is True
    assert job["result"]["value_unit"] == "synthetic_value_unit"
    assert "customerID" not in str(job)
    assert "crm_export" not in str(job).lower()

    report_path = ROOT / "reports" / "phase4" / "jobs" / queued["job_id"] / "economic_optimization_val.json"
    assert report_path.is_file()



def test_v1_real_phase2_analytics_and_both_simulation_modes():
    """Exercise v1 routes against the actual Phase 1/2/4 CI artifacts."""
    client = TestClient(ClientAddressOverride(api.app, ("127.0.0.1", 12345)))

    ready = client.get("/v1/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready", ready.json()

    churn = client.get("/v1/analytics/churn/summary")
    assert churn.status_code == 200
    churn_summary = churn.json()
    assert churn_summary["candidate_count"] > 0
    assert churn_summary["model"] in {"logistic_regression", "hist_gradient_boosting"}
    assert churn_summary["decision_grade"] is False

    candidates = client.get("/v1/analytics/churn/candidates")
    assert candidates.status_code == 200
    candidate_rows = candidates.json()["candidates"]
    assert len(candidate_rows) == churn_summary["candidate_count"]
    first_id = candidate_rows[0]["customer_id"]

    survival = client.get("/v1/analytics/survival/summary")
    assert survival.status_code == 200
    assert survival.json()["mode"] == "exploratory_survival_analysis"
    assert survival.json()["decision_grade"] is False

    risk_response = client.post(
        "/v1/simulations/risk-priority",
        json={
            "split": "val",
            "budget": 200,
            "default_intervention_cost": 10.0,
            "max_customers": 10,
            "cost_overrides": {first_id: 12.0},
        },
    )
    assert risk_response.status_code == 202
    risk_job = client.get(risk_response.json()["status_url"]).json()
    assert risk_job["status"] == "completed", risk_job
    risk_result = risk_job["result"]
    assert risk_result["optimality_proven"] is True
    assert risk_result["budget_used"] <= 200
    assert risk_result["selected_count"] <= 10
    assert risk_result["no_action_baseline"]["selected_count"] == 0
    assert risk_result["decision_grade"] is False
    risk_report = ROOT / risk_job["report_path"]
    assert risk_report.is_file()
    assert "customerID" not in str(risk_job)

    synthetic_response = client.post(
        "/v1/simulations/synthetic-benefit",
        json={
            "split": "val",
            "budget": 1000,
            "default_intervention_cost": 10.0,
            "margin_rate": 0.25,
            "max_customers": 10,
        },
    )
    assert synthetic_response.status_code == 202
    synthetic_job = client.get(synthetic_response.json()["status_url"]).json()
    assert synthetic_job["status"] == "completed", synthetic_job
    synthetic_result = synthetic_job["result"]
    assert synthetic_result["mode"] == "synthetic_benefit"
    assert synthetic_result["synthetic_truth_risk_only_baseline"]["decision_grade"] is False
    assert synthetic_result["oracle_upper_bound"]["optimality_proven"] is True
    assert synthetic_result["decision_grade"] is False
    synthetic_report = ROOT / synthetic_job["report_path"]
    assert synthetic_report.is_file()
    assert "customerID" not in str(synthetic_job)


def test_v1_budget_sensitivity_runs_against_real_phase2_artifacts():
    """Verify the sensitivity API with the actual CI-generated snapshot scores."""
    client = TestClient(ClientAddressOverride(api.app, ("127.0.0.1", 12345)))
    response = client.post(
        "/v1/simulations/budget-sensitivity",
        json={
            "mode": "risk_priority",
            "budget_min": 100,
            "budget_max": 500,
            "budget_points": 3,
            "default_intervention_cost": 10.0,
            "max_customers": 20,
        },
    )
    assert response.status_code == 202
    job = client.get(response.json()["status_url"]).json()
    assert job["status"] == "completed", job
    points = job["result"]["points"]
    assert len(points) == 3
    assert all(point["optimality_proven"] for point in points)
    assert [point["selected_snapshot_score_mass"] for point in points] == sorted(
        point["selected_snapshot_score_mass"] for point in points
    )
    assert job["result"]["decision_grade"] is False
    assert "customerID" not in str(job)
