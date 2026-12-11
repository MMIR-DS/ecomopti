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
