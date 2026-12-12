import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ecomopti.phase4 import engine
from ecomopti.phase5 import main as api
from ecomopti.phase5.job_coordinator import GLOBAL_JOB_COORDINATOR


@pytest.fixture(autouse=True)
def reset_jobs(monkeypatch):
    GLOBAL_JOB_COORDINATOR.reset_for_tests()
    with api._jobs_lock:
        api._jobs.clear()
        api._active_jobs = 0
    monkeypatch.delenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", raising=False)
    yield
    with api._jobs_lock:
        api._jobs.clear()
        api._active_jobs = 0
    GLOBAL_JOB_COORDINATOR.reset_for_tests()


class ClientAddressOverride:
    """ASGI wrapper to test the loopback boundary on older Starlette releases."""

    def __init__(self, app, address):
        self.app = app
        self.address = address

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope)
            scope["client"] = self.address
        await self.app(scope, receive, send)


@pytest.fixture
def local_client():
    app = ClientAddressOverride(api.app, ("127.0.0.1", 12345))
    return TestClient(app)


def configure_artifact(tmp_path, monkeypatch):
    artifact = tmp_path / "artifacts" / "phase4" / "truth.csv"
    artifact.parent.mkdir(parents=True)
    ids = ["C1", "C2"]
    pd.DataFrame({
        "customerID": ids,
        "base_churn_probability": [0.3, 0.2],
        "treated_churn_probability": [0.2, 0.25],
        "treatment_cost": [4.0, 3.0],
        "artifact_type": ["synthetic_six_month_p0_p1"] * 2,
        "estimand": ["six_month_churn_probability"] * 2,
        "horizon_months": [6, 6],
        "split": ["val", "val"],
        "source_commit": ["abc123"] * 2,
        "truth_status": ["known_synthetic_truth"] * 2,
    }).to_csv(artifact, index=False)
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    pd.DataFrame({
        "customerID": ids,
        "MonthlyCharges": [100.0, 50.0],
    }).to_csv(split_dir / "val.csv", index=False)
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(engine, "SPLITS_DIR", split_dir)
    monkeypatch.setenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", "artifacts/phase4/truth.csv")
    return artifact


def valid_report():
    return {
        "status": "ENGINEERING_SIMULATION_COMPLETE",
        "split": "val",
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "candidate_count": 12,
        "risk_only_baseline": {"budget_feasible": True, "selected_count": 3},
        "greedy_approximation": {"budget_feasible": True, "selected_count": 4},
        "oracle_upper_bound": {"budget_feasible": True, "optimality_proven": True},
        "random_baseline": {"mean_expected_net_value": 1.5},
    }


def test_api_launcher_configures_src_package_path(monkeypatch):
    import run_api

    source_root = str(Path(run_api.__file__).resolve().parent / "src")
    monkeypatch.setattr(sys, "path", [item for item in sys.path if item != source_root])
    captured = {}
    monkeypatch.setattr(
        run_api.uvicorn,
        "run",
        lambda app, **kwargs: captured.update(app=app, **kwargs),
    )

    run_api.main()

    assert source_root in sys.path
    assert captured["app"] == "ecomopti.phase5.main:app"
    assert captured["host"] == "127.0.0.1"
    assert captured["workers"] == 1


def test_liveness_is_separate_from_readiness(local_client, monkeypatch):
    # The artifact-populated CI job must not turn this missing-artifact test ready.
    monkeypatch.setenv(
        "ECOMOPTI_PHASE4_ARTIFACT_VAL",
        "artifacts/phase4/missing_readiness_fixture.csv",
    )
    assert local_client.get("/health/live").json() == {"status": "alive"}
    ready = local_client.get("/health/ready").json()
    assert ready["status"] == "not_ready"
    assert ready["phase3_policy_status"] == "NO_GO"
    assert ready["decision_grade"] is False


def test_readiness_validation_is_cached_until_artifact_changes(tmp_path, monkeypatch):
    from ecomopti.phase4 import engine

    artifact = tmp_path / "synthetic.csv"
    artifact.write_text("first", encoding="utf-8")
    calls = []

    def validate(path, split, margin_rate):
        calls.append((path, split, margin_rate))
        return object()

    monkeypatch.setattr(engine, "load_economic_population", validate)
    api._cached_phase4_artifact_readiness.cache_clear()
    try:
        assert api._phase4_artifact_is_ready(artifact) is True
        assert api._phase4_artifact_is_ready(artifact) is True
        assert len(calls) == 1
        artifact.write_text("a different file version", encoding="utf-8")
        assert api._phase4_artifact_is_ready(artifact) is True
        assert len(calls) == 2
    finally:
        api._cached_phase4_artifact_readiness.cache_clear()


def test_readiness_requires_in_repo_artifact(tmp_path, monkeypatch, local_client):
    configure_artifact(tmp_path, monkeypatch)
    assert local_client.get("/health/ready").json()["status"] == "ready"

    monkeypatch.setenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", "../../outside.csv")
    assert local_client.get("/health/ready").json()["status"] == "not_ready"


def test_readiness_rejects_existing_but_invalid_artifact(tmp_path, monkeypatch, local_client):
    artifact = configure_artifact(tmp_path, monkeypatch)
    artifact.write_text("not a valid Phase 4 artifact", encoding="utf-8")
    response = local_client.get("/health/ready")
    assert response.json()["status"] == "not_ready"
    assert response.json()["phase4_artifact_configured"] is False


def test_simulation_uses_phase4_contract_and_returns_aggregate_only(
    tmp_path, monkeypatch, local_client
):
    artifact = configure_artifact(tmp_path, monkeypatch)

    def fake_run(command, **kwargs):
        assert command[1:3] == ["-m", "ecomopti.phase4.build"]
        assert "--predictions-artifact" in command
        assert str(artifact) in command
        assert "ecomopti.phase3" not in " ".join(command)
        assert "--report-dir" in command
        assert "--selection-dir" in command
        report_dir = Path(command[command.index("--report-dir") + 1])
        report_path = report_dir / "economic_optimization_val.json"
        report_path.parent.mkdir(parents=True)
        report_path.write_text(json.dumps(valid_report()), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "simulation ok", "")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    response = local_client.post(
        "/phase4/simulations",
        json={"split": "val", "budget": 5000, "margin_rate": 0.25, "max_customers": 5},
    )
    assert response.status_code == 202
    body = response.json()
    assert len(body["job_id"]) == 32
    assert body["decision_grade"] is False
    job = local_client.get(body["status_url"]).json()
    assert job["status"] == "completed"
    assert job["result"]["phase3_policy_status"] == "NO_GO"
    assert job["result"]["oracle_upper_bound"]["optimality_proven"] is True
    assert "crm_export" not in json.dumps(job).lower()
    assert "customerID" not in json.dumps(job)


def test_failed_subprocess_never_reports_success(tmp_path, monkeypatch, local_client):
    configure_artifact(tmp_path, monkeypatch)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 2, "", "intentional failure")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    response = local_client.post(
        "/phase4/simulations", json={"budget": 1000, "margin_rate": 0.2}
    )
    job = local_client.get(response.json()["status_url"]).json()
    assert job["status"] == "failed"
    assert "exit code 2" in job["error"]


def test_old_pipeline_and_optimizer_contracts_are_not_exposed(local_client):
    assert local_client.post("/pipeline/run", json={"split": "val"}).status_code == 404
    assert local_client.post("/phase4/optimize", json={"split": "val"}).status_code == 404


def test_invalid_request_fields_and_values_are_rejected(local_client):
    assert local_client.post(
        "/phase4/simulations", json={"budget": 100, "margin_rate": 0.2, "model": "ensemble"}
    ).status_code == 422
    assert local_client.post(
        "/phase4/simulations", json={"budget": -1, "margin_rate": 0.2}
    ).status_code == 422
    assert local_client.post(
        "/phase4/simulations", json={"budget": 100, "margin_rate": 1.2}
    ).status_code == 422


def test_non_loopback_clients_are_rejected():
    remote_app = ClientAddressOverride(api.app, ("192.0.2.10", 12345))
    remote_client = TestClient(remote_app)
    assert remote_client.get("/health/live").status_code == 403


def test_unknown_and_malformed_job_ids_return_404(local_client):
    assert local_client.get("/jobs/../../etc/passwd").status_code == 404
    assert local_client.get("/jobs/" + "a" * 32).status_code == 404
