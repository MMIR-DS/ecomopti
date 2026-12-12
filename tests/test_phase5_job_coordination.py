from fastapi import BackgroundTasks, HTTPException
import pytest

from ecomopti.phase5 import main as api
from ecomopti.phase5 import v1
from ecomopti.phase5.job_coordinator import GLOBAL_JOB_COORDINATOR


@pytest.fixture(autouse=True)
def reset_shared_state():
    GLOBAL_JOB_COORDINATOR.reset_for_tests()
    with api._jobs_lock:
        api._jobs.clear()
        api._active_jobs = 0
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0
    yield
    GLOBAL_JOB_COORDINATOR.reset_for_tests()
    with api._jobs_lock:
        api._jobs.clear()
        api._active_jobs = 0
    with v1._lock:
        v1._jobs.clear()
        v1._active = 0


def test_v1_rejects_start_while_legacy_api_job_is_active(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_configured_artifact", lambda split: tmp_path / "truth.csv")
    monkeypatch.setattr(api, "_phase4_artifact_is_ready", lambda artifact: True)
    request = api.SimulationRequest(budget=100.0, margin_rate=0.5)
    queued = api.start_simulation(request, BackgroundTasks())

    with pytest.raises(HTTPException) as error:
        v1._new_job("risk_priority", {})

    assert error.value.status_code == 429
    assert GLOBAL_JOB_COORDINATOR.snapshot() == {
        "job_id": queued["job_id"],
        "surface": "legacy",
    }


def test_legacy_api_rejects_start_while_v1_job_is_active(tmp_path, monkeypatch):
    v1_job_id = v1._new_job("risk_priority", {})
    monkeypatch.setattr(api, "_configured_artifact", lambda split: tmp_path / "truth.csv")
    monkeypatch.setattr(api, "_phase4_artifact_is_ready", lambda artifact: True)
    request = api.SimulationRequest(budget=100.0, margin_rate=0.5)

    with pytest.raises(HTTPException) as error:
        api.start_simulation(request, BackgroundTasks())

    assert error.value.status_code == 429
    assert GLOBAL_JOB_COORDINATOR.snapshot() == {
        "job_id": v1_job_id,
        "surface": "v1",
    }
