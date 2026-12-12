"""Phase 5: local-only API for the Phase 4 synthetic simulation.

Phase 3 remains scientifically NO-GO. This API deliberately does not run
Phases 1-3, accept model/uplift inputs, or expose customer-level CRM exports.
It is an in-memory, single-process local demonstration, not a multi-user service.
"""
from __future__ import annotations

import ipaddress
import json
import os
import subprocess
import sys
import threading
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ecomopti.phase5.job_coordinator import GLOBAL_JOB_COORDINATOR

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT = "artifacts/phase4/known_synthetic_truth_val.csv"
JOB_TIMEOUT_SECONDS = 900
MAX_ACTIVE_JOBS = 1
MAX_RETAINED_JOBS = 100
MAX_LOG_CHARS = 4000

app = FastAPI(
    title="EcomOpti Local Simulation API",
    version="2.0.0",
    description=(
        "Local-only interface for the explicitly synthetic Phase 4 economic "
        "simulation. Phase 3 policy use and CRM exports are disabled."
    ),
)

_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_active_jobs = 0


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    split: str = Field(default="val", pattern="^val$")
    budget: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    margin_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_customers: Optional[StrictInt] = Field(default=None, ge=0, le=100_000)


def _client_is_loopback(request: Request) -> bool:
    client = request.client
    if client is None:
        return False
    try:
        return ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return False


@app.middleware("http")
async def local_only_boundary(request: Request, call_next):
    # Do not trust X-Forwarded-For. Bind the launcher to loopback as well.
    if not _client_is_loopback(request):
        return JSONResponse(
            status_code=403,
            content={"detail": "This demonstration API accepts loopback clients only."},
        )
    return await call_next(request)


def _configured_artifact(split: str) -> Path:
    configured = os.getenv("ECOMOPTI_PHASE4_ARTIFACT_VAL", DEFAULT_ARTIFACT)
    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve(strict=True)
        root = PROJECT_ROOT.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="A valid Phase 4 synthetic-truth artifact is not configured inside the project directory.",
        )
    if not resolved.is_file():
        raise HTTPException(status_code=503, detail="Configured Phase 4 artifact is not a file.")
    return resolved


def _phase4_artifact_is_ready(artifact: Path) -> bool:
    """Cache contract validation until the configured artifact changes on disk."""
    try:
        stat = artifact.stat()
    except OSError:
        return False
    return _cached_phase4_artifact_readiness(
        str(artifact.resolve()), stat.st_mtime_ns, stat.st_size
    )


@lru_cache(maxsize=8)
def _cached_phase4_artifact_readiness(
    artifact_path: str, modified_ns: int, file_size: int
) -> bool:
    """Perform expensive CSV/schema/solver validation once per file version."""
    try:
        from ecomopti.phase4.engine import load_economic_population
        import pulp

        # A zero synthetic margin validates IDs, metadata, probabilities and costs
        # without introducing a business assumption into the readiness check.
        load_economic_population(artifact_path, split="val", margin_rate=0.0)
        return bool(pulp.PULP_CBC_CMD(msg=False).available())
    except Exception:
        return False


def _prune_jobs() -> None:
    terminal = [
        (job_id, job.get("updated_order", 0))
        for job_id, job in _jobs.items()
        if job.get("status") in {"completed", "failed"}
    ]
    terminal.sort(key=lambda item: item[1])
    while len(_jobs) >= MAX_RETAINED_JOBS and terminal:
        old_id, _ = terminal.pop(0)
        _jobs.pop(old_id, None)


def _run_simulation(job_id: str, request_data: Dict[str, Any], artifact: Path) -> None:
    global _active_jobs
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            _active_jobs = max(0, _active_jobs - 1)
            GLOBAL_JOB_COORDINATOR.release(job_id)
            return
        job["status"] = "running"

    # Every job owns its report and selection directories. This prevents a
    # manual CLI invocation or another API process from racing on shared files.
    job_report_dir = PROJECT_ROOT / "reports" / "phase4" / "jobs" / job_id
    job_selection_dir = PROJECT_ROOT / "data" / "phase4" / "jobs" / job_id
    command = [
        sys.executable,
        "-m",
        "ecomopti.phase4.build",
        "--split", "val",
        "--predictions-artifact", str(artifact),
        "--margin-rate", str(request_data["margin_rate"]),
        "--budget", str(request_data["budget"]),
        "--report-dir", str(job_report_dir),
        "--selection-dir", str(job_selection_dir),
    ]
    if request_data.get("max_customers") is not None:
        command.extend(["--max-customers", str(request_data["max_customers"])])

    env = os.environ.copy()
    source_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = source_path + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    try:
        completed = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=JOB_TIMEOUT_SECONDS,
            check=False,
        )
        output = ((completed.stdout or "") + "\n" + (completed.stderr or ""))[-MAX_LOG_CHARS:]
        if completed.returncode != 0:
            raise RuntimeError(
                "Phase 4 process failed with exit code {}. {}".format(
                    completed.returncode, output[-1000:]
                )
            )

        report_path = job_report_dir / "economic_optimization_val.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            report.get("status") != "ENGINEERING_SIMULATION_COMPLETE"
            or report.get("decision_grade") is not False
            or report.get("phase3_policy_status") != "NO_GO"
            or report.get("split") != "val"
        ):
            raise RuntimeError("Phase 4 report failed the required scientific-boundary checks.")

        public_result = {
            "status": report["status"],
            "split": report["split"],
            "decision_grade": False,
            "phase3_policy_status": "NO_GO",
            "candidate_count": report["candidate_count"],
            "risk_only_baseline": report["risk_only_baseline"],
            "greedy_approximation": report["greedy_approximation"],
            "oracle_upper_bound": report["oracle_upper_bound"],
            "random_baseline": report["random_baseline"],
            "value_unit": "synthetic_value_unit",
        }
        with _jobs_lock:
            _jobs[job_id].update(
                status="completed",
                result=public_result,
                log_tail=output,
            )
    except subprocess.TimeoutExpired:
        with _jobs_lock:
            _jobs[job_id].update(
                status="failed",
                error="Simulation exceeded the 15-minute execution limit.",
            )
    except Exception as exc:
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id].update(
                    status="failed",
                    error=str(exc)[:1000],
                )
    finally:
        with _jobs_lock:
            _active_jobs = max(0, _active_jobs - 1)
        GLOBAL_JOB_COORDINATOR.release(job_id)


@app.get("/")
def root():
    return {
        "name": "EcomOpti Local Simulation API",
        "phase3_policy_status": "NO_GO",
        "decision_grade": False,
        "available": ["/health/live", "/health/ready", "/phase4/simulations", "/jobs/{job_id}"],
        "disabled": ["/pipeline/run", "/phase4/optimize", "CRM exports"],
    }


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():
    artifact = None
    try:
        candidate = _configured_artifact("val")
        if _phase4_artifact_is_ready(candidate):
            artifact = candidate
    except HTTPException:
        pass
    return {
        "status": "ready" if artifact is not None else "not_ready",
        "phase4_artifact_configured": artifact is not None,
        "phase3_policy_status": "NO_GO",
        "decision_grade": False,
    }


@app.post("/phase4/simulations", status_code=202)
def start_simulation(request: SimulationRequest, background_tasks: BackgroundTasks):
    global _active_jobs
    artifact = _configured_artifact(request.split)
    with _jobs_lock:
        if _active_jobs >= MAX_ACTIVE_JOBS:
            raise HTTPException(status_code=429, detail="The local demo is already running a simulation.")
        _prune_jobs()
        job_id = uuid.uuid4().hex
        if not GLOBAL_JOB_COORDINATOR.acquire(job_id, "legacy"):
            raise HTTPException(status_code=429, detail="The local demo already has an active simulation.")
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "split": "val",
            "decision_grade": False,
            "phase3_policy_status": "NO_GO",
        }
        _active_jobs += 1

    try:
        background_tasks.add_task(
            _run_simulation,
            job_id,
            request.model_dump(),
            artifact,
        )
    except Exception:
        with _jobs_lock:
            _jobs.pop(job_id, None)
            _active_jobs = max(0, _active_jobs - 1)
        GLOBAL_JOB_COORDINATOR.release(job_id)
        raise
    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": "/jobs/{}".format(job_id),
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
    }


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


# Versioned product API: analytics, score-only allocation, and synthetic-benefit mode.
from .v1 import router as v1_router  # noqa: E402

app.include_router(v1_router, prefix="/v1")
