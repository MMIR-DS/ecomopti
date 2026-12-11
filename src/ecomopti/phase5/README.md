# Phase 5 — Local Simulation API

Phase 5 is intentionally a **single-process, loopback-only demonstration API**. It exposes only the Phase 4 six-month synthetic economic simulation. It does not run Phase 1–3, consume uplift model outputs, create campaign recommendations, or expose CRM/customer-level exports.

## Install and launch

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -r src/ecomopti/phase5/requirements.txt
python run_api.py
```

The launcher binds to `127.0.0.1:8000` only. Do not put this demo behind a public or shared network. There is no user authentication; the API independently rejects non-loopback client addresses and does not trust forwarded-IP headers.

## Configure the test artifact

Set `ECOMOPTI_PHASE4_ARTIFACT_VAL` to a path **inside the repository root** for a strict Phase 4 artifact. If unset, the API checks:

`artifacts/phase4/known_synthetic_truth_val.csv`

The artifact must satisfy the schema and metadata in [the Phase 4 input contract](../../docs/phase4_input_contract.md). Generate the documented local example after Phase 1:

```bash
python scripts/build_phase4_synthetic_example.py
```

This creates a deterministic, clearly labelled synthetic artifact. It is only for demonstrating the software workflow; it is not evidence of treatment effects or a customer targeting policy. No API request can supply an arbitrary filesystem path.

## Endpoints

- `GET /` — service and disabled-feature catalogue.
- `GET /health/live` — process liveness only.
- `GET /health/ready` — checks whether the configured Phase 4 artifact exists and resolves inside the repository.
- `POST /phase4/simulations` — queues one validation-split simulation. Required: positive finite `budget` and explicit `margin_rate` in [0,1]. Optional: nonnegative `max_customers`.
- `GET /jobs/{job_id}` — retrieves a UUID-keyed in-memory job record.

Example:

```json
{
  "split": "val",
  "budget": 5000,
  "margin_rate": 0.25,
  "max_customers": 250
}
```

The response reports aggregate engineering-simulation metrics only. Every result carries `decision_grade: false`, `phase3_policy_status: NO_GO`, and `synthetic_value_unit`. No customer-level selection list or CRM export is returned.

## Lifecycle and limitations

- Opaque random job IDs; no request-derived IDs or filesystem-based status lookup.
- One active job at a time; bounded in-memory history (100 jobs).
- Each job writes reports and selection diagnostics under UUID-scoped directories, avoiding collisions with manual CLI runs or other API processes.
- Subprocess exit codes are checked; a nonzero exit, invalid report, or 15-minute timeout marks the job failed.
- Job state is in memory and disappears on process restart. Run exactly one Uvicorn worker. This is not a durable multi-user job system.
- No authentication, multi-user authorization, distributed locking, durable queue, production deployment, or public-network support.
- Phase 3 remains scientifically NO-GO. The Phase 4 oracle uses known synthetic truth and is an upper-bound diagnostic, not a deployable policy.


Readiness validation is cached by the configured artifact's resolved path, modification timestamp, and size. If the artifact changes, the API re-runs the Phase 4 schema and solver checks; repeated dashboard health polls do not repeatedly parse an unchanged CSV.
