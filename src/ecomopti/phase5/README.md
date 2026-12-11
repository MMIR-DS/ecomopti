# Phase 5 — Unified Local API

Phase 5 is a **single-process, loopback-only demonstration API**. Its versioned v1 surface exposes observed-data analytics, a Phase 2 score-only risk-priority simulation, and a separate Phase 4 known-synthetic-truth benefit simulation. The legacy Phase 4 endpoint remains available for compatibility. It does not run Phase 1–3, consume learned uplift outputs, create campaign recommendations, or expose CRM/customer-level exports.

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
- One active job at a time per API surface; legacy and v1 job registries are separate, each with bounded in-memory history (100 jobs).
- Each job writes reports and selection diagnostics under UUID-scoped directories, avoiding collisions with manual CLI runs or other API processes.
- Subprocess exit codes are checked; a nonzero exit, invalid report, or 15-minute timeout marks the job failed.
- Job state is in memory and disappears on process restart. Run exactly one Uvicorn worker. This is not a durable multi-user job system.
- No authentication, multi-user authorization, distributed locking, durable queue, production deployment, or public-network support.
- Phase 3 remains scientifically NO-GO. The Phase 4 oracle uses known synthetic truth and is an upper-bound diagnostic, not a deployable policy.


Legacy Phase 4 readiness validation is cached by the configured artifact's resolved path, modification timestamp, and size. The v1 readiness endpoint separately validates the Phase 2 classifier artifacts, survival metric files, configured Phase 4 artifact contract, and solver availability. Readiness is technical only, not scientific or production approval.


## Versioned product API (v1)

The original `/phase4/simulations` and `/jobs/{job_id}` endpoints remain available for compatibility. The versioned API is mounted under `/v1`:

- `GET /v1/health/live` and `GET /v1/health/ready` — liveness and artifact-presence readiness.
- `GET /v1/analytics/churn/summary?split=val` — aggregate snapshot-classification metrics and provenance.
- `GET /v1/analytics/churn/candidates?split=val` — local demo IDs and snapshot scores for the cost editor. These are not CRM exports.
- `GET /v1/analytics/survival/summary` — Cox/RSF aggregate diagnostics with the exploratory-data warning.
- `POST /v1/simulations/risk-priority` — exact budget/capacity allocation maximizing Phase 2 snapshot score mass.
- `POST /v1/simulations/synthetic-benefit` — separate Phase 4 workflow using only configured known-synthetic-truth p0/p1 data and explicit user assumptions.
- `GET /v1/jobs/{job_id}` — isolated in-memory job status/result.

Both simulation requests require a positive budget and nonnegative default intervention cost. Sparse overrides use `cost_overrides` keyed by exact candidate ID. Unknown IDs and non-finite/negative costs are rejected. Synthetic-benefit mode additionally requires an explicit margin-rate assumption. All completed outputs are aggregate-only, carry evidence metadata and limitations, and set `decision_grade: false` / `phase3_policy_status: NO_GO`.

Risk-priority optimizes snapshot score mass only. It does not estimate treatment benefit, saved churn, incremental value, or ROI. Synthetic-benefit remains a hypothetical scenario under known generated effects; its oracle is not a deployable strategy. The v1 routes share the existing loopback-only application boundary and remain single-process/in-memory.


## Budget-sensitivity analysis

`POST /v1/simulations/budget-sensitivity` queues a bounded sensitivity job. Supply `mode` (`risk_priority` or `synthetic_benefit`), `budget_min`, `budget_max`, and `budget_points` (3–11), plus the same default cost, sparse cost overrides, and optional customer capacity used by the selected simulation. Synthetic-benefit mode additionally requires an explicit `margin_rate`.

Each budget point is independently solved to proven optimality. Candidate cohort, customer costs, capacity, and (for synthetic mode) margin assumption remain fixed; only budget varies. The API returns aggregate points and never customer selections. Risk-priority reports selected snapshot score mass, not treatment benefit. Synthetic-benefit reports hypothetical expected net value in synthetic value units, not observed profit or ROI. If any point cannot prove optimality, the sensitivity job fails rather than mixing exact and approximate points.
