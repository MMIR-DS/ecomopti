# EcomOpti Phase 5 v1 API contract

**Status:** Implemented in `src/ecomopti/phase5/v1.py` and mounted by `src/ecomopti/phase5/main.py` under the `/v1` prefix.  
**Consumer:** Phase 6 local dashboard.  
**Operating boundary:** Loopback-only, single-user, single-process local demonstration.  
**Evidence boundary:** All responses remain `decision_grade: false`; Phase 3 policy status remains `NO_GO`.

This document describes the current implementation, not a proposed future interface. The legacy unversioned Phase 4 endpoints are documented separately below.

## Contract-wide behavior

- Pydantic request models reject unknown fields (`extra="forbid"`) and use strict validation.
- The enabled cohort is the predeclared validation split only: `split` defaults to `"val"` and any other value is rejected.
- Numeric request values must be finite and satisfy the field bounds.
- Customer IDs in cost overrides must belong to the canonical candidate cohort. Unknown IDs and invalid costs fail closed.
- The API does not accept caller-supplied artifact paths, CRM exports, or model/uplift predictions.
- Simulation endpoints return HTTP 202 with an opaque job ID. Jobs move through `queued`, `running`, `completed`, or `failed`; retrieve their current state from the returned status URL.
- At most one v1 simulation job runs at a time. A concurrent submission receives HTTP 429. Job state is in memory; completed job reports are written under `reports/phase5/jobs/`.
- The API is not a durable job queue or a multi-worker service. Do not expose it to a public/shared network.

## Health

### `GET /v1/health/live`

Returns a liveness response:

```json
{
  "status": "alive",
  "schema_version": "ecomopti.phase5.health.v1"
}
```

### `GET /v1/health/ready`

Checks the configured Phase 2 classifier artifacts, Phase 2 survival metric artifacts, the configured Phase 4 known-synthetic-truth artifact, and CBC solver availability. The response includes:

- `status`: `ready`, `partially_ready`, or `not_ready`
- `classifier_artifacts_ready`
- `survival_artifacts_ready`
- `synthetic_truth_artifact_valid`
- `solver_available`
- `phase3_policy_status: "NO_GO"` and `decision_grade: false`

Readiness is an artifact/solver contract check, not scientific, business, or production approval.

## Analytics endpoints

### `GET /v1/analytics/churn/summary?split=val`

Returns validation-cohort snapshot classifier summary data, including model and source metadata, candidate count, score distribution, observed churn rate when present, selected test metrics, prediction-artifact SHA-256, limitations, and the decision-grade flag.

The score is a **snapshot churn-classification score**. It is not a prospective churn forecast, treatment effect, saved-churn estimate, or ROI measure.

### `GET /v1/analytics/churn/candidates?split=val`

Returns the validation cohort's synthetic/public-dataset customer identifiers and snapshot churn-classification scores for the local dashboard's cost editor and risk-priority simulation. It is not a CRM export or customer-targeting list.

### `GET /v1/analytics/survival/summary`

Returns selected validation diagnostics for Cox PH and Random Survival Forest, including available discrimination and censoring-aware metrics. The underlying Telco snapshot lacks event dates, account-start dates, extraction cutoff, and documented cohort sampling; these results remain exploratory and are not validated future-churn or residual-life forecasts.

## Shared cost schedule

The two single-budget simulation request models and the budget-sensitivity request inherit this cost schedule:

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `default_intervention_cost` | number, finite, 0–1,000,000 | Yes | Cost assigned to each candidate without an override. |
| `cost_overrides` | object mapping customer ID to number | No | Sparse customer-specific costs; defaults to an empty object. Unknown IDs and negative/non-finite values are rejected. |

The dashboard's CSV import format is exactly:

```csv
customerID,treatment_cost
ID-001,12.5
ID-002,8.0
```

The server resolves the cost vector against the canonical cohort. The client does not submit filesystem paths or arbitrary artifact locations.

## Simulation endpoints

### `POST /v1/simulations/risk-priority`

Request body:

```json
{
  "split": "val",
  "budget": 2500.0,
  "default_intervention_cost": 10.0,
  "cost_overrides": {"customer-id-001": 12.5},
  "max_customers": 250
}
```

- `split`: optional; only `"val"` is accepted.
- `budget`: required, finite, greater than 0 and at most 1,000,000.
- `default_intervention_cost`: required, finite, nonnegative, at most 1,000,000.
- `cost_overrides`: optional sparse ID-to-cost object.
- `max_customers`: optional integer from 0 to 100,000.

The objective maximizes selected Phase 2 snapshot churn-classification score mass subject to the budget and optional capacity. It does not estimate treatment benefit, saved churn, incremental value, or ROI.

A completed result reports the candidate count, selected count, budget use, score-mass coverage, random-feasible comparator, solver status, optimality proof, source/model metadata, and prediction-artifact digest. The result remains `decision_grade: false`.

### `POST /v1/simulations/synthetic-benefit`

Request body:

```json
{
  "split": "val",
  "budget": 2500.0,
  "margin_rate": 0.25,
  "default_intervention_cost": 10.0,
  "cost_overrides": {"customer-id-001": 12.5},
  "max_customers": 250
}
```

Fields follow the risk-priority request, with required `margin_rate` (finite, 0–1). The API loads the configured Phase 4 validation artifact from within the repository; the request cannot choose an artifact path.

The completed result compares the synthetic-truth risk-only baseline, greedy approximation, random baseline, and synthetic oracle upper bound. The oracle uses known generated truth and is not a deployable policy. The margin rate and intervention costs are user assumptions. Values use `synthetic_value_unit`, not observed currency, profit, or campaign ROI.

### `POST /v1/simulations/budget-sensitivity`

Request body:

```json
{
  "mode": "risk_priority",
  "budget_min": 500.0,
  "budget_max": 5000.0,
  "budget_points": 7,
  "default_intervention_cost": 10.0,
  "cost_overrides": {},
  "max_customers": 250
}
```

Fields:

- `mode`: required; `risk_priority` or `synthetic_benefit`.
- `budget_min`: required, finite and positive.
- `budget_max`: required, finite and greater than `budget_min`.
- `budget_points`: integer from 3 to 11; defaults to 7.
- Cost schedule: same fields and validation as above.
- `max_customers`: optional integer from 0 to 100,000.
- `margin_rate`: optional for risk-priority; required for synthetic-benefit (finite, 0–1).

The API evaluates a linearly spaced budget grid while holding cohort, costs, optional capacity, and (for synthetic-benefit) margin assumption fixed. It returns aggregate points only, not customer selections. Each point must prove optimality; if a point cannot do so, the job fails rather than mixing approximate results into the curve.

- Risk-priority metric: selected snapshot score mass.
- Synthetic-benefit metric: expected net value in synthetic value units.

Neither curve is a treatment-effect estimate or business recommendation.

## Job lifecycle

### `GET /v1/jobs/{job_id}`

Poll the opaque 32-character lowercase hexadecimal job ID returned by a simulation endpoint.

- `queued` / `running`: job is in progress.
- `completed`: includes the result and repository-relative report path.
- `failed`: includes a concise error string.
- Unknown or malformed IDs return HTTP 404.

The in-memory job registry permits one active job and retains up to 100 job records, pruning terminal records when needed. Reports are written under `reports/phase5/jobs/{job_id}.json`.

## Legacy Phase 4 compatibility endpoints

The same FastAPI application retains these unversioned routes for compatibility:

- `GET /health/live`
- `GET /health/ready`
- `POST /phase4/simulations`
- `GET /jobs/{job_id}`

These are the older Phase 4 simulation interface, not aliases for the v1 API. In particular, the legacy readiness response checks the configured Phase 4 artifact and solver; v1 readiness checks a broader set of Phase 2/Phase 4 artifacts.

## Explicitly unsupported

- Production/public-network deployment or multi-user access.
- Authentication/authorization, durable job storage, multiple workers, cancellation, or distributed coordination.
- Real-customer targeting, CRM export, campaign execution, or measured ROI/profit claims.
- Passing arbitrary filesystem paths, scenario identifiers, treatment predictions, or model outputs in API requests.
