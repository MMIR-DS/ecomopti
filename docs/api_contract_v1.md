# EcomOpti API contract v1 — design scaffold

**Status:** Implemented on `feature/product-workflow-scaffold`; Phase 6 two-mode dashboard implemented; all six feature-branch CI jobs pass  
**Service boundary:** Phase 5  
**Consumer:** Phase 6 dashboard  
**Scope:** local-only single-user demonstration

## Contract rules

- JSON requests use strict validation; reject unknown fields.
- All numeric inputs must be finite and within declared bounds.
- Candidate IDs must be unique and belong to the selected Phase 1 split/artifact.
- Cost schedules use a default cost plus sparse ID-keyed overrides.
- Unknown override IDs, duplicate override rows, negative costs, NaN/Infinity, and malformed schedules fail closed.
- Every response identifies mode, split, model/artifact version, assumptions, and evidence class.
- Phase 6 calls HTTP endpoints only. It does not import Phase 2/4 internals.
- Keep existing loopback-only protections and in-memory job limitations until separately redesigned.

## Shared cost schedule

Conceptual request fields:

```json
{
  "default_intervention_cost": 10.0,
  "cost_overrides": {
    "customer-id-001": 12.5,
    "customer-id-002": 7.0
  }
}
```

- `default_intervention_cost`: finite, nonnegative cost applied to every candidate unless overridden.
- `cost_overrides`: optional sparse mapping from exact `customerID` to finite, nonnegative cost.
- Dashboard CSV import format: `customerID,treatment_cost`.
- The server resolves the complete cost vector against the canonical candidate cohort. The client does not submit filesystem paths or arbitrary artifact locations.

## Proposed endpoints

### Health and readiness

- `GET /v1/health/live`
- `GET /v1/health/ready`

Readiness reports whether the configured Phase 1/2 score artifacts and Phase 4 synthetic-truth artifact pass their contracts. It does not imply scientific or production readiness.

### Observed-data analytics

- `GET /v1/analytics/churn/summary?split=val`
  - Aggregate score distribution, candidate count, model identifier, target name, and source provenance.
- `GET /v1/analytics/churn/candidates?split=val`
  - Local-demo candidate identifiers and snapshot churn-classification scores needed for the interactive cost editor/simulator. No names, contact data, or CRM fields.
- `GET /v1/analytics/survival/summary`
  - Aggregate Cox/RSF/segment diagnostics and the Telco survival-data limitations.

The churn endpoint must use the label **snapshot churn-classification score**. It must not claim next-six-month or prospective churn risk because the Telco snapshot has no prediction timestamp/follow-up.

### Risk-priority simulation

- `POST /v1/simulations/risk-priority`

Conceptual request:

```json
{
  "split": "val",
  "budget": 2500.0,
  "max_customers": 250,
  "default_intervention_cost": 10.0,
  "cost_overrides": {
    "customer-id-001": 12.5
  }
}
```

Objective:

[
max sum_i s_i x_i
]

subject to:

[
sum_i c_i x_i le B,quad sum_i x_i le K,quad x_i in {0,1}
]

where (s_i) is the Phase 2 snapshot churn-classification score, (c_i) is the resolved user cost, (B) is budget, and (K) is optional capacity.

Return a queued job with opaque ID. The completed result reports selected count, total/remaining budget, snapshot score mass covered, fraction of total score mass covered, average selected score, comparator summaries, and `decision_grade: false`. Do not return CRM exports or imply treatment benefit.

### Synthetic treatment-benefit simulation

- `POST /v1/simulations/synthetic-benefit`

Conceptual request:

```json
{
  "split": "val",
  "budget": 2500.0,
  "margin_rate": 0.25,
  "max_customers": 250,
  "default_intervention_cost": 10.0,
  "cost_overrides": {
    "customer-id-001": 12.5
  },
  "scenario_id": "six_month_scenario_a"
}
```

The server loads a preconfigured known-synthetic-truth artifact, validates exact ID coverage, applies a job-scoped cost vector, and invokes Phase 4. It does not accept arbitrary input paths or model-generated predictions as known truth.

Expected per-customer synthetic net value:

[
v_i = (p_{0,i} - p_{1,i}) (MonthlyCharges_i 	imes 6 	imes margin_rate) - c_i
]

Return a queued job. Completed results include strategy metrics, budget utilization, solver/optimality status, synthetic value units, artifact digest, assumptions, and explicit `decision_grade: false` / `phase3_policy_status: NO_GO`.

The oracle is an upper-bound diagnostic using known generated truth. It is not a deployable strategy. The existing Phase 4 synthetic-truth risk-only comparator must be named as such and not conflated with the Phase 2 score-based risk-priority strategy.

### Job lifecycle

- `GET /v1/jobs/{job_id}`
- Status values: `queued`, `running`, `completed`, `failed`.
- Job IDs are opaque random identifiers.
- Every job owns isolated report/selection paths.
- Failure includes a concise, safe diagnostic; stale results are never returned as a successful new run.

## Common response metadata

Every completed analytics/simulation response should include:

- `schema_version`
- `mode`
- `split`
- `source_commit`
- `model_version` and/or `artifact_digest`
- `evidence_class` (`observed`, `estimated`, `synthetic_truth`, `assumption`, or `derived_scenario`)
- `decision_grade: false` while no validated causal targeting policy exists
- `limitations`

## Compatibility and migration

- Preserve the current `/phase4/simulations` and `/jobs/{job_id}` endpoints during implementation until the v1 endpoints pass tests.
- Do not silently change the meaning of the existing Phase 4 report fields.
- Migrate the dashboard to v1 only after endpoint and integration tests pass.
- Remove or deprecate legacy endpoints only in a separately reviewed change.


### Budget-sensitivity analysis

- `POST /v1/simulations/budget-sensitivity`
- Request fields: `mode` (`risk_priority` or `synthetic_benefit`), positive `budget_min`, `budget_max` greater than the minimum, `budget_points` from 3 to 11, default cost, sparse cost overrides, and optional capacity. Synthetic-benefit mode also requires an explicit `margin_rate`.
- Each point is independently solved to proven optimality. Candidate cohort, cost schedule, capacity, and margin assumption remain fixed; only budget varies.
- Risk-priority output is selected snapshot score mass. Synthetic-benefit output is expected net value in synthetic value units. Neither is a real-world treatment-effect or campaign-ROI estimate.
- Responses contain aggregate points only, never customer selections. Any unproven point fails the job; no approximate points are silently mixed into the curve.
