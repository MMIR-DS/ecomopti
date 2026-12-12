# Phase 6 dashboard — implemented behavior

The Phase 6 dashboard is a single-page Dash application that consumes the Phase 5 API over HTTP. It does not import Phase 2 model or Phase 4 optimizer internals. It is a local-only portfolio interface, not a production campaign tool.

## Page layout

The current page contains:

1. **Budget simulator** — choose one of two modes, set budget, default intervention cost, optional customer capacity, and optional per-customer cost overrides.
2. **Synthetic margin assumption** — shown for synthetic-benefit mode; hidden for risk-priority mode.
3. **Simulation result** — displays the current job status and the completed aggregate result.
4. **Budget sensitivity** — configure a minimum and maximum budget and 3–11 grid points, then run a separate sensitivity job.
5. **Observed-data analytics** — displays Phase 2 snapshot classifier analytics and the available exploratory survival diagnostics.
6. **Scope and limitations** — persistent explanation of the scientific and deployment boundaries.

The page periodically refreshes health/analytics information and polls active simulation and sensitivity jobs. A completed or failed job stops its polling cycle. The dashboard presents the result returned for the active job; it does not expose customer selections.

## Simulation modes

### Risk-priority

- Uses the Phase 2 validation-split snapshot churn-classification scores.
- Maximizes selected snapshot score mass under the budget and optional customer-capacity constraint.
- Reports aggregate allocation metrics, budget use, score-mass coverage, and a random-feasible comparator.
- Does **not** estimate treatment benefit, saved churn, incremental value, or ROI.

### Synthetic treatment-benefit

- Uses the configured Phase 4 validation artifact containing known synthetic six-month (p_0/p_1) truth.
- Uses the same cost inputs plus an explicit synthetic margin-rate assumption.
- Displays the synthetic-truth risk-only baseline, greedy approximation, random baseline, and oracle upper-bound diagnostics.
- The oracle uses known generated truth and is not a deployable policy. Costs and margin are assumptions; values are synthetic units, not observed currency, profit, or ROI.

Both modes remain `decision_grade: false`; Phase 3 policy status remains `NO_GO`.

## Cost editor

The interface accepts one default intervention cost and an optional pasted CSV with exactly these columns:

```csv
customerID,treatment_cost
ID-001,12.5
ID-002,8.0
```

The dashboard rejects duplicate IDs, unknown validation-cohort IDs, malformed costs, and negative/non-finite values. Candidates without an override use the default. The server independently validates the override mapping against its canonical cohort.

## Budget-sensitivity workflow

The separate sensitivity action evaluates 3–11 linearly spaced budgets over a positive range. It holds the selected mode, validation cohort, cost schedule, optional capacity, and synthetic margin assumption (when applicable) fixed. The chart reports:

- Risk-priority: selected snapshot churn-classification score mass.
- Synthetic treatment-benefit: expected net value in synthetic value units.

The API requires a proven optimum at every budget point. If any point cannot prove optimality, the job fails rather than returning a mixed exact/approximate curve. The view is a scenario sensitivity analysis, not an optimizer policy recommendation.

## Job and error behavior

- Submissions receive an opaque job ID and are polled through the Phase 5 v1 API.
- Job states are queued, running, completed, or failed.
- Simulation and sensitivity jobs have separate UI state and polling controls.
- API validation errors and job failures are shown in the page; stale results are not represented as a successful new run.
- The API stores job state in memory and allows only one active v1 simulation job. This is a single-process local demo, not a durable multi-user job service.

## Evidence and limitations

- The Telco classifier scores describe the current cross-sectional snapshot, not prospective churn risk.
- The Telco survival analysis is exploratory because event dates, account-start dates, extraction cutoff, and cohort sampling design are unavailable.
- Synthetic (p_0/p_1) values are generated truth; margin and intervention costs are user assumptions.
- Synthetic value units are not observed revenue, contribution, profit, or ROI.
- No CRM export, customer-targeting action, campaign launch, authentication, or public-network deployment is supported.
