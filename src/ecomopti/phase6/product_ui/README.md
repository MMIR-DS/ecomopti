# Phase 6 product UI scaffold

The dashboard is the user-facing client of Phase 5. It must communicate with the API over HTTP and must not import Phase 2 models or Phase 4 optimizer internals.

## Planned UI sections

1. **Overview:** API/data readiness, project evidence labels, and current limitations.
2. **Churn analytics:** observed snapshot label/model metrics, calibration, score distribution, and cohort summaries.
3. **Survival exploration:** Cox PH, RSF, Kaplan–Meier and diagnostics with a persistent warning that Telco survival is exploratory.
4. **Budget simulator:** two separate modes:
   - Risk-priority (Phase 2 snapshot classification scores; no treatment-effect or ROI claims).
   - Synthetic treatment-benefit (known generated p0/p1 and assumed economics).
5. **Results:** strategy comparison, budget utilization, selected count, charts, budget sensitivity, and plain-language interpretation.

## Cost editor

- One default intervention cost.
- Editable customer-specific overrides.
- CSV import with exactly `customerID,treatment_cost` columns.
- Show validation errors before submission.
- Missing overrides inherit the default; unknown/duplicate IDs and invalid costs are rejected.
- The dashboard must show the resolved assumptions before the user clicks **Simulate**.

## Interaction lifecycle

1. Select simulation mode and cohort.
2. Set budget and optional capacity.
3. Set default cost and optional per-customer overrides.
4. In synthetic mode, set the margin-rate assumption and scenario.
5. Click **Simulate**.
6. Show queued/running/completed/failed states.
7. Render only the result returned for the current job and show its assumptions/provenance.

## Visual requirements

- Strategy comparison chart with distinct labels for model-based, synthetic-truth, heuristic, random, and oracle methods.
- Budget used/remaining indicator.
- Score/cost plot for risk-priority mode.
- Synthetic gross/net value plot for synthetic-benefit mode only.
- Budget-sensitivity curve.
- Plain-language decision explanation and explicit evidence boundary.

No customer-targeting export, CRM integration, campaign launch, or public-network deployment is in scope.
