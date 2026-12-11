# Phase 5 service layer scaffold

Phase 5 owns the API-to-domain orchestration. Phase 6 must use HTTP contracts and must not import these services directly.

## Planned service modules

- `analytics.py`: load validated Phase 2 churn-score and survival-summary artifacts.
- `risk_priority.py`: solve the budget/capacity allocation objective over Phase 2 snapshot churn-classification scores and validated costs.
- `synthetic_benefit.py`: resolve user cost schedules, create an isolated Phase 4 synthetic input artifact, and invoke the existing Phase 4 engine/CLI contract.
- `cost_schedule.py`: validate default cost and sparse customer-ID overrides; resolve a complete deterministic cost vector.
- `provenance.py`: attach model/artifact/source commit and evidence-class metadata to responses and reports.

## Invariants

- No direct model training inside request handlers.
- No arbitrary client-supplied filesystem paths.
- No customer ID outside the canonical cohort may be accepted.
- No invalid/missing cost is silently replaced by zero.
- No Phase 3 prediction is accepted as deployable treatment effect.
- Phase 4 synthetic-benefit calls must still require known synthetic truth.
- Risk-priority output reports score mass, never prevented churn or ROI.
- Synthetic-benefit output reports scenario value units, never actual profit or ROI.
- Deterministic tie-breaking and budget/capacity constraints are required.
- Preserve local-only API boundary and isolated job directories.

Implementation is intentionally not included in this scaffold.
