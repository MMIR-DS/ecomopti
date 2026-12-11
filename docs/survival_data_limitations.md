# Phase 1 survival-data provenance and limits

## What the public snapshot contains

Phase 1 derives exploratory survival fields from the public Telco churn snapshot:

- Event indicator: E = 1 when the current Churn field is Yes, otherwise 0.
- Duration: T = reported tenure in whole months.
- Tenure is required. Missing, non-numeric, or fractional values are rejected during cleaning; they are not imputed to zero. The snapshot does not contain enough information to reconstruct a missing duration.
- Interpretation used by the code: churned customers are treated as having an observed event at their reported tenure; customers marked No are treated as right-censored at their reported tenure.

## What the source does not establish

The source file does not provide event timestamps, account-start timestamps, a dated extraction/snapshot boundary, or a documented cohort sampling design. The account-start origin and right-censoring interpretation are assumptions inferred from the fields, not independently verified event-history records.

A public cross-sectional customer snapshot may contain prevalent-cohort or length-biased sampling. The available fields do not let this project quantify or rule out that bias. Stratified train/validation/test splits do not repair a missing cohort design or create independent longitudinal follow-up.

## Permitted interpretation

Phase 2 results are exploratory survival-model outputs conditional on this snapshot and its assumed duration/event construction. They are not validated time-to-event inference, causal effects, future churn forecasts with a verified observation origin, or externally generalizable customer lifetime estimates.

A stronger study requires documented cohort entry, event/censoring dates, a known observation cutoff, and a defensible sampling/inclusion mechanism. Do not infer or synthesize those missing dates.

The Phase 1 manifest records the snapshot-derived provenance limits and the tenure rejection contract with each generated run so downstream artifacts retain the data-provenance warning.
