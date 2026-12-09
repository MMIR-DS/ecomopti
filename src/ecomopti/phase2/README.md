# Phase 2 — Survival analysis and six-month charge proxy

Phase 2 is a predictive/educational analysis of the public Telco customer snapshot. It is not a causal model and does not estimate the residual six-month churn probability of customers who are already active at a current landmark.

## Scope and interpretation

- `T`: observed duration/tenure in months in the supplied snapshot.
- `E`: churn event indicator.
- Cox PH and Random Survival Forest outputs are predictive survival estimates under this dataset's observation-window assumptions.
- The feature contract excludes `E`, `T`, `customerID`, and raw `tenure` from model features. The exact ordered feature columns are saved with each fitted model.
- The `CLV_6_proxy` target is calculated as Cox six-month survival probability × monthly charges × six months. It is a model-derived illustrative charge proxy, **not observed future revenue, actual CLV, contribution margin, or a customer-specific next-six-month value forecast**.
- The `actual_clv` CSV column is retained as a legacy alias for downstream compatibility only. New code should use `proxy_target`. The `predicted_clv` column is retained for the existing Phase 4 artifact contract; its semantics are the proxy above.
- No generated proxy, risk score, segment, or economic output should be represented as real campaign impact, treatment effect, ROI, or a CRM-ready recommendation.

## Reproducible pipeline

Run Phase 1 first, then:

```bash
python -m ecomopti.phase2.build
```

The build trains Cox PH and RSF, persists their feature contracts, computes the six-month charge proxy, evaluates survival models, and generates descriptive plots.

## Evaluation protocol

- Cox Brier score uses inverse-probability-of-censoring weighting (IPCW), with the censoring distribution estimated from the training split.
- Cox time-dependent discrimination uses cumulative/dynamic AUC with IPCW.
- RSF integrated Brier score uses a time grid constrained to overlapping train/test follow-up support.
- If the training censoring survival estimate reaches zero, test follow-up beyond its last positive support time is administratively censored at that limit for IPCW evaluation. The limit is recorded in the metrics JSON; no censoring weights are extrapolated beyond it.
- Unsupported horizons, invalid probabilities, schema mismatches, and failed predictions raise errors rather than being converted to zero scores.
- Cox bootstrap reports attempted, successful, and failed replicates and rejects intervals below the predeclared 80% success fraction.
- No ordinary binary ROC or calibration curve is reported for right-censored outcomes; a valid IPCW calibration estimator is a separate future task.

## Artifacts

- `models/phase2/cox_model.pkl`, `rsf_model.pkl`: fitted survival models.
- `models/phase2/cox_features.json`, `rsf_features.json`: ordered training feature contracts.
- `models/phase2/*_metrics.json`: survival metrics and bootstrap diagnostics.
- `models/phase2/clv_metrics.json`: metrics for the model-derived proxy target.
- `artifacts/phase2/clv_{train,val,test}_predictions.csv`: customer ID, `proxy_target`, legacy `actual_clv` alias, and `predicted_clv`.
- `artifacts/phase2/customer_segments_test.csv`: descriptive risk/proxy segments only.
- `plots/phase2/*.png`: survival and proxy diagnostics.

## Tests

Artifact-independent Phase 2 contracts and censoring-aware metric tests:

```bash
pytest -q tests/test_phase2_unit.py
```

Artifact-dependent integration checks require a clean Phase 1 run and Phase 2 build:

```bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase2.build
pytest -q tests/test_phase2.py
```

The CI workflow runs the unit suite on Python 3.9 and 3.11, and a clean Phase 1 → Phase 2 integration pipeline on Python 3.11.

## Limitations

The public Telco file is a single snapshot rather than longitudinal transaction or intervention data. It cannot validate actual future revenue, residual survival from a customer-specific landmark, treatment effects, campaign ROI, or real customer targeting. Those claims require appropriate longitudinal and intervention data.
