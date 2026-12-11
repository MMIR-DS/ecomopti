# Phase 2 — Predictive analytics and exploratory survival analysis

Phase 2 combines observed-data snapshot churn classification, exploratory survival analysis on the public Telco snapshot, and a separate synthetic validation laboratory.

## 1. Observed Telco snapshot churn classification

Run Phase 1 first, then:

```bash
python -m ecomopti.phase2.classification
```

The classifier compares regularized Logistic Regression and HistGradientBoostingClassifier. Models are fitted on train only; candidate selection and F1 threshold selection use validation only; the selected model is evaluated once on the held-out test split. Candidate selection uses validation PR-AUC, with Brier score as a tie-break. The model, validation/test predictions and metrics are saved beneath artifacts/phase2/classification/.

The target is the current snapshot Churn label. Since the source has no prediction timestamp or prospective follow-up, this is **snapshot classification**, not a validated future churn forecast. Scores are not treatment effects, retention uplift or ROI. The model excludes E, T, and customerID from features; raw tenure remains a contemporaneous snapshot feature, so prospective claims are explicitly out of scope.

Metrics include ROC-AUC, PR-AUC, Brier score, log loss, 10-bin expected calibration error, validation-selected threshold, confusion matrix, precision, recall and F1. Validation and test prediction files retain customer IDs only for local artifact alignment; they are not CRM exports or targeting instructions.

## 2. Survival analysis on Telco — exploratory

The existing Cox PH, Random Survival Forest, Kaplan–Meier/segment curves, and censoring-aware diagnostics remain in Phase 2. The event/duration fields are derived from current churn status and reported tenure, not dated longitudinal event records. Missing event dates, account-start dates, extraction cutoff and cohort sampling design limit the interpretation. Do not claim validated residual lifetime, future six-month survival or observed CLV. The six-month charge output remains a model-derived proxy only.

Run the existing survival/proxy pipeline:

```bash
python -m ecomopti.phase2.build
```

## 3. Synthetic predictive validation laboratory

Generate the controlled datasets:

```bash
python -m ecomopti.phase2.synthetic.build --n 5000 --seed 42
```

Then fit predeclared classification and survival models against the generated truth:

```bash
python -m ecomopti.phase2.synthetic.evaluate
```

This creates a classification DGP with known conditional probabilities, a Weibull PH survival DGP, and a time-varying non-PH survival DGP. Survival outputs contain true event times, censoring times, observed times, event indicators, and exact survival truth at declared horizons. Each generator emits deterministic stratified 70/15/15 splits and a JSON manifest with parameters and file checksums.

The evaluator selects the classification candidate on validation PR-AUC (known-probability MSE as tie-break), then reports held-out test classification metrics and probability-recovery error. Cox PH and Random Survival Forest are compared on each survival scenario using held-out per-row error against exact conditional survival truth at declared horizons. This is a controlled known-truth recovery experiment, not evidence of transfer to Telco.

Phase 2 synthetic generators validate prediction/survival methods. They are separate from Phase 3 causal/uplift generation and do not provide treatment effects to Phase 4.

## Tests

```bash
pytest -q tests/test_phase2_unit.py tests/test_phase2_predictive.py
```

Artifact-dependent survival integration tests still require a clean Phase 1 run followed by the existing Phase 2 survival/proxy build and pytest -q tests/test_phase2.py.

## Limitations

The Telco file is a cross-sectional snapshot. It cannot validate prospective churn forecasting, actual future revenue, residual survival from a customer-specific landmark, treatment effects, campaign ROI or real customer targeting. Synthetic performance is conditional on the declared DGP and does not establish transfer to Telco customers.
