# Phase 6 — Customer Retention Analytics Dashboard

Phase 6 is a local-only dashboard that consumes the versioned Phase 5 API. It presents observed snapshot analytics and two deliberately separate budget-simulation modes.

## Install and launch

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -r src/ecomopti/phase5/requirements.txt
python -m pip install -r src/ecomopti/phase6/requirements.txt
```

Generate the Phase 1/2 artifacts and the documented Phase 4 known-synthetic-truth example, as described in the [Phase 5 API guide](../phase5/README.md). Then start:

```bash
python run_api.py
python run_dashboard.py
```

Open `http://127.0.0.1:8050`.

Both services bind to loopback. Do not expose either service to a public or shared network. The API has no authentication and is a single-process, single-user demonstration.

## Dashboard areas

### Observed-data analytics

- Displays the Phase 2 snapshot classifier's held-out PR-AUC, ROC-AUC, Brier score, and exploratory Cox/RSF diagnostics.
- Displays the validation-cohort snapshot-score distribution.
- Repeats the source-data limitations: the Telco file is a cross-sectional snapshot, not a prospective churn cohort; survival analysis is exploratory.
- No treatment effects, saved churn, incremental value, or ROI are inferred from snapshot scores.

### Risk-priority simulation

- Uses Phase 2 validation-split snapshot churn-classification scores.
- Accepts a total budget, default intervention cost, optional customer capacity, and sparse `customerID,treatment_cost` CSV overrides.
- Maximizes selected snapshot score mass subject to budget and capacity.
- Reports budget use, selected count, score-mass coverage, and a random-feasible comparator.
- It does not estimate treatment benefit, saved churn, incremental value, or ROI.

### Synthetic treatment-benefit simulation

- Uses only the configured Phase 4 known-synthetic-truth six-month p0/p1 artifact.
- Accepts the same cost schedule and budget inputs plus an explicit synthetic margin-rate assumption.
- Reports synthetic risk-only, greedy, random, and exact-oracle diagnostics.
- The oracle is an upper-bound diagnostic using known generated truth, not a deployable strategy.

## Cost override format

Paste a CSV with exactly these columns:

```csv
customerID,treatment_cost
ID-001,12.5
ID-002,8.0
```

The dashboard validates duplicates, numeric costs, nonnegative values, and membership in the loaded validation cohort. Customers without an override use the default cost. The server repeats validation against its canonical cohort. No customer selection list or CRM export is returned.

## Job and result behavior

- The dashboard submits typed requests to Phase 5 v1 and polls an opaque job ID.
- Completed jobs have reproducible JSON reports under `reports/phase5/jobs/`.
- A failed run is displayed as failed; stale results are not presented as a successful new run.
- All outputs carry `decision_grade: false` and Phase 3 remains NO-GO.
- The interface is not a durable multi-user job system or a production campaign platform.

## Evidence and limitations

- Telco churn predictions classify the current cross-sectional snapshot; they are not validated next-month or next-six-month forecasts.
- Telco survival analysis is exploratory because event dates, account-start dates, extraction cutoff, and cohort sampling design are unavailable.
- Synthetic p0/p1 values are known generated truth; user-entered costs and margin are assumptions.
- Synthetic value units are not observed currency, contribution, profit, or ROI.
- No real-customer targeting, CRM export, campaign launch, public deployment, or production security claim is supported.


## Budget-sensitivity view

The dashboard provides a separate budget-sensitivity action. It evaluates 3–11 budgets over a user-defined positive range while holding the selected mode, candidate cohort, default/per-customer costs, optional capacity, and synthetic margin assumption fixed. The line chart shows:

- Risk-priority: selected snapshot churn-classification score mass (not saved churn or treatment benefit).
- Synthetic treatment-benefit: expected net value in synthetic value units (not observed profit or campaign ROI).

Every point is an independently optimized allocation; the API fails the job if any point lacks a proven optimum. This is a what-if sensitivity view, not an optimizer policy recommendation.
