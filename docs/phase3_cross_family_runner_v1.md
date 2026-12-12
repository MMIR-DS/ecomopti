# Phase 3 cross-family validation runner v1

## Status

This is an exploratory development/validation runner. It does not perform confirmatory evaluation, select a winning learner, freeze acceptance thresholds, or access locked-test scenarios. It is intended to verify the data flow and train/validation boundary before a separate Monte Carlo precision plan is approved.

## Data flow

1. Validate covariate-only development and validation frames, requiring distinct IDs and an identical feature contract.
2. For each registered development scenario, fit feature scaling and assignment calibration using development covariates only, then generate factual treatment/outcome data.
3. Pool only the factual development datasets. The learner receives X, A, and Y; no oracle columns or scenario IDs are model features.
4. Fit the fixed S/T/X/R/DR learner suite.
5. For each registered validation scenario, fit its assignment calibration on development covariates, generate validation factual data, and compute all learner predictions.
6. Only after predictions are frozen, read evaluator-only oracle truth to compute CATE and policy diagnostics.
7. Do not generate or evaluate locked-test scenarios.

## Metrics

- CATE: RMSE/PEHE, MAE, bias, rank correlation, and beneficial/harmful fractions.
- Policy: expected net value at the supplied capacity fractions, no-action baseline, oracle upper bound, regret, and harmful-treatment fraction selected.
- Economic values and treatment costs remain synthetic simulator inputs.

The policy sign convention is tau(x)=E[Y(1)-Y(0)|X=x]; negative tau indicates churn reduction. Predicted net value is (-predicted_tau) times synthetic treatment value minus synthetic treatment cost.

## Required inputs and controls

The caller must supply distinct development and validation covariate frames, an identifier column, capacity fractions, and independent data/model seeds. The runner rejects outcomes, treatment fields, IDs as model features, oracle columns, duplicate identifiers, overlapping development/validation identifiers, mismatched feature order, and unsupported learner/configuration settings.

The registry currently has six development scenarios and two validation scenarios. The runner uses those exact registry partitions; it does not accept arbitrary scenario lists and does not request the locked-test partition.

## Limitations

- Two validation scenarios provide a wider but still limited validation surface; parameter and population diversity remain untested.
- The development environments reuse the supplied development covariate rows; they are separate stochastic treatment/outcome draws, not independent customer populations.
- The validation covariate frame must be genuinely separate from development rows, but this does not establish population generalization.
- No parameter-seed axis, precision-based replicate count, uncertainty calibration, abstention, primary estimand, minimum effect of interest, or acceptance thresholds are implemented.
- No locked-test generation or evaluation is performed.
- Synthetic outcomes and economics do not establish real-customer causal validity or campaign ROI.

## Next step

Before any locked evaluation, define the independent seed axes and Monte Carlo precision target, freeze primary estimands and acceptance thresholds, and create a new covariate population or explicitly restrict the scientific claim to the supplied fixed covariate distribution.
