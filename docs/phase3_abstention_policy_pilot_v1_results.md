# Phase 3 abstention policy pilot v1.0 — initial results

**Date:** 13 December 2026  
**Workflow:** [GitHub Actions run 49088549230](https://github.com/MMIR-DS/ecomopti/actions/runs/49088549230)  
**Artifact:** [pilot JSON ZIP](https://github.com/MMIR-DS/ecomopti/actions/runs/49088549230/artifacts/16665112893)  
**Evaluated commit:** `97cdc56997da04a393fb9233a0a9757749b71670`  
**Status:** exploratory development-only pilot; not confirmatory or decision-grade.

## Protocol

- Primary simultaneous policy-value lower confidence level: **95%**, approved for this exploratory prototype.
- Sensitivity levels: 90% and 99%.
- Policy menu: no-action plus five frozen S/T/X/R/DR positive-predicted-net-value policies.
- Family-wise one-sided bounds: Student-t approximation with Bonferroni correction across the five nonzero policies. No-action has known incremental value and lower bound exactly zero.
- 10% nominal capacity.
- Six registered development mechanisms, five replicates each, 30 mechanism/replicate evaluations per confidence level.
- Policy and nuisance models fitted on a training customer split; DR value evaluated on a disjoint customer split.
- Fitting and policy selection use factual X/A/Y only. Oracle truth is read only after the policy and LCB selection are frozen.
- Validation and locked-test mechanisms were not generated or evaluated.

## Results

At 95%:
- 29/30 runs selected no-action.
- 0/10 exact-null runs selected a nonzero policy.
- One run selected R-Learner on `dev_observed_smooth` with estimated LCB **+0.004985 per eligible customer**.
- The oracle value of that selected policy was **−0.372051 per eligible customer** (−642.16 total), and **73.3%** of selected customers were truly harmed in the simulator.
- R-Learner lower-bound coverage on `dev_observed_smooth` was 4/5 (80%); all other learner/scenario cells were 5/5 in this small sample.

Sensitivity:
- 90%: 2/30 nonzero policies selected.
- 95%: 1/30 nonzero policies selected.
- 99%: 0/30 nonzero policies selected.

The zero false-action observation in 10 exact-null replicates is not evidence of a 5% false-action guarantee. The one-sided 95% binomial upper confidence bound after 0/10 events is approximately **25.9%**.

## Interpretation

**The 95% rule is implemented but its coverage is not validated.** The positive lower bound for one policy whose oracle value was negative is a false-positive decision. The 5-replicate-per-mechanism design is too small to estimate nominal coverage. No customer-targeting or safety claim follows.

The initial false positive may reflect propensity estimation error, outcome nuisance error, finite-sample instability, or shortcomings in the simple Student-t/Bonferroni approximation. It requires decomposition before changing the estimator.

## v1.1 diagnostic follow-up

The v1.1 pilot adds post-selection evaluator-only comparisons:
1. Estimated-propensity DR bounds (the actual selection method).
2. DR bounds using the simulator's known propensity but the same fitted outcome nuisances.
3. DR bounds using oracle propensity and oracle outcome regressions.

These diagnostic bounds are computed only after policy selection and cannot change the selected policy. Nuisance errors and coverage are reported separately. The purpose is to locate the source of the v1.0 false positive, not to create a deployable oracle-assisted method.

## Current verdict

- Pilot execution v1.0: passed its evidence-boundary checks.
- 95% policy-value LCB coverage: **NOT VALIDATED**.
- Real-customer targeting: **NO-GO**.
- No validation or locked-test outcomes have been accessed.
- No production deployment, CRM export, campaign execution, or real-customer targeting.
