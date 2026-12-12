# Stage 3 — Prospective Causal Research Readiness Gate

**Current decision: NO-GO / NOT EVALUABLE.** This document defines the evidence required to begin a new real-world causal evaluation. It does not authorize customer targeting, campaign execution, CRM export, production deployment, or ROI claims.

## Why Stage 3 is blocked

The current EcomOpti evidence is exploratory and synthetic:

- The 32-replicate Phase 3 pilot reuses the same Phase 1 covariate rows. It is a conditional Monte Carlo diagnostic, not an independent-population validation sample.
- Historical test-split results are descriptive/contaminated and are not accepted as an independent confirmatory holdout.
- The current benchmark has not established a reliable treatment-effect learner or policy across the tested scenarios.
- Version A combines a known synthetic baseline with an estimated synthetic treatment effect. It is an engineering experiment, not evidence from observed interventions.
- Current economic outputs depend on assumed margin and intervention cost; they are not measured incremental contribution or ROI.
- The old legacy Phase 3 pipeline is quarantined because its stored `true_uplift` is relative churn reduction rather than the outcome-scale estimand.

No additional model tuning, synthetic scenario, or dashboard change can substitute for the missing real-world evidence.

## Entry requirements

Stage 3 may begin only after all of the following are supplied and approved.

| Gate | Required evidence | Acceptance condition |
|---|---|---|
| Data rights and governance | Written authority to use the data, privacy/security review, retention and access rules, data minimization plan | Named owner and documented approval; no secrets or unnecessary direct identifiers in research artifacts |
| Cohort and event clocks | Eligibility date, treatment decision/receipt time, outcome window, churn event date, observation cutoff, censoring definition, exclusions | A reproducible prospective cohort definition; all predictors measured before treatment assignment |
| Treatment assignment | Randomized assignment and adherence preferred; otherwise a defensible target-trial emulation plan | Assignment mechanism, confounders, positivity/overlap, consistency, exchangeability, interference, and missingness assumptions documented before analysis |
| Outcome definition | Operational churn definition and fixed horizon, event/censoring rules, competing events if applicable | One predeclared primary outcome and horizon; no substitution of the historical snapshot label for a prospective event |
| Measured economics | Actual intervention cost schedule, realized contribution margin, customer value/CLV methodology, horizon, discounting and variable costs | Every economic input has a source, unit, timestamp, owner, and validation rule; no silent defaults |
| Independent evaluation | New customer/time cohort held out from all model and policy development | Holdout membership and access are frozen before tuning; no repeated peeking or threshold adjustment |
| Reproducibility | Immutable source-data, cohort, split, feature, model, prediction, metric and environment digests | Every result resolves to one run manifest and exact source commit |
| Operational safeguards | Human review, contact caps, suppression/opt-out, monitoring, rollback, audit trail | Written operating controls approved before any live experiment |

## Pre-registration requirements

Before inspecting the independent holdout, freeze and version:

1. **Target population:** eligibility, exclusions, index date, geography/channel, and intended use.
2. **Estimand:** `tau(x) = E[Y(1)-Y(0) | X=x]`, with `Y=1` denoting churn. A negative effect is beneficial. If a business-facing retention-gain quantity is used, define it explicitly as `-tau(x)`; do not mix it with the outcome-scale effect.
3. **Identification strategy:** randomization protocol or target-trial emulation, covariates, adjustment method, overlap diagnostics, missing-data handling, and sensitivity analyses.
4. **Primary evaluation:** policy value on the independent holdout, compared with no action, random feasible allocation, and the historical-risk baseline. The synthetic oracle is not a real-world comparator.
5. **Safety and harm:** harmful-action rate, subgroup performance, fairness review, capacity/budget constraints, and stopping rules.
6. **Uncertainty:** predeclared confidence-interval method, resampling unit, multiplicity handling, and minimum practical effect.
7. **Economic analysis:** measured value components, cost timing, horizon, discounting, and break-even calculation.
8. **Decision thresholds:** minimum acceptable incremental policy value, uncertainty bound, harm limits, and operational thresholds. These must be selected by the study owner before holdout access, not inferred from observed results.
9. **Reproducibility:** source commit, environment lock, seeds, data/split hashes, model and prediction hashes, metrics, and run-bundle digest.

## GO / NO-GO decision

A GO decision requires every entry gate above to pass and the pre-registered primary policy to meet its predeclared value, uncertainty, safety, and operational criteria on the independent holdout. The decision must be reviewed independently and recorded with the supporting run manifest.

Any missing data right, uncertain event clock, material leakage, inadequate overlap, failed cohort integrity, non-positive or insufficiently certain policy value, unacceptable harm, or unmeasured economic assumption is a NO-GO or a reason to remain NOT EVALUABLE.

A successful synthetic benchmark, a high C-index/AUC, a strong ranking metric, a non-zero optimizer result, or a proven ILP optimum is not by itself a GO condition.

## Current status and next dependency

| Requirement | Current status |
|---|---|
| Real treatment assignment and observed intervention outcomes | Not supplied |
| Prospective cohort and event timestamps | Not established |
| Independent untouched holdout | Not available; historical test split is contaminated |
| Measured campaign costs and realized margins | Not supplied; current economics are assumptions |
| Pre-registered evaluation protocol | Not yet approved |
| Independent review and operational safeguards | Not yet supplied |

**Therefore Stage 3 is prepared but blocked.** The next dependency is an approved real-world data source and study owner who can supply the entry evidence. Until then, keep Phase 3 NO-GO for real-customer targeting and keep Phase 4/5/6 outputs explicitly synthetic or exploratory.
