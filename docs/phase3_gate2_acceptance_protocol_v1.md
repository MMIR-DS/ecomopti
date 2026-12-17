# Phase 3 Gate 2 — policy-inference acceptance protocol v1.0

**Status:** Pre-specified development-only acceptance protocol. This protocol does not authorize validation or locked-test evaluation, customer targeting, CRM export, campaign execution, or production use.

**Protocol date:** 14 December 2026  
**Primary implementation:** `src/ecomopti/phase3/research/abstention_policy_v1.py`  
**PR:** [#57](https://github.com/MMIR-DS/ecomopti/pull/57), open and draft.

## 1. Objective and scope

Evaluate whether the fixed sample-split AIPW policy-value inference procedure has adequate simultaneous lower-bound coverage and exact-null false-action control across the six predeclared development mechanisms.

This is conditional Monte Carlo evidence for the supplied Phase 1 covariate population, fixed train/evaluation split, simulator parameterization, and six registered development mechanisms. It is not evidence of external validity, causal identification in real customers, or robustness to untested mechanisms.

The two registered validation mechanisms have already been exposed in earlier research and are not an untouched confirmation set. The four registered locked-test mechanisms remain untouched. No new validation or locked-test mechanism may be generated or evaluated under this protocol.

## 2. Frozen primary procedure

The following are held fixed throughout this evaluation:

- Primary method: one-sided Student-t lower bounds with Bonferroni correction across the five nonzero policies.
- Primary confidence level: 95%.
- Policy family: S, T, X, R, and DR; no-action has exact value and lower bound zero.
- Nominal capacity: 10%.
- Sample split: existing fixed Phase 1 covariate population and existing deterministic train/evaluation split.
- Nuisance learners, hyperparameters, propensity clipping, AIPW score, policy construction, tie handling, and abstention rule.
- Simulator mechanisms, parameter values, economic assumptions, and root seed.
- The Gaussian multiplier max-t procedure remains a secondary comparator; it cannot replace the primary method based on these results.
- Oracle nuisance and oracle conditional-variance results remain evaluator-only diagnostics and cannot enter fitting, policy construction, or selection.

No learner tuning, nuisance changes, policy-menu changes, confidence-bound changes, capacity changes, seed selection, or method selection are permitted during this run.

## 3. Development scenarios and replicate design

Use exactly the six registered development mechanisms:

1. `dev_randomized_null`
2. `dev_randomized_constant`
3. `dev_randomized_smooth`
4. `dev_observed_null`
5. `dev_observed_constant`
6. `dev_observed_smooth`

Run **500 fresh replicates per mechanism**, for 3,000 mechanism/replicate units total. Use the existing root seed `20261215` and replicate indices **50 through 549 inclusive**. The earlier 0–49 runs are exploratory diagnostics and are not reused in this 500-replicate acceptance sample.

All seed streams remain separated by scenario, replicate, and stream ID as defined by the implementation. No early stopping, optional extension, or seed replacement is allowed after results are inspected.

Each replicate continues to use the same three reported confidence levels (90%, 95%, and 99%); 95% remains the only primary level. The report must preserve all seed manifests, hashes, CPU controls, runtime metadata, and evidence-boundary fields.

## 4. Primary metrics and definitions

### 4.1 Simultaneous lower-bound coverage

For each replicate and mechanism, coverage is one if **all five** primary Student-t/Bonferroni lower bounds are less than or equal to their corresponding simulator oracle policy values. This is the family-wise joint coverage event relevant to selection across the five-policy menu.

For each of the six mechanisms, report the joint-coverage count and rate at 95%.

### 4.2 Exact-null false action

For each exact-null mechanism, a false action occurs if the primary procedure selects any nonzero policy. Under exact null, treatment has no churn effect and the positive treatment cost makes every nonzero policy's true incremental net value negative. No-action is the correct decision.

Report false-action counts and rates separately for:
- `dev_randomized_null`
- `dev_observed_null`

Do not pool the two null mechanisms to conceal a failure in either assignment regime.

### 4.3 Secondary diagnostics

Report, but do not use as acceptance gates or to alter selection:

- Factual and oracle-referenced nuisance calibration.
- Per-policy score skewness, excess kurtosis, and squared-score concentration.
- Correctly standardized maximum row contribution to the sample-mean estimator.
- Effective selected sample size.
- Sample-SE ratios versus plug-in, residual-IPW, and oracle conditional-SE benchmarks.
- Multiplier max-t coverage and false-action rates.
- Sharp-null conditional-randomization results.

The oracle conditional-SE benchmark is not deployable and cannot rescue a failed primary procedure.

## 5. Statistical acceptance criteria

Use exact one-sided Clopper–Pearson binomial confidence limits. Control the family-wise Monte Carlo error across the six coverage mechanisms and the two exact-null mechanisms by Bonferroni allocation.

### G2-A — joint coverage

For each of the six mechanisms, the one-sided Clopper–Pearson lower confidence limit must be at least **0.90**, using per-mechanism α = 0.05/6.

The nominal target remains 95%. The 90% lower-limit floor is a predeclared guardrail against material undercoverage while accounting for finite Monte Carlo precision; it is not a redefinition of the nominal confidence level.

At 500 replicates, this criterion requires at least **466/500** joint-coverage successes in each mechanism.

### G2-B — exact-null false-action control

For each of the two exact-null mechanisms, the one-sided Clopper–Pearson upper confidence limit must be at most **0.05**, using per-mechanism α = 0.05/2.

At 500 replicates, this criterion permits at most **15/500** false actions in each exact-null mechanism.

### G2-C — integrity and reproducibility

All of the following must hold:

- Exactly 500 replicates per each of the six development mechanisms, with replicate indices 50–549.
- All 3,000 replicate units are present exactly once.
- Training and evaluation customer IDs remain disjoint.
- Oracle truth is never used for fitting or policy selection.
- No validation or locked-test mechanism is generated or evaluated.
- Repeated execution of the same frozen commit and seed design reproduces all declared deterministic outputs and hashes under the pinned execution environment.
- All targeted tests and full repository CI pass.

### Overall Gate 2 decision

Gate 2 passes only if G2-A, G2-B, and G2-C all pass. A failure in any single mechanism is a failure of this protocol; performance may not be averaged across mechanisms to offset it.

If any criterion fails, Gate 2 remains **NOT VALIDATED / NO-GO**. Any subsequent estimator, learner, nuisance, policy, capacity, or inference change requires a new protocol version and a new untouched confirmation design. Do not tune against the four locked mechanisms.

## 6. Interpretation boundary and next gate

A pass would support only internal policy-inference validity under the six specified development DGPs and fixed covariate population. It would not establish validity under hidden confounding, structural non-overlap, other mechanism families, new customer populations, or real treatment assignment.

The four locked mechanisms remain reserved. Before Gate 4, define and freeze a genuinely fresh, independently specified holdout mechanism family and its protocol. Previously exposed validation mechanisms are not eligible to serve as an untouched holdout.

## 7. Current evidence before this protocol run

The v1.9.0 50-replicate-per-mechanism replay reused the earlier 0–49 development seed design. At the primary 95% level:

- Joint coverage: 277/300 overall; by mechanism, 43/50 observed-null, 45/50 observed-constant, 45/50 observed-smooth, 49/50 randomized-constant, 48/50 randomized-null, and 47/50 randomized-smooth.
- Exact-null false actions: 8/100 overall; 6/50 observed-null and 2/50 randomized-null.
- The observed-null false-action rate is concerning, but 50 replicates per mechanism produce wide binomial uncertainty and are not sufficient for a final acceptance decision.
- v1.9.0's `max_absolute_standardized_contribution` diagnostic had a scaling error and must not be interpreted. v1.9.1 corrects the row-contribution standardization and reruns the same 0–49 seed design. That correction does not change policy selection, coverage, or false-action results.

**Current verdict:** Gate 2 remains **NOT VALIDATED**. This protocol specifies a larger fresh development-only precision study; it does not authorize Gate 4 or production use.
