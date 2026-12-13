# Phase 3 abstention policy pilot v1.1 — nuisance and coverage diagnostics

**Date:** 13 December 2026  
**Workflow:** [GitHub Actions run 49089128507](https://github.com/MMIR-DS/ecomopti/actions/runs/49089128507)  
**Artifact:** [v1.1 pilot JSON ZIP](https://github.com/MMIR-DS/ecomopti/actions/runs/49089128507/artifacts/16666056283)  
**Evaluated commit:** `2a2b2cfc6fd1840e0145433e4f9cff793922b168`  
**Protocol:** 1.1.0; exploratory development-only diagnostic.

## 1. Execution

- Dedicated abstention policy unit tests passed.
- 6 registered development mechanisms × 5 replicates × 3 confidence levels = 90 policy-selection records.
- 95% primary; 90%/99% sensitivity checks.
- Training/evaluation customer IDs disjoint.
- Oracle propensity and outcome regression were read only after policy predictions and selection; these diagnostics did not alter selection.
- Validation and locked-test mechanisms were not generated or evaluated.

## 2. Selection results

| Confidence | No-action | Nonzero policy selections |
|---|---:|---:|
| 90% | 28/30 | 2/30 |
| 95% | 30/30 | 0/30 |
| 99% | 30/30 | 0/30 |

At 95%, 0/10 exact-null runs selected a nonzero policy. The one-sided 95% binomial upper bound after 0/10 false actions remains 25.9%; this is insufficient to establish a 5% false-action guarantee.

At 90%, the two nonzero selections were:
- `dev_randomized_constant`, S: oracle incremental value +0.199 per eligible customer; no harmful selections in this draw.
- `dev_observed_smooth`, R: estimated LCB +0.109 but oracle incremental value −0.350 per eligible customer; 68.0% harmful among selected customers.

Thus a 90% setting admitted a false-positive policy in the observed-smooth mechanism. At the approved 95% setting, all 30 runs abstained. This is conservative in this pilot and does not demonstrate useful power.

## 3. Nuisance decomposition and lower-bound coverage

The observed-smooth R policy in replicate 3 is the key diagnostic case. Its oracle value was −0.350 per eligible customer. The 95% lower bounds were:

| Score construction | LCB | Covers oracle value? |
|---|---:|---|
| Estimated propensity + fitted outcome nuisances | −0.134 | No |
| Simulator-known propensity + fitted outcome nuisances | −0.193 | No |
| Oracle propensity + oracle outcome regressions | +0.065 | No |

The same replicate therefore under-covered even with oracle nuisances. The estimated propensity was not the sole explanation. This points to finite-sample score variability / lower-bound approximation limitations (or another inference-design issue), not merely logistic propensity misspecification.

Across the 30 scenario/learner cells × 5 replicates at 95%:
- Estimated-nuisance bounds covered 149/150 candidate policy values (99.3%).
- Known-propensity bounds covered 149/150 (99.3%).
- Oracle-nuisance bounds covered 148/150 (98.7%).

These aggregate figures are descriptive only. They pool dependent learner/scenario cells and are based on five replicates per cell; they do not establish nominal 95% coverage. In the observed-smooth R cell, coverage was 4/5 for all three constructions.

Mean nuisance errors in the observed-smooth mechanism were:
- Propensity MAE: 0.0255; RMSE: 0.0331.
- Control outcome-regression MAE: 0.0752.
- Treated outcome-regression MAE: 0.1027.

## 4. Interpretation

1. The approved 95% rule abstained in every run, but the sample is too small to establish either false-action control or useful power.
2. The 90% sensitivity selected one policy whose oracle value was negative.
3. The observed-smooth R lower bound exceeded the true policy value even under oracle nuisance functions. Improving propensity fitting alone cannot resolve this failure.
4. The simple Student-t/Bonferroni approximation should not be treated as a calibrated 95% guarantee. The effective policy is a top-10% subset, so score contributions are sparse and potentially heavy-tailed.
5. The v1.0 run's one 95% nonzero selection was not reproduced in v1.1; however, v1.1 still found a lower-bound coverage miss in the same scenario/replicate cell. A repeat run is being used to check reproducibility.

## 5. Next method to test

Keep 95% as the primary comparison level, but do not use the current Student-t/Bonferroni result as a safety gate. Next compare:
- Current one-sided Student-t/Bonferroni bounds.
- Customer-level multiplier max-t bootstrap simultaneous bounds, preserving dependence across the five candidate policies.
- Oracle-nuisance bounds as evaluator-only calibration diagnostics.

Use more independent development replicates and explicitly record covariate, assignment, outcome, and model seed axes. Test empirical lower-bound coverage and false-action frequency under randomized null and benefit mechanisms before observed confounding. No new validation outcomes should be opened.

**Current verdict:** 95% LCB coverage is NOT VALIDATED; real-customer targeting remains NO-GO.
