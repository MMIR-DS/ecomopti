# Phase 3 development-only hyperparameter search results v1

**Run:** [GitHub Actions 49077664513](https://github.com/MMIR-DS/ecomopti/actions/runs/49077664513)  
**Branch:** `research/phase3-hyperparameter-tuning-v1`  
**Commit:** `5e0f7af23e0a152a89fda5e434db615464257243`  
**Protocol:** `phase3_hyperparameter_tuning_protocol_v1.md`, v1.0.0  
**Status:** completed exploratory development search; not confirmatory and not decision-grade.

## 1. Execution and boundary checks

- 5 learners × 5 candidates (baseline plus 4 randomized candidates) × 3 data seeds × 6 leave-one-development-mechanism-out folds = **450 successful fits**.
- Every candidate completed 18/18 folds; no fit failures.
- Data seeds: 101, 211, 307. Search seed: 20261213.
- Development mechanisms: randomized null, randomized constant, randomized smooth, observed-confounding null, observed-confounding constant, observed-confounding smooth.
- Total measured fit/evaluation time summed across trials: 1,350.30 seconds.
- Oracle-training leakage flag: false; predictions were frozen before oracle reads.
- Validation generated/evaluated: false/false. Locked test generated/evaluated: false/false.
- Fixed Phase 1 development covariate hash: `3b4a88d7f1bb2fefdb6cba838382593ff3ded4d34b622a45dd5e05ee3f166010`.
- Full JSON artifact: `phase3-development-tuning-search-v1`; SHA-256 `31872059e286015d203b84aa15e5ca1f55e719dff35b1cef7fb19a52962ff194`.

The six scenario folds are leave-one-development-mechanism-out folds. The estimator's internal cross-fitting count remained fixed at five for R/DR nuisance estimation. This search therefore spans three simulator data seeds, but it does not vary the covariate population or DGP parameter distribution.

## 2. Candidate scores

Primary score is mean held-out development CATE PEHE (lower is better). Candidate index 0 is the fixed baseline. Deltas are candidate minus baseline.

| Learner | Candidate 0 baseline | Candidate 1 | Candidate 2 | Candidate 3 | Candidate 4 | Selected |
|---|---:|---:|---:|---:|---:|---|
| S | 0.026847 | 0.026333 (-0.000514) | **0.024781 (-0.002066)** | 0.030561 (+0.003714) | 0.029500 (+0.002653) | 2 |
| T | 0.045509 | 0.049605 (+0.004096) | **0.038540 (-0.006968)** | 0.162385 (+0.116876) | 0.137835 (+0.092326) | 2 |
| X | 0.037980 | **0.032141 (-0.005840)** | 0.079745 (+0.041765) | 0.155731 (+0.117750) | 0.060494 (+0.022514) | 1 |
| R | 0.045837 | 0.119090 (+0.073253) | 0.073730 (+0.027892) | 0.076864 (+0.031027) | **0.040159 (-0.005678)** | 4 |
| DR | **0.046840** | 0.072539 (+0.025700) | 0.048162 (+0.001322) | 0.104175 (+0.057335) | 0.070235 (+0.023395) | 0 (baseline) |

The selected candidate improved PEHE on 13/18 paired folds for S, 18/18 for T, 18/18 for X, and 18/18 for R. DR retained its baseline because every sampled candidate scored worse. These are internal selection results: selecting the minimum among candidates on these same development folds creates selection optimism. They are not unbiased estimates of post-selection performance.

## 3. Selected configurations

All parameters below are provisional configurations selected by minimum mean development PEHE, not globally optimal settings.

| Learner | HGB learning rate | Iterations | Leaves | Min leaf | L2 | Propensity C | Clip |
|---|---:|---:|---:|---:|---:|---:|---|
| S | 0.052496 | 100 | 3 | 10 | 0.007576 | — | — |
| T | 0.073374 | 100 | 3 | 80 | 1.019331 | — | — |
| X | 0.026214 | 200 | 3 | 20 | 0.004445 | 425.016 | [0.025, 0.975] |
| R | 0.031998 | 50 | 15 | 40 | 0.110463 | 289.336 | [0.025, 0.975] |
| DR | baseline | baseline | baseline | baseline | baseline | baseline | baseline |

Propensity parameters apply to X/R/DR; DR selected the original baseline, so no tuned overrides are recommended for it. Other fixed estimator settings, including cross-fitting folds and random-state rules, were unchanged.

## 4. Estimation and policy trade-offs

Comparison below is fixed baseline → selected candidate, averaged across the 18 development folds at 10% nominal capacity.

| Learner | PEHE | Rank correlation | Mean policy net value | Harmful fraction selected | Exact-null false-action fraction |
|---|---:|---:|---:|---:|---:|
| S | 0.026847 → 0.024781 | 0.5748 → 0.8467 | 71.53 → 55.70 | 0.17% → 0.00% | 9.57% → 6.11% |
| T | 0.045509 → 0.038540 | 0.2252 → 0.2992 | -50.17 → 46.52 | 6.30% → 3.41% | 10.00% → 10.00% |
| X | 0.037980 → 0.032141 | 0.2734 → 0.4017 | -55.43 → 60.39 | 6.16% → 2.70% | 10.00% → 10.00% |
| R | 0.045837 → 0.040159 | 0.2478 → 0.2427 | -84.87 → -68.46 | 7.26% → 7.13% | 10.00% → 10.00% |
| DR | 0.046840 → 0.046840 | 0.2351 → 0.2351 | -159.05 → -159.05 | 9.96% → 9.96% | 10.00% → 10.00% |

Policy net value is synthetic and conditional on the simulator's treatment-value and cost assumptions. A positive average across mechanisms does not imply consistent benefit: R and DR remain negative on average, and all selected policies continue to make false actions in exact-null folds. S reduces its null false-action fraction, but it remains material and the mean null policy value remains negative. T/X also retain the full 10% false-action fraction in null mechanisms.

The policy function only chooses among positive predicted net-value scores, but estimated effects can be biased enough that some null-mechanism scores still appear positive. The fixed-capacity limit is an upper bound, not a mandate to act; the current result demonstrates that the model/ranking pipeline does not yet reliably abstain under the null. Do not make customer-targeting or safety claims from this benchmark.

## 5. Interpretation

1. **PEHE improved for four of five learners within this bounded candidate sample.** The largest absolute reductions were T and X; DR's baseline remained best among its five candidates.
2. **The selected candidates are not uniformly better decision policies.** S's mean synthetic policy value fell despite lower PEHE; R remained negative; T/X improved from negative to positive averages but still failed exact-null abstention.
3. **Search instability is visible.** Several candidates had much worse PEHE than baseline, especially for T/X/R/DR. Five candidates are a small search budget and do not establish a stable optimum.
4. **Null behavior is a gating concern.** False actions persist across seeds and learners, and null policy value is negative. A separate abstention/decision-threshold protocol is needed before any policy is considered safe.
5. **Identification is unchanged.** Hyperparameter tuning cannot resolve latent confounding, positivity/overlap failures, or mechanism shift.

## 6. Decision and next gate

- Development search execution: **PASS** (all 450 fits completed).
- Selected configurations: **PROVISIONAL**, frozen only for the next one-time validation assessment.
- Scientific validity / real-customer causal validity: **NOT ESTABLISHED**.
- Policy safety / no-action behavior: **NO-GO for targeting**.
- Validation mechanisms: still untouched; may now be used once for a post-freeze external mechanism assessment, with no retuning.
- Locked-test mechanisms: remain untouched pending a complete confirmatory protocol and precision plan.
- No production deployment, CRM export, customer targeting, or campaign execution is authorized.

The next step is to run the frozen baseline-versus-selected configuration comparison once on the two reserved validation mechanisms. Report it as an external mechanism diagnostic only; do not tune again based on those results. If the validation result motivates new tuning or threshold selection, it must be versioned as a new exploratory protocol and cannot reuse the same validation set as an untouched final test.

## 7. CI verification

The general CI workflow [49077664473](https://github.com/MMIR-DS/ecomopti/actions/runs/49077664473) completed all seven jobs successfully on commit `5e0f7af23e0a152a89fda5e434db615464257243`: Python 3.9 tests, Python 3.11 tests, lint/coverage/dependency audit, packaging/optional dependency smoke, Phase 5 API tests, Phase 6 dashboard tests, and Phase 1→Phase 2 artifact integration.
