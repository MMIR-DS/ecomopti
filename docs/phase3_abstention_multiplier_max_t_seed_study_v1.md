# Phase 3: Multiplier max-t inference pilot and seed study

**Status:** Development-only. Not confirmatory. No customer targeting, CRM export, campaign execution, validation generation, or locked-test generation is authorized.

**Repository branch:** research/phase3-hyperparameter-tuning-v1  
**Current protocol:** v1.7.0  
**Current code commit:** b60740600a4734bc7d98837573c0e7a33688c040  
**PR:** [#57](https://github.com/MMIR-DS/ecomopti/pull/57), open, draft, unmerged.

## 1. Purpose

Compare the existing one-sided Student-t/Bonferroni simultaneous lower confidence bounds with a customer-level Gaussian multiplier max-t procedure for a fixed finite menu of five development policies: S, T, X, R, and DR. The no-action policy has exact incremental value and lower bound zero.

The inference prototype is conditional on the fixed training split, fitted policies/nuisance functions, and evaluation covariates. It does not include training-sample/model uncertainty or covariate-population uncertainty.

## 2. Multiplier max-t definition

For policy \(k\), define the evaluation-customer contribution

\[
Z_{ik}=w_{ik}\,DR_i,
\]

where \(w_{ik}\) is the fixed policy inclusion weight and \(DR_i\) is the sample-split doubly robust incremental-utility score. Let \(\bar Z_k\) and \(s_k\) be the evaluation-sample mean and sample standard deviation.

For bootstrap draw \(b\), draw one independent standard-normal multiplier \(\xi_i^{(b)}\) per evaluation customer and reuse it across all five policies. Compute the one-sided family maximum

\[
T_b^*=
\max_{k\in\{S,T,X,R,DR\}}
\frac{n^{-1/2}\sum_{i=1}^{n}\xi_i^{(b)}(Z_{ik}-\bar Z_k)}
{s_k}.
\]

For confidence level \(1-\alpha\), use the empirical \(1-\alpha\) quantile \(q_{1-\alpha}\) of the multiplier maxima and calculate

\[
LCB_k=\bar Z_k-q_{1-\alpha}\frac{s_k}{\sqrt n}.
\]

Implementation details:
- 9,999 Gaussian multiplier draws per scenario/replicate.
- The same customer multiplier is shared across policies to preserve cross-policy dependence.
- The empirical quantile uses NumPy's higher method.
- Sensitivity levels are 90%, 95%, and 99%; 95% is primary.
- Zero-variance policy scores are handled explicitly.
- No-action remains an exact zero-value/zero-LCB policy.
- Policies and nuisance models are not refit inside the conditional multiplier draws.

The method is exploratory and relies on the usual independent-unit and finite-moment approximation conditions. It does not fix nuisance bias, hidden confounding, positivity violations, interference, or misspecified estimands.

References:
- [DoubleML: multiplier bootstrap and simultaneous confidence bands](https://docs.doubleml.org/stable/guide/se_confint.html)
- [Athey & Wager (2021), Policy Learning with Observational Data](https://doi.org/10.3982/ECTA15732)

## 3. Reproducibility controls

Earlier same-commit repeats without CPU-feature normalization identified different OpenBLAS paths (Cooperlake versus Zen) and produced different learner predictions and policy decisions despite matching input/split/config hashes.

The workflow now fixes:
- OPENBLAS_CORETYPE=Nehalem
- NPY_DISABLE_CPU_FEATURES=AVX,AVX2,FMA3,AVX512F
- Single-thread BLAS/OpenMP controls and PYTHONHASHSEED=0.

Protocol v1.6.0 derives separate labeled SeedSequence streams for:
- Calibration
- Training-data simulation
- Evaluation-data simulation
- Nuisance models
- Each of the five learner fits
- Multiplier bootstrap draws

The actual per-replicate seed manifest, CPU-feature controls, platform metadata, and per-component hashes are written into the report. DGP parameter values and the Phase 1 covariate split remain fixed; parameter uncertainty is not assessed.

### Exact-repeat audit

Workflow [49102933987](https://github.com/MMIR-DS/ecomopti/actions/runs/49102933987) was run twice on the same v1.6.0 commit.

- Full replicate-result records matched 90/90.
- All 29 reproducibility-hash fields matched 90/90, including seed-manifest and multiplier-bootstrap hashes.
- Runtime and seed-design metadata matched exactly.
- Full EcomOpti CI [49102933968](https://github.com/MMIR-DS/ecomopti/actions/runs/49102933968) passed all seven jobs.

This establishes exact repeatability for the tested normalized execution path, not a universal cross-platform guarantee.

## 4. v1.6.0 five-replicate smoke results

The smoke pilot contains six development mechanisms, five replicates per mechanism, and three confidence levels (90%, 95%, 99%).

At the primary 95% level:
- Student-t/Bonferroni and multiplier max-t each selected a nonzero policy in 6/30 records (20%).
- Each method selected a nonzero policy in 1/10 exact-null records (10%).
- The selected policy decisions matched across all 30 records.
- Joint family-wise coverage across all five nonzero policy bounds was 24/30 (80%) for each method.

| Development mechanism | Student-t joint coverage | Multiplier max-t joint coverage |
|---|---:|---:|
| Randomized null | 5/5 | 5/5 |
| Randomized constant | 5/5 | 5/5 |
| Randomized smooth | 4/5 | 4/5 |
| Observed null | 4/5 | 4/5 |
| Observed constant | 2/5 | 2/5 |
| Observed smooth | 4/5 | 4/5 |

The selected-policy oracle audit included negative-value actions under observed-null and observed-smooth confounding. A post-artifact comparison of Student-t joint coverage using estimated nuisances, true propensity with estimated outcome regressions, and oracle nuisances found 24/30, 26/30, and 28/30 covered replicates, respectively. The observed-null miss persisted with oracle nuisances (4/5); the largest improvement was observed-constant (2/5 to 4/5). This indicates that nuisance estimation contributes materially to undercoverage, while the multiplier max-t prototype did not improve joint coverage in this smoke sample. Five replicates per mechanism are too few for a stable coverage estimate, but the results are a material warning.

**Inference status:** Both methods remain NOT VALIDATED and must not be used as customer-safety gates. Real-customer targeting remains NO-GO.

## 5. Completed: 50-replicate-per-mechanism development seed study

Workflow [49103628387](https://github.com/MMIR-DS/ecomopti/actions/runs/49103628387) completed successfully on 13 December 2026. The uploaded artifact is `phase3-abstention-multiplier-seed-study-v1` (SHA-256 `2432705137079d8d97468c3b18dc8367bc97c957a3c5bef5a27e66e4dacf9a70`).

Design:
- 50 independent simulator/model/bootstrap replicates for each of six development mechanisms: 300 mechanism/replicate units.
- 100 exact-null units across randomized-null and observed-confounding-null mechanisms.
- 900 report rows across 90%, 95%, and 99% confidence levels.
- 9,999 Gaussian multiplier draws per unit.
- Fixed Phase 1 covariate split, fixed DGP parameters, and normalized CPU-feature path.
- Protocol verification confirmed no validation or locked-test generation, no oracle training leakage, disjoint training/evaluation customers, and unique seed streams.

At the primary 95% level:

| Metric | Student-t / Bonferroni | Multiplier max-t |
|---|---:|---:|
| Pooled joint family-wise coverage | 277/300 = 92.3%; exact 95% CI [88.7%, 95.1%] | 275/300 = 91.7%; exact 95% CI [87.9%, 94.5%] |
| Exact-null false actions | 8/100 = 8% | 9/100 = 9% |
| One-sided 95% exact upper bound on false-action rate | 14.0% | 15.2% |

Pooled coverage combines six different mechanisms and is descriptive, not a universal coverage guarantee. The multiplier method did not improve on Student-t/Bonferroni; its pooled coverage was lower.

| Development mechanism | Student-t joint coverage | Multiplier max-t joint coverage |
|---|---:|---:|
| Randomized null | 48/50 (96%) | 48/50 (96%) |
| Randomized constant | 49/50 (98%) | 49/50 (98%) |
| Randomized smooth | 47/50 (94%) | 47/50 (94%) |
| Observed-confounding null | 43/50 (86%) | 42/50 (84%) |
| Observed-confounding constant | 45/50 (90%) | 44/50 (88%) |
| Observed-confounding smooth | 45/50 (90%) | 45/50 (90%) |

The main weakness is concentrated in observed-confounding development mechanisms. The development registry does not include hidden confounding or structural non-overlap, so these misses occur in a measured-confounding setting where the simulator's true propensity is available.

For observed-confounding mechanisms, joint coverage across the five policy bounds was 133/150 (88.7%) with estimated nuisances, 134/150 (89.3%) with true propensity and estimated outcome regressions, and 140/150 (93.3%) with oracle nuisances. In observed-null specifically, coverage rose only from 43/50 to 45/50 with oracle nuisances. Nuisance estimation contributes, but does not explain the entire failure.

In exact-null false-action replicates, the selected policy's true expected incremental value was approximately -0.1993 per eligible customer (172 selected customers; -344 total value units). The treatment effect is zero, so the loss is treatment cost. The current `harmful_fraction_selected` diagnostic counts negative treatment effects, not negative net value after treatment cost; it therefore reports zero for these economically loss-making null actions. Future reporting must distinguish effect harm from negative net incremental value.

A descriptive oracle-nuisance diagnostic in observed null found standardized-error SD about 1.33 for the T-learner policy and 1.17 for R; empirical SD of policy-value errors was about 1.28 and 1.13 times mean reported SE, respectively. X and DR were near 1.00. These 50-replicate summaries are not a proven root cause, but motivate policy-specific influence/score-tail and conditional-variance investigation.

**Interpretation:** Neither Student-t/Bonferroni nor multiplier max-t is validated. The multiplier procedure is not a remedy for the observed-confounding undercoverage. Residual misses under oracle nuisances point to finite-sample inference/variance calibration under this evaluation design, not proof that the causal estimand is unidentifiable. All results are development-only; validation and locked-test mechanisms remain untouched.

## 6. Next diagnostic gate

1. Run an exact-null conditional-randomization falsification diagnostic using the known simulator propensity and fixed learned policy weights.
2. Record per-policy score skewness, tail concentration, maximum influence, effective selected sample size, and oracle conditional-variance estimates.
3. Compare conventional Student-t, multiplier max-t, and justified robust/conditional-variance alternatives against the exact-null benchmark.
4. Add a separate negative-net-value fraction metric; retain treatment-effect harm as a distinct quantity.
5. Keep every inference method NOT VALIDATED until a frozen confirmatory protocol and independent precision plan support the claim.

The study is exploratory screening only. Parameter uncertainty and independent covariate-population uncertainty remain unassessed. No customer targeting, CRM export, campaign execution, or production use is authorized.


## 7. v1.7.0 exact-null falsification and variance diagnostics

Protocol v1.7.0 adds evaluator-only diagnostics. They do not change policy weights, policy-selection bounds, or selected-policy decisions.

### Exact-null conditional-randomization max-t test

For exact-null replicates only, condition on the evaluation covariates, observed outcomes, and fixed learned policy weights. Redraw treatment assignments from the simulator's known individual propensities and use the true equal outcome regressions under the sharp no-effect null. The same assignment draw is shared across the five policies. Use 1,999 conditional randomization draws per exact-null replicate.

For policy (k), the test statistic uses the observed policy-value estimate centered at its sharp-null expected net value, (-c n^{-1}\sum_i w_{ik}), and studentized by the exact conditional randomization standard deviation:

```text
Var_A(Vhat_k | X,Y)
  = treatment_value^2 / n^2
    * sum_i [ w_ik^2 * (Y_i - p0_i)^2 / (e_i * (1-e_i)) ]
```

The maximum studentized statistic across the five policies supplies the family-wise reference distribution. The Monte Carlo p-value uses the plus-one correction. This is a simulator-only sharp-null falsification benchmark; it is not a general confidence procedure and is not deployable without the true propensity and sharp-null conditions.

### Oracle conditional-on-X variance diagnostic

Compare the existing sample standard error with the exact oracle standard error under independent Bernoulli treatment and outcome generation:

```text
SE_oracle^2
  = treatment_value^2 / n^2
    * sum_i [ w_ik^2 * {
        p0_i*(1-p0_i)/(1-e_i) + p1_i*(1-p1_i)/e_i
      } ]
```

Record the ratio of sample SE to oracle conditional SE and the effective selected sample size `(sum w)^2 / sum(w^2)`. These are evaluator-only diagnostics and do not alter the primary confidence bounds.

### Economic-loss reporting correction

Keep `harmful_fraction_selected` as the share of selected weight with a negative treatment effect. Add `negative_net_value_fraction_selected` for the share with negative net incremental value after treatment cost. The distinction is material: an exact-null policy can have no negative treatment effects and still lose money because treatment cost is positive.

### v1.7.0 execution status

- Five-replicate v1.7.0 smoke workflow [49106733671](https://github.com/MMIR-DS/ecomopti/actions/runs/49106733671) completed successfully. Its verified artifact matched the earlier smoke artifact byte-for-byte.
- Fifty-replicate v1.7.0 study [49106805688](https://github.com/MMIR-DS/ecomopti/actions/runs/49106805688) completed successfully. All protocol/evidence-boundary checks, summary generation, and artifact upload passed.
- Artifact: `phase3-abstention-multiplier-seed-study-v1-7`, 1,023,897 bytes, SHA-256 `50f5837bef9bfbab63cb40c66180fe6f7ba02705ac0cae41f7bd396b3981b0ff`.
- Full CI [49107341177](https://github.com/MMIR-DS/ecomopti/actions/runs/49107341177) completed successfully; all seven jobs passed, including Python 3.9/3.11 tests, Phase 1→2 artifact integration, packaging, lint/coverage/dependency audit, Phase 5 API, and Phase 6 dashboard.

### v1.7.0 50-replicate results

The primary 95% policy-inference results remained unchanged from v1.6.0:

| Metric | Student-t / Bonferroni | Multiplier max-t |
|---|---:|---:|
| Pooled joint family-wise coverage | 277/300 = 92.3% | 275/300 = 91.7% |
| Exact-null false actions | 8/100 = 8% | 9/100 = 9% |
| One-sided 95% upper bound on exact-null false-action rate | 14.0% | 15.2% |

The multiplier method still does not improve coverage or false-action control.

The conditional-randomization max-t test rejected the sharp no-effect null in 6/100 exact-null replicates (2/50 randomized-null; 4/50 observed-confounding-null). Its one-sided 95% exact upper bound is 11.5%; this is too imprecise to establish a 5% false-rejection guarantee. It is a simulator-only benchmark, not a deployable policy rule.

### False-action decomposition

| Method / diagnostic | Randomized null | Observed-confounding null | Pooled |
|---|---:|---:|---:|
| Student-t / Bonferroni, estimated nuisances | 2/50 | 6/50 | 8/100 |
| Student-t / Bonferroni, known propensity | 2/50 | 4/50 | 6/100 |
| Student-t / Bonferroni, oracle nuisances | 1/50 | 4/50 | 5/100 |
| Oracle nuisances + exact oracle conditional SE (counterfactual) | 1/50 | 2/50 | 3/100 |
| Multiplier max-t, estimated nuisances | 2/50 | 7/50 | 9/100 |

The oracle conditional-SE row is a diagnostic counterfactual: it retains the oracle-nuisance point estimates and Bonferroni critical value but replaces the empirical sample SE with the exact conditional SE from simulator truth. It is not available in real deployment. It reduces the oracle-nuisance false actions from 5/100 to 3/100, with the two reductions occurring in observed confounding.

### Selection-conditioned variance underestimation

Across all policies and replicates, average sample/oracle conditional-SE ratios were close to 1.0. However, among the false-action selections the ratios were substantially lower:
- Student-t false-action selections: mean ratio 0.845 overall; 0.811 in observed-null cases.
- Multiplier max-t false-action selections: mean ratio 0.819 overall; 0.782 in observed-null cases.
- The multiplier-only observed-null false action had a ratio of 0.605.
- Effective selected sample sizes in these cases were about 172 customers.

This is a selection-conditioned pattern: the policies that cross the positive-LCB threshold tend to be precisely those whose empirical sample SE is unusually small relative to the exact conditional variance. The multiplier procedure reuses the same weighted score contributions and studentization, so it inherits this weakness rather than correcting it.

The randomization test rejected in all three cases that remained positive under the oracle conditional-SE counterfactual. Three additional randomization rejections did not yield positive net-value LCBs under that counterfactual; the randomization test addresses the sharp no-effect null, not the business profitability threshold.

### Updated interpretation

The evidence now supports at least two interacting failure sources:
1. Nuisance-estimation error can shift policy-value estimates and create additional false actions.
2. Empirical standard errors can understate conditional variance in the selected tail, especially for T/R policies under observed confounding.

A small number of exact-null randomization extremes remain even with oracle nuisances and oracle conditional SE; the 6/100 randomization rejections are statistically compatible with a 5% test given the current sample size. No single cause explains every false action. The multiplier max-t procedure is not a remedy.

### Next: v1.8 conditional-variance estimator comparison

1. Add an evaluator-only Bernoulli plug-in conditional SE using estimated propensity and outcome nuisance predictions.
2. Add an evaluator-only residual-based inverse-propensity conditional variance estimator.
3. Compare both against the existing empirical sample SE and the oracle conditional-SE benchmark.
4. Report joint coverage, exact-null false actions, selected-policy net value, and per-policy calibration across all six development mechanisms.
5. Keep the current primary policy-selection rule unchanged during the comparison. Do not evaluate validation or locked-test mechanisms until the diagnostic protocol and precision plan are frozen.


The conditional-randomization diagnostic tests the sharp no-effect null only. It does not establish coverage under non-null heterogeneous effects, hidden confounding, weak overlap, interference, or uncertainty from training and policy learning. The oracle conditional variance is a diagnostic benchmark, not a replacement estimator. All policy-value inference remains NOT VALIDATED; validation and locked-test mechanisms remain untouched; no customer targeting or production use is authorized.
