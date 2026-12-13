# Phase 3: Multiplier max-t inference pilot and seed study

**Status:** Development-only. Not confirmatory. No customer targeting, CRM export, campaign execution, validation generation, or locked-test generation is authorized.

**Repository branch:** research/phase3-hyperparameter-tuning-v1  
**Current protocol:** v1.6.0  
**Current commit:** 5945fe5c7693e07486e2fe3797ef425562d8fa09  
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

## 5. Next development seed study

Run 50 independent simulator/model/bootstrap replicates for each of the six fixed development mechanisms:
- 300 mechanism/replicate units overall.
- 100 exact-null units across the two null mechanisms.
- 900 report rows across the three confidence levels.
- Keep 9,999 multiplier draws, the fixed Phase 1 covariate split, fixed DGP parameters, and normalized CPU-feature path.

Report:
- Per-mechanism and pooled joint family-wise coverage for both methods.
- Exact binomial confidence intervals for coverage.
- Exact-null false-action counts and one-sided 95% Clopper–Pearson upper bounds.
- Nonzero selection rates and oracle policy values by mechanism.
- 90%/99% sensitivity results.
- Reproducibility hashes and seed manifests.

At 50 replicates per mechanism, nominal-95% coverage Monte Carlo standard error is approximately 3.1 percentage points. With 100 exact-null replicates, zero false actions gives a one-sided 95% exact upper bound of approximately 2.95%; one false action gives approximately 4.66%.

This is an exploratory screening study, not a confirmatory guarantee. Validation and locked-test mechanisms remain untouched. Parameter uncertainty remains outside the study.
