# Stage C nested cross-fitting sensitivity v0.1

**Status:** Exploratory sensitivity only. This protocol does not replace the historical fixed-holdout C2/C3/C4 or Stage D studies and does not produce a confirmatory GO/NO-GO verdict.

## Scope and data contract

- The empirical population is the original Telco Phase 1 data only.
- Train, validation, and test are recombined only after validating disjoint, non-null customer IDs and identical feature schemas. Every original customer occurs exactly once per simulation context.
- One frozen v2 baseline-risk and propensity realization is generated using the original Phase 1 training split only. Its (p_0(X)) and (e(X)) fields are reused in every cross-fit fold and simulation context.
- Each context generates one treatment assignment (A_i) and one observed six-month churn outcome (Y_i) per customer. Those values are never regenerated as the customer moves between inner or outer folds.
- Treatment, outcome, response heterogeneity, and economics are synthetic. The cross-fit uses the same Telco covariates; repeated contexts quantify simulation variation conditional on this fixed finite population, not external-population representativeness.

## Nested design

- Five stratified outer folds based on historical churn (E). Each customer is outer test exactly once.
- Within each outer-training set, four stratified inner folds produce out-of-fold predictions for every training customer exactly once.
- Two pre-specified S-Learners (HistGradientBoosting and regularized interaction logistic) are evaluated using the inner OOF predictions.
- For each candidate, a capacity-constrained policy is scored with AIPW/DR net-benefit contributions using the known design propensity. Candidate selection uses Bonferroni simultaneous one-sided 95% lower bounds across the two candidates; no-action is selected unless the best LCB is positive.
- The selected model is refit on the full outer-training set and evaluated on its untouched outer-test fold. A deployable risk-priority comparator is fitted on outer-training controls only. Simulator truth is evaluation-only.
- Out-of-fold test contributions are aggregated within each simulation context. The five folds are nested components, not five independent Monte Carlo units.

## Exploratory scenarios

Thirty independent response/assignment/outcome contexts are run for each of four scenarios:

- Exact null effect.
- Constant +2 pp absolute churn reduction.
- Heterogeneous +2 pp training-population mean target.
- Heterogeneous +3 pp training-population mean target.

Heterogeneous scenarios add a 0.5 pp standard-deviation response shape, standardized using the original training split only. The realized mean effect over the full recombined Telco population is recorded separately; the target anchor is not assumed to equal that realized full-population mean.

## Reported diagnostics

Per context: selected model counts by outer fold; intervention and selected fractions; simulator-truth and DR policy value per 1,000; customer-level influence-function standard error and interval; interval coverage against simulator truth; advantage over risk priority; oracle regret; selected mean churn reduction; adverse and non-beneficial selected shares; synthetic gross benefit and treatment cost.

Across contexts: means, standard deviations, Monte Carlo standard errors, and all failed context/scenario records. A null intervention frequency is descriptive at this stage, not a calibrated 5% type-I error claim. The within-context DR standard error is descriptive; Monte Carlo uncertainty is assessed across independent simulation contexts.

## Run

```bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase3.benchmark_crossfit --contexts 30 --seed 20261212 --output artifacts/phase3/crossfit
```

The workflow uploads `crossfit_context_metrics.csv`, `crossfit_summary.csv`, `failure_log.csv`, `manifest.json`, and runtime/dependency manifests. Protocol ID: `stage_c_nested_crossfit_v0.1_exploratory`.

## Interpretation limits

- This is not a new empirical treatment dataset or a real campaign evaluation.
- The procedure estimates the performance of a cross-validated policy-learning procedure; it does not estimate one single fitted production policy.
- Reusing the same Telco population across contexts does not establish generalization to other telecom populations.
- No practical MDE, synthetic value tolerance, or formal confirmatory acceptance gate is approved yet.
- A fresh independent confirmation is required after the user approves and freezes the decision thresholds and protocol.
