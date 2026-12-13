# Phase 3 Monte Carlo precision pilot v1

## Purpose

Estimate how much the fixed five-learner benchmark metrics vary when simulator
randomness and learner random states change, while keeping the supplied
development and validation covariate rows fixed. This is a planning study for
the eventual replicate count, not a confirmatory evaluation or a model-selection
exercise.

## Fixed learner settings

Every run records the complete versioned learner configuration in its report.
The current baseline uses the HistGradientBoosting configuration documented in
[phase3_meta_learner_comparison.md](phase3_meta_learner_comparison.md), a
LogisticRegression propensity model, five-fold nuisance cross-fitting for R/DR,
and the fixed propensity clipping rule. No hyperparameter tuning is performed.

## Seed design

The default pilot crosses:

- 12 parent data seeds: 101, 211, 307, 401, 503, 607, 709, 809, 907, 1009, 1103, 1201.
- 2 learner model seeds: 41 and 73.
- 24 total benchmark fits, each evaluating both registered validation scenarios
  for all five learners.

Each simulator parent data seed deterministically spawns separate hidden-U,
assignment, and outcome random streams. The assignment and outcome child
streams are statistically separate but are not independently crossed as
top-level seed axes in this pilot. The model-seed axis is varied separately.
DGP parameters remain fixed at the registry and simulator defaults; there is no
parameter-seed axis and no parameter-distribution uncertainty estimate.

The pilot uses Phase 1 train and validation feature frames. It excludes E and T
from the simulator inputs and never loads the Phase 1 test split. It is
therefore conditional on these fixed covariate rows, not a new-population
experiment.

## Metrics and precision summaries

For each validation scenario and learner, the report summarizes across
replicates:

- CATE RMSE/PEHE, MAE, bias, and rank correlation.
- At each configured capacity: policy net value, net value per eligible unit,
  selected fraction, harmful-treatment fraction, and regret versus the
  simulator oracle.
- Mean, sample standard deviation, standard error, and a two-sided 95% Student-t
  interval for each metric.
- The observed interval half-width relative to the replicate sample SD.
- Planning-only replicate-count projections for relative interval half-widths
  of 25%, 20%, and 10% of the observed sample SD.

The projections are mathematical precision diagnostics based on the pilot
variance. They are not scientific acceptance thresholds. A small pilot can
underestimate or overestimate variance; the next seed count should be selected
after examining scenario-specific variance and runtime, and should be frozen
before a confirmatory protocol.

## Run

After Phase 1 artifacts are generated:

```bash
PYTHONPATH=src python scripts/run_phase3_monte_carlo_precision.py --smoke
PYTHONPATH=src python scripts/run_phase3_monte_carlo_precision.py
```

The full run writes
`reports/phase3/monte_carlo_precision_v1/precision_report.json`.
The smoke mode uses two data seeds and one model seed and exists only to verify
the end-to-end script contract.

## Initial pilot results (13 December 2026)

The 24-run pilot completed successfully on fixed Phase 1 covariate frames
(4,930 development rows; 1,056 validation rows; 29,580 pooled factual
development rows per replicate). Workflow run:
[49042958335](https://github.com/MMIR-DS/ecomopti/actions/runs/49042958335).
The report artifact is `phase3-monte-carlo-precision-v1`.

Mean total synthetic net value at 10% capacity is shown with the 95% Monte
Carlo interval half-width. The no-action policy has value zero in both
scenarios.

| Validation scenario | Learner | CATE RMSE/PEHE | Mean net value ± 95% half-width | Harmful fraction selected |
|---|---|---:|---:|---:|
| Poor overlap + sparse benefit | S | 0.01639 | 81.50 ± 44.17 | 0.000 |
| Poor overlap + sparse benefit | T | 0.03454 | 24.00 ± 24.82 | 0.000 |
| Poor overlap + sparse benefit | X | 0.02732 | 24.33 ± 31.31 | 0.000 |
| Poor overlap + sparse benefit | R | 0.03439 | 18.26 ± 28.29 | 0.000 |
| Poor overlap + sparse benefit | DR | 0.03542 | 6.70 ± 27.68 | 0.000 |
| Nonlinear confounding + piecewise benefit/harm | S | 0.03771 | -390.17 ± 94.75 | 0.772 |
| Nonlinear confounding + piecewise benefit/harm | T | 0.05363 | -403.00 ± 26.98 | 0.557 |
| Nonlinear confounding + piecewise benefit/harm | X | 0.04810 | -403.00 ± 36.83 | 0.558 |
| Nonlinear confounding + piecewise benefit/harm | R | 0.05310 | -381.42 ± 35.52 | 0.543 |
| Nonlinear confounding + piecewise benefit/harm | DR | 0.05366 | -352.78 ± 36.05 | 0.516 |

### Interpretation

- On the poor-overlap/sparse-benefit validation mechanism, S-Learner has the
  lowest mean PEHE and a positive mean policy value; its 95% Monte Carlo
  interval is above zero in this conditional pilot. The other four learners'
  policy intervals include zero.
- This does not establish S-Learner as the preferred model: it is one validation
  mechanism, one fixed covariate sample, one fixed DGP parameterization, and
  the learners have not been tuned.
- On the nonlinear piecewise benefit/harm mechanism, every learner has negative
  mean policy value, so no-action (zero) is better. The selected harmful-action
  fraction ranges from about 52% to 77%. Effect-ranking correlations are also
  negative for all five learners in this scenario.
- This is a meaningful failure signal under mechanism shift, not a production
  model comparison. The Phase 3 real-customer targeting verdict remains NO-GO.

### Precision implications

With 24 seed combinations, the 95% t-interval half-width is 42.23% of the
replicate sample SD. The planning calculation estimates 64 replicates for a
25%-of-SD half-width, 99 for 20%, and 387 for 10%. These are generic t-interval
precision ratios, not outcome-specific acceptance criteria. The pilot SDs
remain uncertain at this sample size.

The run varies parent data seeds and learner model seeds only. DGP parameters
are fixed, and assignment/outcome streams are internally separate child
streams rather than independently crossed top-level seed axes. Before any
confirmatory protocol, add a defensible parameter distribution, independent
assignment/outcome seed axes, and a precision plan justified for the primary
decision metrics. Do not use the locked-test partition yet.

CI for the code and integration tests also passed:
[run 49042968107](https://github.com/MMIR-DS/ecomopti/actions/runs/49042968107);
179 tests passed on Python 3.9 and Python 3.11, with 82.35% coverage.

## Interpretation and exclusions

- This pilot estimates conditional Monte Carlo variability over simulator and
  learner seeds on fixed covariate rows.
- Its intervals are not customer-population confidence intervals and do not
  establish external generalization.
- It does not vary DGP parameters or estimate sensitivity to parameter
  uncertainty.
- It does not independently cross assignment and outcome seed axes.
- It does not tune or select learners.
- It does not generate or inspect locked-test scenarios.
- It does not calibrate prediction uncertainty or justify an LCB/abstention
  policy.
- Synthetic policy values do not establish real retention-campaign impact,
  profitability, or production readiness.

The current real-customer targeting verdict remains NO-GO.
