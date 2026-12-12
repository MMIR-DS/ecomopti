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
