# Phase 3 research foundation (isolated)

This module contains research-only semi-synthetic data generators and a
deterministic policy-ranking utility extracted from the historical Phase 3
experiments. It is not imported by phase3.build, Phase 4, the API, or the
dashboard. It does not change the existing Phase 3 NO-GO verdict.

## Extracted components

- research.dgp_v2: train-only historical-risk calibration, Bernoulli
  treatment assignment, known potential-outcome probabilities, explicit
  CATE sign convention, source/split hashes, and synthetic economics.
- research.dgp_v3: separately seeded DGP-parameter variation and
  assignment/outcome randomness, reusing the v2 baseline-risk mechanism.
  The v2 intermediate files and manifest are isolated under _base_dgp_v2/;
  the v3 dataset has one top-level manifest.json with SHA-256 hashes for its
  three split files.
- research.policy.fractional_top_k_weights: deterministic expected
  inclusion weights that share cutoff ties uniformly. This prevents
  row-order-dependent policy values when scores tie.

## Important boundaries

- Historical churn E is used only to fit a train-only baseline-risk model.
  Treatment A, outcome Y, potential outcomes, treatment effects, and
  economics are synthetic.
- true_p0, true_p1, propensity, and true effects are ground truth for
  simulation evaluation only. They must never be passed as model features.
- DGP v2/v3 reuse the fixed Phase 1 customer covariate rows. V3 varies
  response-function parameters but does not establish generalization to a
  new-source population.
- Synthetic value-at-risk, contribution margin, and treatment cost are
  assumptions in synthetic value units, not observed revenue, margin, profit,
  ROI, or customer lifetime value.
- These generators do not establish a GO for any estimator or targeting
  policy. No benchmark model is selected by this module.

## Usage

The DGP v3 generator accepts the train, validation, and test Phase 1 splits
as a dictionary of dataframes, and writes its artifacts to a separate
experiment directory. Use a separate directory for each seed/scenario.
Keep the output manifest and hashes with every experiment. Model selection
and final confirmation must be specified in a separate, pre-registered
protocol.
