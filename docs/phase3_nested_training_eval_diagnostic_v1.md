# Phase 3 nested training/evaluation diagnostic v1

## Purpose

Separate evaluation-draw variability from training-stage variability while
preserving the fixed Phase 1 evaluation cohort. This is a development-only
diagnostic; it is not a Gate 2 acceptance run and does not select or validate
an inference method.

## Inputs

- Phase 1 covariates: \`data/splits/train.csv\`, regenerated with
  \`python -m ecomopti.phase1.pipeline\`.
- Frozen exploratory learner manifest:
  \`configs/phase3_tuning_selected_v1.json\`.
- Covariate split: the existing 35% evaluation split with seed
  \`20261215\`, matching the current pilot contract.

## Nested design

For each of the six registered development mechanisms:

- 20 independent training-data draws, using training replicate identifiers
  550–569.
- For each training draw, fit the simulator calibration, training factual
  dataset, five meta-learners, policy nuisance models, policy predictions, and
  policy weights once.
- Hold those fitted objects and the evaluation covariates fixed.
- Generate 200 fresh evaluation treatment/outcome draws on the same evaluation
  customer rows.
- Total: 4,000 evaluation draws per mechanism and 24,000 overall.

The nested evaluation seed uses a five-coordinate SeedSequence namespace
(root, mechanism, training replicate, evaluation draw, stream) and combines two
32-bit SeedSequence words into a 64-bit integer. The complete 24,000-seed grid is
checked for uniqueness and against the legacy training/calibration/nuisance/
learner seed namespace. The training replicate IDs are a subset of the
pre-registered v2 selection partition 550–1849. No acceptance indices 1850–3149
are generated or inspected.

## Estimands and diagnostics

For each training draw and policy, the target is that fitted policy's finite
Phase 1 evaluation-cohort value. The oracle value is computed only after the
estimated score, lower bounds, and selected policy have been determined.

The diagnostic records:

- Policy estimate, historical full-score Student-t/Bonferroni SE, lower bound,
  and training-draw-specific oracle value.
- Per-policy marginal and five-policy joint lower-bound coverage.
- Exact-null false-action frequency and selected-policy frequencies.
- Conditional evaluation SD versus mean reported full-score SE.
- Standardized-error mean, SD, 95th and 99th percentiles.
- A descriptive mean-squared-error decomposition that closes exactly over
  the observed nested grid:
  - mean within-training evaluation-error variance;
  - raw between-training variance of estimated conditional bias;
  - squared overall mean bias.
- A separate method-of-moments correction to the between-training component:
  subtract the average within-training evaluation variance divided by 200 from
  the unbiased sample variance of the 20 estimated conditional biases. This
  correction is not truncated at zero; a negative result indicates inadequate
  resolution at the current design. The 20 training draws remain exploratory,
  not a precise final variance estimate.

The decomposition is performed on estimation errors relative to each training
draw's own oracle policy value. Raw estimates are not pooled as if all training
draws shared one policy or one target.

## Interpretation limits

- The full-score SE is retained as a historical comparator only; it is not
  declared valid for the fixed-cohort target.
- This diagnostic does not compare or select model-based conditional variance,
  residual influence-function variance, bootstrap, or any other candidate.
- It does not refit training models within evaluation draws.
- It is conditional on the fixed Phase 1 covariate population and does not
  support transport to new customers.
- No validation or locked-test mechanisms are generated.
- Synthetic results do not establish causal validity for real customers,
  customer targeting, campaign economics, or production use.

## Execution

The workflow is manual:

1. After the implementation branch is reviewed and merged into the repository's
   default branch, open **Actions**.
2. Select **Phase 3 — nested training/evaluation diagnostic v1**.
3. Choose **Run workflow** and select the implementation branch/ref.
4. Download the artifact
   \`phase3-nested-training-eval-diagnostic-v1\`.

GitHub only exposes manually dispatched workflows once their workflow file is
present on the default branch. The workflow is intentionally not configured to
run automatically on push or pull request.
