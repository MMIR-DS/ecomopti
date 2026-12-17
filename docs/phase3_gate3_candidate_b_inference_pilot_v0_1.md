# Gate 3 Candidate B inference-performance pilot v0.1

**Status:** Exploratory pilot protocol. No Gate 3 acceptance thresholds are frozen by this document.

## Purpose

The DGP characterization pilot established that the registered scenario generators and oracle/factual separation work. This second pilot evaluates the already-frozen Gate 2 Candidate B inference procedure under those mechanisms. It does not tune Candidate B, select among inference methods, or authorize targeting.

## Frozen method and data contract

- Candidate: \`candidate_b_conditional_moments\`, unchanged from Gate 2 v2.
- Candidate B variance module, policy module, nested diagnostic module, simulator, scenario registry, selected learner configuration, covariate frame, and 65/35 train/evaluation split are checked against the Gate 2 freeze manifest hashes before execution.
- Covariates: exact Phase 1 Gate 2 frame produced by \`python -m ecomopti.phase1.pipeline\`, consumed from \`data/splits/train.csv\`.
- Split: the Gate 2 deterministic split seed and exact row partition.
- Outcome: six-month binary churn; generic synthetic baseline-risk design.
- Economics: synthetic treatment value 100 and treatment cost 2 remain separate.
- Policy family: S/T/X/R/DR, 10% capacity, exact-zero no-action policy.
- Candidate B: five-fold training-only OOF AIPW residual mean/second-moment models; Student-t/Bonferroni one-sided 95% bounds across five policies; abstain unless the maximum lower bound is strictly positive.
- Wild bootstrap: zero draws.
- Candidate and learner configurations are frozen; no tuning or candidate selection.

## Scenario scope

The pilot uses all 16 Gate 3 protocol scenarios, 100 replicates each:

- Six registered development scenarios.
- Two exposed validation scenarios.
- Four formerly locked scenarios, which were previously inspected by simulator contract tests and are stress-only, not blind.
- Four derived exact-null stress controls for nonlinear observed confounding, poor overlap, latent confounding, and structural non-overlap.

The formerly locked scenarios are not Gate 4 holdout data. Gate 4 still requires a genuinely fresh, independently specified mechanism family and separate seed namespace.

## Seed design

- Root seed: \`20261217\`, separate from Gate 2 root \`20261215\`.
- DGP characterization already used streams 11 (calibration) and 17 (generation).
- This inference pilot uses streams 101–104 for training, calibration, nuisance, and moment models; stream 110 for evaluation; streams 120–124 for learner random states.
- Replicate indices: 0–99 for each scenario.
- Each stream is checked for collisions. Gate 2 acceptance indices 1850–3149 are not reused.

## Primary diagnostics

For every scenario, report:

1. Candidate B joint coverage across the five policy-value lower bounds, with a descriptive one-sided 95% Clopper–Pearson lower limit.
2. Exact-null false-action count/rate and descriptive one-sided 95% Clopper–Pearson upper limit.
3. Per-policy coverage and mean estimated standard error.
4. Candidate-selected policy, oracle value, selected value, regret versus the oracle policy, selected fraction, and harmful-treatment fraction.
5. Seed, source, configuration, covariate-frame, train/evaluation split, runtime, and factual/oracle separation integrity.

Coverage is only eligible for an identification-valid assessment in randomized, correctly measured observed-confounding, nonlinear observed-confounding, and weak-support/poor-overlap regimes. The poor-overlap case remains a weak-support sensitivity analysis; low ESS is not automatically non-identification.

For latent confounding and structural non-overlap, the full target-population effect is not identified from observed covariates. Their coverage numbers are descriptive diagnostics only and must not be used as statistical acceptance gates. Exact-null false-action behavior in those regimes is also a stress diagnostic, not an identification claim.

## Interpretation boundary

- This pilot is exploratory and non-confirmatory.
- No acceptance threshold, multiplicity rule, precision-based final replicate count, or advance/no-advance criterion is specified here.
- The pilot is conditional on the fixed Phase 1 covariate population and split; it does not establish population generalization.
- It does not establish real-customer causal identification, treatment effectiveness, ROI, or production readiness.
- Final Gate 3 protocol must be frozen before any final Gate 3 evaluation. Pilot findings may inform precision planning and failure analysis, but thresholds must not be retrofitted to make results pass.

## Execution

Run one scenario shard:

\`\`\`bash
python scripts/run_phase3_gate3_inference_pilot.py \\
  --covariates-csv data/splits/train.csv \\
  --selected-config configs/phase3_tuning_selected_v1.json \\
  --scenario-id dev_randomized_null \\
  --replicate-start 0 \\
  --replicate-stop 100 \\
  --output reports/phase3/gate3_inference_pilot/dev_randomized_null/report.json
\`\`\`

The GitHub Actions workflow runs all 16 scenario shards and aggregates them. Any Gate 2 frozen input/source hash mismatch fails closed before model fitting.
