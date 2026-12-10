# Stage C3 — Controlled Ablation Protocol

## Purpose and gate

Stage C3 investigates why the Stage C2 primary all-beneficial DGP did not establish S-Learner policy superiority over risk-only, while the deliberately mixed-response stress DGP did. It is an exploratory synthetic experiment, not a causal validation pass for real customers.

**The Stage C2 primary acceptance rule is unchanged:** the S-Learner's 95% upper confidence bound for the 20% policy-value difference (model minus risk-only) must be below zero on both validation and test. A successful script, a favorable secondary metric, or a favorable alternate DGP does not constitute GO. Phase 4 remains blocked.

## Design

The runner is `python -m ecomopti.phase3.stage_c3_experiments`. It requires the Phase 1 split CSVs and the repository's `data/raw/telco.csv`; the CI workflow creates the splits from a clean checkout.

- **Fixed covariates:** the Phase 1 train/validation/test rows are reused across randomization seeds.
- **Paired randomness:** treatment-assignment and outcome uniforms are generated once per seed and split, then reused across DGP variants. This reduces Monte Carlo noise in between-variant contrasts.
- **Effect heterogeneity:** the primary DGP's relative-effect distribution is centered and scaled by multipliers 0, 0.5, 1.0, and 1.5. The mean effect is preserved before clipping to the declared probability-safe interval.
- **Risk/response association:** response-effect values are rank-reassigned while preserving their empirical marginal distribution. Target rank associations are −0.5, 0, and +0.5; achieved Spearman correlations are measured and saved for each split.
- **Model capacity:** S-Learner leaf-node capacities 7, 15, and 31 are compared on validation at the predeclared 20% budget. The capacity with the lowest mean validation model-minus-risk-only expected churn is selected. Only that selected capacity is evaluated on the locked test split.
- **Targeting budgets:** every DGP/model evaluation reports 5%, 10%, 20%, 30%, 40%, and 50% targeting budgets against risk-only, random, and oracle policies. The 20% gate is retained.
- **DR diagnostics:** five-fold cross-fitting reports raw estimated propensity quantiles, propensity truncation, inverse weights, treated/control residual correction terms, DR pseudo-outcome distribution, fold-level nuisance errors, and nuisance prediction error against known synthetic truth.
- **Population uncertainty:** a 500-replicate customer bootstrap estimates uncertainty in the selected 20% test policy-value difference conditional on the fitted model and fixed DGP.

## Output

CI retains three files under `artifacts/phase3/stage_c3/`:

- `ablation_results.csv` — per-seed, split, experiment, model, and budget rows.
- `summary.json` — experiment summaries, selected capacity, DR diagnostics, bootstrap interval, source-data hash, commit SHA, and environment.
- `environment.txt` — Python/platform and core numerical-library versions.

## Interpretation limits

1. Randomization-seed intervals condition on the fixed Phase 1 covariate sample; they are not independent-population intervals.
2. Customer bootstrap quantifies finite-sample test-customer uncertainty conditional on a fitted model; it does not cover new-source-population or DGP uncertainty.
3. Rank reassignment preserves the marginal relative-effect distribution but changes its feature assignment. It is a controlled stress ablation, not a claim about a natural causal mechanism.
4. DR nuisance diagnostics are descriptive. They do not prove the conditions for double robustness or identify one unique source of DR error.
5. Outcomes and policy values are synthetic expected churn probabilities. They are not observed campaign outcomes, revenue, CLV, contribution margin, or ROI.
6. No ablation changes the Stage C2 verdict or permits Phase 4 decision use.

## Reproduction

From the repository root, after installing project requirements:

```bash
python -m ecomopti.phase1.pipeline
PYTHONPATH=src python -m ecomopti.phase3.stage_c3_experiments
PYTHONPATH=src python -m pytest -q tests/test_stage_c3.py
```

## Stage C3 — independent capacity confirmation

The initial 10-seed capacity result was exploratory. The confirmatory workflow separates capacity selection from its inferential evaluation to avoid reusing validation outcomes after choosing the winning capacity.

### Design

- **Capacity-selection seeds:** 30 randomization seeds, 4000–4029. Compare the predeclared 7-, 15-, and 31-leaf S-Learners at the 20% targeting budget on validation only. Use the lowest mean validation model-minus-risk-only expected churn; ties select the smaller capacity.
- **Confirmation seeds:** a disjoint 30-seed set, 5000–5029. Freeze the selected capacity before generating/evaluating confirmation results. Refit using each confirmation seed's training sample and evaluate both validation and locked test at 20%.
- **Uncertainty:** paired model-minus-risk-only differences are summarized across 30 independent randomization seeds with two-sided 95% Student-t intervals.
- **Primary gate:** the upper 95% confidence bound must be below zero on both confirmation validation and confirmation test. The threshold and sign convention are unchanged.
- **Secondary checks:** CATE rank-correlation lower confidence bounds must be positive and PEHE finite on both splits. These do not replace the primary policy-value gate.
- **No automatic promotion:** even if the numerical rule passes, the result is synthetic and requires separate scientific review; Phase 4 remains blocked.

### Why two seed sets?

If capacity is selected and its validation result is evaluated on the same randomization seeds, the validation interval is optimistic because the selected model is the winner among several candidates. The independent confirmation seeds prevent that direct reuse. Test outcomes are not accessed during capacity selection.

### Reproduction

```bash
PYTHONPATH=src python -m ecomopti.phase3.stage_c3_confirmation
PYTHONPATH=src python -m pytest -q tests/test_stage_c3_confirmation.py
```

### Evidence

CI stores capacity_selection.csv, confirmation_results.csv, summary.json, and environment.txt under artifacts/phase3/stage_c3_confirmation/. The summary records both seed sets, the selected capacity, 30-seed validation/test intervals, source-data hash, commit SHA, and explicit gate status.

### Interpretation boundary

The seed intervals quantify treatment/outcome randomization variability conditional on the same fixed Phase 1 covariate rows. They do not quantify uncertainty over independently sampled customer populations or alternative DGPs. All outcomes remain synthetic expected churn probabilities, not real campaign outcomes or economic value.


## Stage C3 — split-stratified customer bootstrap with model refitting

The earlier 500-replicate bootstrap in the ablation runner holds the fitted model fixed and resamples only test customers. It estimates test-customer composition uncertainty conditional on that fitted model; it does not capture training-sample variation. The separate runner `python -m ecomopti.phase3.stage_c3_customer_bootstrap` addresses that distinct question.

### Design

- Generate one fixed semi-synthetic realization for train, validation, and test using the documented DGP seeds.
- In each of 500 replicates, independently resample customers with replacement within each original partition, preserving each partition's sample size.
- Refit the S-Learner on the bootstrap training sample in every replicate.
- Keep capacity fixed at 7 leaves; do not retune or reselect it.
- Evaluate model-minus-risk-only expected churn at the existing 20% budget on independently resampled validation and test customers.
- Report two-sided 95% percentile intervals, mean/median, standard deviation, and the fraction of replicates favoring the model for each split.

### Interpretation and gate

This estimates sensitivity to finite customer-sample composition and training-sample variation, conditional on one fixed synthetic treatment-assignment/outcome realization. It does not include fresh assignment/outcome randomization uncertainty, alternative DGP uncertainty, or a genuinely new-source customer population.

The bootstrap robustness diagnostic passes only if the upper percentile interval is below zero on both validation and test. It does not replace the independent 30-seed Student-t gate, does not change the Stage C2 NO-GO verdict, and cannot authorize Phase 4.

CI retains `bootstrap_results.csv`, `summary.json`, and `environment.txt` under `artifacts/phase3/stage_c3_customer_bootstrap/`.
