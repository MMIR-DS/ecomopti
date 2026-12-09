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
