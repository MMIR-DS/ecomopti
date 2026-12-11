> **SUPERSEDED HISTORICAL EVIDENCE — NOT A CLEAN HOLDOUT.** This report is retained for provenance only. Its pilot evaluations used the Phase 1 test split, which has since been identified as repeatedly evaluated across exploratory iterations. Treat all reported values as historical descriptive diagnostics, not confirmatory test metrics or a basis for model selection. See [the canonical pilot report](phase3_pilot_report.md) and [test-split provenance](phase3_evidence_provenance.md).

# Phase 3 exploratory pilot — results and interpretation

**Run date:** 2026-12-11  
**Status:** Exploratory pilot only; not confirmatory and not decision-grade.  
**Scientific decision:** Phase 3 remains **NO-GO** for decision-grade treatment targeting.

## Provenance

- Repository: `MMIR-DS/ecomopti`
- Pilot workflow run: [48734336682](https://github.com/MMIR-DS/ecomopti/actions/runs/48734336682)
- Exact pilot head: `2eb38f8c7395b94ce9f26cff9f6174dd34bfed2e`
- Pilot workflow merged by PR #26, merge commit: `7f647ff29b9111c320143246491d8a6575ce42c9`
- Actions artifact: `phase3-exploratory-pilot`, artifact ID `16496332411`
- Artifact SHA-256: `b63025957882d6cb4259c724cf2b93d0f54d2dd0fa3954a7eed013dd409f3737`
- Artifact expiry: 2026-12-25 (14-day Actions retention)
- Base DGP: v2.1, seed 20261210
- Source Phase 1 split data hash: `055a03f5286a32ce1d73928b2c3842caaf6a58745ab1d9aaf0f9e942ac25f566`

The artifact contains the base DGP manifest, all 32 scenario replicate datasets and manifests, per-replicate benchmark JSON reports, and the aggregate `suite_summary.json`.

## Pilot design

The pilot ran all eight response scenarios:

1. Exact null
2. Constant benefit
3. Smooth heterogeneous benefit
4. Risk-correlated benefit
5. Risk-orthogonalized effect
6. Sparse benefit
7. Mixed benefit and harm
8. Mechanism shift

Seed axes were kept separate:

| Axis | Values | Role |
|---|---|---|
| Response parameter | 101, 202 | Perturbs the scenario feature-score coefficients |
| Assignment/outcome | 11, 22 | Redraws treatment assignment and observed outcomes |
| Model algorithm | 7 | Fixed learner and risk-model randomness |

This gives 4 replicates per scenario and 32 benchmark runs overall. The model seed was held fixed; algorithm-seed variability was therefore not measured.

Other illustrative settings:
- Effect amplitude: 0.035 absolute churn-probability difference; this is a pilot DGP parameter, not an MDE or acceptance threshold.
- Parameter coefficient means: [0.65, -0.45, 0.25]; standard deviations: [0.06, 0.06, 0.025]. This distribution is exploratory and not approved for confirmatory use.
- Sparse-benefit quantile: 0.70.
- Mechanism shift: 0.50.
- Capacity grid: 5%, 10%, 20%. The 10% slice below is a compact display point, not an approved primary operating point.
- Random-feasible comparator: 50 draws.
- R/DR nuisance cross-fitting: 5 folds.
- All five estimators used the current shared HistGradientBoosting base configuration; no tuning or model selection was performed.

The risk-only comparator was a separately fitted HistGradientBoostingClassifier trained on historical Phase 1 churn label `E` from the training split only. It did not use simulator `true_p0`.

## Test results at the illustrative 10% capacity slice

Values below are means across four assignment/parameter replicates, conditional on the fixed Phase 1 rows. CATE RMSE/PEHE is measured against the known test-set effect `E[Y(1)-Y(0)|X]`. Policy value is synthetic incremental net value per eligible customer. Harmful fraction is the fraction of selected customers with a truly harmful treatment effect.

| Scenario | Learner | CATE RMSE / PEHE | CATE policy value / eligible | Harmful fraction selected |
|---|---:|---:|---:|---:|
| Exact null | S | 0.0074 | 0.0000 | 0.0000 |
| Exact null | T | 0.0739 | -0.4967 | 0.0000 |
| Exact null | X | 0.0496 | -0.4967 | 0.0000 |
| Exact null | R | 0.0690 | -0.4967 | 0.0000 |
| Exact null | DR | 0.0727 | -0.4967 | 0.0000 |
| Constant benefit | S | 0.0252 | 0.0540 | 0.0000 |
| Constant benefit | T | 0.0674 | 0.0621 | 0.0000 |
| Constant benefit | X | 0.0454 | 0.0667 | 0.0000 |
| Constant benefit | R | 0.0641 | 0.0630 | 0.0000 |
| Constant benefit | DR | 0.0642 | 0.0515 | 0.0000 |
| Smooth heterogeneous | S | 0.0180 | -0.0641 | 0.0000 |
| Smooth heterogeneous | T | 0.0710 | -0.2651 | 0.0000 |
| Smooth heterogeneous | X | 0.0469 | -0.2654 | 0.0000 |
| Smooth heterogeneous | R | 0.0692 | -0.2855 | 0.0000 |
| Smooth heterogeneous | DR | 0.0692 | -0.2797 | 0.0000 |
| Risk-correlated | S | 0.0175 | 0.0012 | 0.0000 |
| Risk-correlated | T | 0.0692 | -0.0728 | 0.0000 |
| Risk-correlated | X | 0.0477 | -0.0484 | 0.0000 |
| Risk-correlated | R | 0.0670 | -0.0584 | 0.0000 |
| Risk-correlated | DR | 0.0699 | -0.0674 | 0.0000 |
| Risk-orthogonalized | S | 0.0221 | -0.0042 | 0.0625 |
| Risk-orthogonalized | T | 0.0724 | -0.3977 | 0.4000 |
| Risk-orthogonalized | X | 0.0510 | -0.4017 | 0.4095 |
| Risk-orthogonalized | R | 0.0691 | -0.4656 | 0.4905 |
| Risk-orthogonalized | DR | 0.0692 | -0.4636 | 0.4810 |
| Sparse benefit | S | 0.0195 | -0.0229 | 0.0000 |
| Sparse benefit | T | 0.0737 | -0.4339 | 0.0000 |
| Sparse benefit | X | 0.0504 | -0.4244 | 0.0000 |
| Sparse benefit | R | 0.0720 | -0.4631 | 0.0000 |
| Sparse benefit | DR | 0.0717 | -0.4531 | 0.0000 |
| Mixed benefit/harm | S | 0.0182 | 0.0000 | 0.0000 |
| Mixed benefit/harm | T | 0.0728 | -0.5343 | 0.5524 |
| Mixed benefit/harm | X | 0.0505 | -0.5131 | 0.5238 |
| Mixed benefit/harm | R | 0.0707 | -0.5811 | 0.6571 |
| Mixed benefit/harm | DR | 0.0704 | -0.5826 | 0.6619 |
| Mechanism shift | S | 0.0205 | -0.0314 | 0.0000 |
| Mechanism shift | T | 0.0707 | -0.1518 | 0.0000 |
| Mechanism shift | X | 0.0464 | -0.1481 | 0.0000 |
| Mechanism shift | R | 0.0687 | -0.1696 | 0.0000 |
| Mechanism shift | DR | 0.0686 | -0.1652 | 0.0000 |

The no-action policy has value 0 by definition. At this capacity slice, the oracle upper-bound values per eligible customer were:
- Exact null: 0.0000
- Constant benefit: 0.1738
- Smooth heterogeneous: 0.0002
- Risk-correlated: 0.0643
- Risk-orthogonalized: 0.0093
- Sparse benefit: 0.0385
- Mixed benefit/harm: 0.0000
- Mechanism shift: 0.0341

The risk-only policy was negative in every scenario at this capacity slice. Its values were -0.4967 (exact null), -0.0079 (constant benefit), -0.4079 (smooth heterogeneous), -0.0336 (risk-correlated), -0.6207 (risk-orthogonalized), -0.4967 (sparse), -0.8078 (mixed), and -0.3187 (mechanism shift).

## Main observations

### 1. Exact-null false actions

At 10% capacity, T/X/R/DR each selected approximately 9.93% of customers despite the true treatment effect being exactly zero. Their policy value was -0.4967 per eligible customer. S-Learner selected nobody and matched the no-action value of zero.

This is a clear negative-control warning for the current T/X/R/DR implementations and base configuration. It does not establish that these learner families are universally unsuitable.

### 2. PEHE and ranking do not tell the same story

S-Learner had the lowest PEHE in all eight pilot scenarios. However, its Spearman ranking performance was weak in several heterogeneous scenarios (for example, approximately 0.124 in smooth heterogeneity and 0.063 in the risk-orthogonalized scenario). X-Learner had stronger ranking in some cases, including the risk-orthogonalized and mixed-effect scenarios, but its policy outcomes were still poor.

A low PEHE alone is therefore insufficient to select a learner or justify treatment targeting. Shrinkage/low variance may partly explain S-Learner's lower RMSE; further calibration and ranking analysis is required.

### 3. Harmful treatment selection

In the mixed-benefit/harm scenario, T/X/R/DR selected groups with harmful-treatment fractions between roughly 52% and 66%. In the risk-orthogonalized scenario, the corresponding fractions were roughly 40% to 49%. S-Learner was much more conservative and selected no one in the mixed scenario, but it also selected very few customers in several heterogeneous scenarios.

### 4. Economic policy value was weak outside constant benefit

At 10% capacity, all five CATE policies had positive synthetic value in the constant-benefit scenario. S-Learner had a small positive value in the risk-correlated scenario. Most other CATE policy values were negative, and no-action was at least as good as all CATE policies in six of the eight scenarios.

This is partly a consequence of the declared synthetic economics: treatment cost 5.0, six-month horizon, 30% contribution margin, and value-at-risk formula `MonthlyCharges * 6 * 0.30`. The pilot must not change these assumptions after seeing results merely to produce a favorable GO.

### 5. Nuisance diagnostics

In the inspected exact-null replicate, R/DR estimated propensity ranges were approximately 0.18–0.55, with zero clipping; the R residual-weight effective sample size was about 3,569 and the DR pseudo-outcome standard deviation about 0.79. The DGP's true propensity bounds were approximately 0.237–0.445. These diagnostics do not explain away the null false-action behavior.

## Limitations

- All runs condition on the same fixed Phase 1 customer rows. The four replicates per scenario are Monte Carlo variations, not new-population samples or population confidence intervals.
- The model algorithm seed was fixed at 7; algorithm-seed variability was not measured.
- The parameter coefficient perturbation distribution is exploratory and not approved as a confirmatory DGP distribution.
- Only one shared HistGradientBoosting base configuration was compared. The results are not a fair test of each learner family at its individually tuned best.
- The 10% capacity slice is illustrative; the artifact also contains 5% and 20% capacity results.
- All outcomes, treatment effects, and economics are semi-synthetic. No real campaign causal effect, realized margin, CLV, ROI, or production readiness is established.
- No acceptance thresholds, MDE, seed counts, primary operating point, or confirmatory pass/fail rules were frozen.

## Decision and next work

**No learner is selected as the winner. Phase 3 remains NO-GO for decision-grade targeting.**

Next research tasks:
1. Inspect effect-prediction distributions and calibration by learner, especially the T/R/DR null false-action behavior.
2. Diagnose regularization and nuisance-model variance for T/X/R/DR; tune only on validation data under a predeclared search space.
3. Add explicit rank and policy-value curves across the full capacity grid and report harmful-selection and null false-action uncertainty.
4. Include multiple model seeds in the next exploratory suite to measure algorithm variability separately from assignment and response-parameter variability.
5. Before any confirmatory test, approve and freeze the scenario parameter distribution, seed plan, MDE, metrics, thresholds, capacity grid, and acceptance table. Keep the locked test split untouched until that protocol is frozen.

The current pilot is a diagnostic milestone, not a change to the Phase 3 scientific verdict.
