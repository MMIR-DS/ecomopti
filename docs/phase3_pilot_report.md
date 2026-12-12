

## Model-seed robustness extension — 12 December 2026

This is the latest 96-replicate validation-only pilot and supersedes the 32-replicate rerun above as the current exploratory pilot evidence.

### Evidence identity

- Workflow: [successful Phase 3 pilot run #48981409076](https://github.com/MMIR-DS/ecomopti/actions/runs/48981409076)
- Pull request: [draft PR #50](https://github.com/MMIR-DS/ecomopti/pull/50)
- Exact source/head commit: `28d48048e7171f81976d945ee5e1a44896759004`
- Branch: `research/phase3-model-seed-robustness`
- Artifact: `phase3-exploratory-pilot`, ID `16619662686`, 230 files, 17,770,908 bytes; retained until 26 December 2026.
- Artifact SHA-256: `e4d6a8731b02f8af05cf71cdc0d0ab6a4ff9d0ed69b9f61d482f2fdca292af7e` (verified against the downloaded ZIP).
- Design: 8 scenarios × 2 parameter seeds × 2 assignment/outcome seeds × 3 model seeds = 96 benchmark replicates; 12 replicates per scenario and 480 learner-level benchmark records across S/T/X/R/DR.
- Seeds: parameter 101/202; assignment/outcome 11/22; model 7/17/27.
- Evaluation: validation only; `evaluation_split=validation`; `test_split_evaluated=false`; historical Phase 1 test split remains contaminated.
- Suite status: `exploratory_only_not_preregistered`; `confirmatory=false`; `decision_grade=false`; `model_selection_performed=false`.

### Results at the illustrative 10% capacity point

The following are means across the 12 seed combinations per scenario. Policy value is synthetic incremental net value per eligible validation customer; no-action is exactly zero by construction.

| Scenario | Best observed learner | Best learned policy value / eligible | No-action at zero better? |
|---|---:|---:|---|
| Exact null | S | -0.0095 | Yes |
| Constant benefit | T | +0.0632 | No |
| Smooth heterogeneous | S | -0.1084 | Yes |
| Risk-correlated | S | +0.0026 | No |
| Risk-orthogonal | S | -0.0003 | Yes |
| Sparse benefit | S | -0.0682 | Yes |
| Mixed benefit/harm | S | -0.0579 | Yes |
| Mechanism shift | S | -0.0454 | Yes |

No-action matched or exceeded every learned policy in six of eight scenarios. Positive learned policy value occurred only in the constant-benefit and risk-correlated scenarios; the latter's mean advantage was small. These are synthetic, scenario-conditional results, not business ROI.

**Exact-null diagnostic:** S-Learner's mean false-action fraction was 0.0019 (about 0.19% of eligible rows), while T/X/R/DR each averaged 0.0994 (about 9.94%). The corresponding mean learned policy value was -0.0095 for S versus -0.4972 for each of T/X/R/DR. This is a material false-action warning under the declared null DGP.

**Mixed benefit/harm diagnostic:** at 10% capacity, the S-Learner selected set had a mean harmful-treatment fraction of 0.2629. T/X/R/DR ranged from 0.5500 to 0.7103. Even the lowest observed value is not evidence of acceptable real-world safety; it is a warning that a capacity-constrained ranker can include harmful actions.

**Model-seed sensitivity:** holding the four parameter/assignment-outcome seed combinations as the other axes, the mean policy-value range across the three model seeds was zero for S/T/X and at most 0.0282 per eligible customer for R (DR maximum range 0.0154). This indicates limited model-seed sensitivity for several estimators in this specific implementation, but it does not address DGP uncertainty, population uncertainty, confounding, or transportability. It does not change the cross-scenario decision.

### Interpretation and decision

The extension increases descriptive Monte Carlo coverage and isolates model-seed variability. It does not create independent customer samples: every replicate remains conditional on the same fixed Phase 1 covariate rows and semi-synthetic DGP. Standard deviations across this seed grid are not population confidence intervals.

**Decision remains NO-GO for real-customer targeting and production model selection.** The benchmark still does not establish a learner that consistently beats no-action, avoids harmful selections, and generalizes beyond the fixed snapshot. The historical test split remains contaminated and was not evaluated by this run. A future real-world causal study still requires approved treatment/outcome data, a prospective cohort, measured economics, and a newly frozen independent evaluation protocol.
