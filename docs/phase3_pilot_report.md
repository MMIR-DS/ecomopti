# Phase 3 exploratory pilot report

**Status:** exploratory research only; NO-GO for decision-grade customer targeting  
**Original report date:** 11 December 2026  
**Latest validation-only rerun:** 12 December 2026  
**Repository main commit audited:** 43ec3f1a342ae9052725ceb1a63fbaca9890dbf0

## Evidence identity

- Workflow run: [GitHub Actions run #48735823240](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240)
- Source branch: research/phase3-pilot-run-20261211
- Source commit: 623654bf5e36cd0fc988333baff634d468f30ac6
- Artifact: phase3-exploratory-pilot (artifact ID 16495799434; created 11 December 2026 07:26 UTC; retained until 25 December 2026)
- Artifact SHA-256: d2d1711aabb1e6da9674e098bcef294ff7788ee6a0877967db26aac857384d13
- Design: 32 benchmark replicates across eight scenarios; four replicates per scenario; S-, T-, X-, R-, and DR-Learners.
- The source commit is the exact workflow head recorded in the artifact metadata; it is distinct from the later main merge commit and PR #29 CI head.
- The workflow artifact has limited retention. The run ID and digest above are the evidence identifiers to use when the artifact is available.

## Holdout contamination disclosure

**The Phase 1 test split is not an untouched holdout.** The Actions history has now been reconstructed: nine workflow records existed, but only four pilot jobs actually executed (#1, #4, #7, and #9). The exact benchmark source at each executed commit evaluated both validation and test. Therefore the Phase 1 test split was evaluated four times and is contaminated; this report does not claim a one-time evaluation or a clean test-set estimate. All values below are historical exploratory diagnostics conditional on the fixed Phase 1 rows and must not be used for model selection, confirmatory inference, or a future GO claim.

The benchmark runner has been changed to evaluate validation only. The historical test split is deliberately excluded from subsequent benchmark runs. This does not restore its independence.

## Main observations

1. **Exact null:** the true treatment effect is zero. The S-Learner produced little predicted-effect variation and selected no customers at the 10% capacity setting. T-, X-, R-, and DR-Learners produced apparent effect variation and selected customers despite the null; their simulated policy value was negative.
2. **Across scenarios:** no learner consistently established safe and reliable policy value across heterogeneous, sparse, risk-orthogonalized, mixed benefit/harm, and mechanism-shift settings.
3. **No-action comparator:** no-action was at least as good as most learned policies in six of eight scenarios.
4. **Risk-only comparator:** the pilot's risk-only comparator was trained on historical churn labels from training data. It did not use synthetic oracle baseline risk as a deployable predictor.
5. **Prediction versus decision quality:** lower CATE prediction error alone did not establish useful customer ranking or policy value. No learner winner was selected.

## Design and inferential limits

- All replicates condition on the same fixed Phase 1 Telco customer rows. They are not independent samples from a newly sampled customer population.
- Four replicates per scenario support descriptive Monte Carlo summaries only; they are not population confidence intervals.
- Parameter-seed distributions and economic assumptions are exploratory, not a frozen confirmatory protocol.
- The work does not establish formal confirmatory false-positive rate, power, external-population generalization, real treatment effects, or campaign effectiveness.
- The benchmark uses semi-synthetic treatment assignments, outcomes, effects, and economics. Results are conditional on those declared mechanisms.
- No acceptance thresholds were relaxed to manufacture a GO, and no learner was selected for deployment.

## Decision

**NO-GO for decision-grade customer targeting.** Retain the generators, five meta-learners, diagnostics, benchmark runner, and reproducibility workflows as research infrastructure. Do not use current Phase 3 outputs to select real customers, launch campaigns, or claim incremental business impact.

Any future causal-targeting investigation is a new research phase. It should start with a materially justified question and a frozen/preregistered evaluation protocol. Real randomized or otherwise credible treatment-outcome data would materially strengthen the evidence.

## Provenance correction

An earlier detailed summary referenced run 48734336682, head 2eb38f8…, and digest b630259…. Those values do not identify the latest pilot documented here and are superseded. The canonical references for the 11 December report are run 48735823240 and digest d2d1711aabb1e6da9674e098bcef294ff7788ee6a0877967db26aac857384d13. The subsequent 12 December validation-only rerun is run 48956500128 with artifact digest c2b8c70129dbed0eb821902793e5e909e5094cc82c1d065587dca36975da0088.

The original test split was evaluated in four actual exploratory pilot runs; it is now marked contaminated. The latest fully green PR #29 CI baseline is separate from the pilot: [run #48750451569](https://github.com/MMIR-DS/ecomopti/actions/runs/48750451569), PR head cb1a8540abbcebadcd57422180e5fa17921d6d72, merged as 43ec3f1a342ae9052725ceb1a63fbaca9890dbf0. CI verifies software contracts and synthetic fixtures, not scientific validity.


### Historical random baseline terminology

Older pilot artifacts call the random comparator `random_feasible`. It was feasible only with respect to the top-k capacity limit; it did not enforce a treatment budget. The current benchmark output calls this comparator `random_capacity_limited` to avoid implying Phase 4 budget feasibility.


## Subsequent remediation rerun — 12 December 2026

The pilot workflow was rerun on the Stage 0 remediation branch after correcting the summary field names and making artifact upload unconditional.

- Workflow: [successful run #48956500128](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128)
- Event/branch: push on `remediation/stage-0-version-a-contract`
- Exact source commit: `9df13190599f0ea0eb258d89d37229bc3c8bb75e`
- Result: 32/32 benchmark replicates completed; eight scenarios, five learners, four parameter/assignment-outcome seed combinations per scenario/learner.
- Seed design: parameter seeds 101/202; assignment/outcome seeds 11/22; model seed 7.
- Evaluation split: validation only. The historical test split was not evaluated by this rerun.
- Suite status: `exploratory_only_not_preregistered`; `confirmatory=false`; `decision_grade=false`; `model_selection_performed=false`.
- Artifact: [phase3-exploratory-pilot, ID 16608309766](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128/artifacts/16608309766), 166 files, 17,295,917 bytes.
- Artifact SHA-256: `c2b8c70129dbed0eb821902793e5e909e5094cc82c1d065587dca36975da0088`.

This rerun confirms that the validation-only pilot completes and the corrected workflow summary/artifact upload work. It does **not** restore the historical test split: earlier exploratory runs evaluated that split, and the new run explicitly records it as contaminated. The 32 replicates condition on the same fixed Phase 1 covariates and are not independent-population uncertainty intervals. No model winner or GO decision is selected.
