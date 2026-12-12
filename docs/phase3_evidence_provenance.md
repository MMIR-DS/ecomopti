# Phase 3 evidence and CI provenance

Canonical interpretation: [Phase 3 exploratory pilot report](phase3_pilot_report.md).

**Record date:** 12 December 2026 (includes historical 11 December provenance)  
**Provenance reconciliation:** [PR #30](https://github.com/MMIR-DS/ecomopti/pull/30)  
**Repository:** MMIR-DS/ecomopti  
**Audited main commit:** 43ec3f1a342ae9052725ceb1a63fbaca9890dbf0

## Latest exploratory Phase 3 pilot — validation-only remediation rerun

- Workflow run: [#48956500128](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128)
- Event/branch: push on remediation/stage-0-version-a-contract
- Exact source commit: 9df13190599f0ea0eb258d89d37229bc3c8bb75e
- Experiment: 32 benchmark replicates, eight scenarios, five meta-learners; four parameter/assignment-outcome seed combinations per scenario/learner.
- Seed design: parameter seeds 101/202; assignment/outcome seeds 11/22; model seed 7.
- Evaluation split: validation only; the historical test split was not evaluated by this rerun.
- Suite status: exploratory_only_not_preregistered; confirmatory=false; decision_grade=false; model_selection_performed=false.
- Artifact: [phase3-exploratory-pilot, ID 16608309766](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128/artifacts/16608309766); 166 files, 17,295,917 bytes.
- Artifact SHA-256: c2b8c70129dbed0eb821902793e5e909e5094cc82c1d065587dca36975da0088
- Interpretation: exploratory conditional Monte Carlo on the fixed Phase 1 customer rows. These are not population confidence intervals or independent-population validation.
- Decision: NO-GO for decision-grade customer targeting. No learner was selected for deployment.

The prior 11 December run #48735823240 remains in the historical record below; this 12 December run is the current validation-only pilot evidence.

## Latest fully green PR #29 CI evidence

- Workflow run: [#48750451569](https://github.com/MMIR-DS/ecomopti/actions/runs/48750451569)
- PR head: cb1a8540abbcebadcd57422180e5fa17921d6d72
- Result: all five jobs passed on that PR head.
- PR: [#29](https://github.com/MMIR-DS/ecomopti/pull/29)
- Merge commit: 43ec3f1a342ae9052725ceb1a63fbaca9890dbf0

CI verifies the declared software contracts and synthetic fixtures. It does not validate the causal estimand, survival cohort assumptions, real-campaign effects, production deployment, or external security.

## Superseded provenance references

An earlier detailed report referenced workflow run 48734336682, head 2eb38f8…, and artifact digest b630259…. Those identifiers do not match the latest pilot evidence and must not be cited as the current pilot. The canonical current references are the run, digest, PR head, and merge commit recorded above.

This file is the durable provenance index. If a retained workflow artifact or exported report is regenerated, record its exact workflow run, source commit, artifact digest, and generation date here before treating it as current evidence.


## Test-split contamination record — reconstructed workflow history

The independent audit correctly identified repeated evaluation, but the GitHub Actions history lets us distinguish nine workflow records from four actual pilot executions. The exact run IDs, branches, and commit SHAs were recovered from the Actions API. For each of the four runs that executed the pilot job, the benchmark source at that exact commit was inspected and contained the validation-plus-test evaluation loop.

| Workflow run | Event | Branch | Head commit | Pilot job outcome | Test split evaluated? |
|---:|---|---|---|---|---|
| [#1](https://github.com/MMIR-DS/ecomopti/actions/runs/48734078007) | push | `research/phase3-pilot-run-20261211` | `306041a2852567d15e0e1ad5611bd83731e6e0a1` | executed, success | yes |
| [#2](https://github.com/MMIR-DS/ecomopti/actions/runs/48734115032) | push | `research/phase3-pilot-run-20261211` | `f983842445c26e1e02d1d3be1dc896eccf45e07a` | cancelled before a pilot job was created | no |
| [#3](https://github.com/MMIR-DS/ecomopti/actions/runs/48734149781) | push | `research/phase3-pilot-run-20261211` | `f90d3fbabd792ab55925ead3f46ca95526a728aa` | cancelled before a pilot job was created | no |
| [#4](https://github.com/MMIR-DS/ecomopti/actions/runs/48734169579) | pull_request | `research/phase3-pilot-run-20261211` | `f90d3fbabd792ab55925ead3f46ca95526a728aa` | executed, success | yes |
| [#5](https://github.com/MMIR-DS/ecomopti/actions/runs/48734219509) | push | `research/phase3-pilot-run-20261211` | `e4795d579a211b03614d2f5857199145f939c742` | cancelled before a pilot job was created | no |
| [#6](https://github.com/MMIR-DS/ecomopti/actions/runs/48734225728) | pull_request | `research/phase3-pilot-run-20261211` | `e4795d579a211b03614d2f5857199145f939c742` | cancelled before a pilot job was created | no |
| [#7](https://github.com/MMIR-DS/ecomopti/actions/runs/48734336682) | push | `research/phase3-pilot-run-20261211` | `2eb38f8c7395b94ce9f26cff9f6174dd34bfed2e` | executed, success | yes |
| [#8](https://github.com/MMIR-DS/ecomopti/actions/runs/48734342909) | pull_request | `research/phase3-pilot-run-20261211` | `2eb38f8c7395b94ce9f26cff9f6174dd34bfed2e` | pilot job skipped | no |
| [#9](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240) | push | `research/phase3-pilot-run-20261211` | `623654bf5e36cd0fc988333baff634d468f30ac6` | executed, success | yes |

**Finding:** four actual pilot executions (#1, #4, #7, #9) evaluated the same Phase 1 test split. The other five workflow records did not execute the pilot job. Therefore the original test split is contaminated by four exploratory evaluations, not nine. This is still sufficient to disqualify it as an untouched holdout.

- The exact source code at each executed run's head SHA was checked; each contained `for split_name, frame in (("validation", val), ("test", test))`.
- The Phase 1 split source was unchanged across these runs; the test split was not an independent fresh holdout for each run.
- **Decision:** the original Phase 1 test split is contaminated for Phase 3 research. It must not be used for tuning, model selection, confirmatory inference, or a GO decision.
- New benchmark code evaluates validation only and emits `evaluation_split=validation` and `test_split_evaluated=false`. This prevents further test reuse but does not restore the historical holdout.
- Any future confirmatory study requires a newly designed evaluation protocol and independent population or genuinely new treatment/outcome data. Repartitioning the same snapshot alone does not establish external-population validity.


## 12 December 2026 remediation artifact

The validation-only pilot rerun completed successfully on exact commit `9df13190599f0ea0eb258d89d37229bc3c8bb75e` in [workflow run #48956500128](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128). The uploaded artifact is ID `16608309766`, with SHA-256 `c2b8c70129dbed0eb821902793e5e909e5094cc82c1d065587dca36975da0088` (166 files; 17,295,917 bytes). The run completed 32 replicates over eight scenarios and five learners. It used the validation split only; the historical test split remains contaminated by the four earlier exploratory executions recorded above. The suite remains exploratory, non-preregistered, and not decision-grade.


## 12 December 2026 model-seed robustness extension

The latest 96-replicate validation-only extension completed successfully in [workflow run #48981409076](https://github.com/MMIR-DS/ecomopti/actions/runs/48981409076), on draft [PR #50](https://github.com/MMIR-DS/ecomopti/pull/50), exact source commit `28d48048e7171f81976d945ee5e1a44896759004` on branch `research/phase3-model-seed-robustness`.

- Design: 8 scenarios × 2 parameter seeds × 2 assignment/outcome seeds × 3 model seeds = 96 replicates; 12 per scenario; five learners.
- Seeds: parameter 101/202; assignment/outcome 11/22; model 7/17/27.
- Evaluation split: validation only; `test_split_evaluated=false`; historical test split remains contaminated.
- Artifact: `phase3-exploratory-pilot`, ID `16619662686`, 230 files, 17,770,908 bytes; expires 26 December 2026.
- Artifact SHA-256: `e4d6a8731b02f8af05cf71cdc0d0ab6a4ff9d0ed69b9f61d482f2fdca292af7e`, verified against downloaded bytes.
- Suite: `exploratory_only_not_preregistered`; `confirmatory=false`; `decision_grade=false`; `model_selection_performed=false`.
- Standard PR CI: [run #48981409059](https://github.com/MMIR-DS/ecomopti/actions/runs/48981409059), all seven jobs passed.
- Interpretation: expanded conditional Monte Carlo diagnostics on fixed Phase 1 rows. No-action matched or exceeded all learned policies in six of eight scenarios at the illustrative 10% capacity point. Exact-null and mixed benefit/harm diagnostics remain safety warnings.
- Decision: NO-GO for real-customer targeting and production learner selection. No population-level or confirmatory inference is supported.

The full scenario-level interpretation and numeric summary are appended to [phase3_pilot_report.md](phase3_pilot_report.md). This 96-replicate run supersedes the 32-replicate run #48956500128 as the latest exploratory pilot evidence; earlier provenance is retained for audit history.
