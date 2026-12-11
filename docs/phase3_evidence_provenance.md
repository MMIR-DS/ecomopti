# Phase 3 evidence and CI provenance

Canonical interpretation: [Phase 3 exploratory pilot report](phase3_pilot_report.md).

**Record date:** 11 December 2026  
**Provenance reconciliation:** [PR #30](https://github.com/MMIR-DS/ecomopti/pull/30)  
**Repository:** MMIR-DS/ecomopti  
**Audited main commit:** 43ec3f1a342ae9052725ceb1a63fbaca9890dbf0

## Latest exploratory Phase 3 pilot

- Workflow run: [#48735823240](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240)
- Experiment: 32 benchmark replicates, eight scenarios, five meta-learners.
- Source branch: research/phase3-pilot-run-20261211
- Source commit: 623654bf5e36cd0fc988333baff634d468f30ac6
- Artifact: phase3-exploratory-pilot (ID 16495799434; created 11 December 2026 07:26 UTC; expires 25 December 2026)
- Artifact SHA-256: d2d1711aabb1e6da9674e098bcef294ff7788ee6a0877967db26aac857384d13
- Interpretation: exploratory conditional Monte Carlo on the fixed Phase 1 customer rows. Four replicates per scenario are descriptive summaries, not population confidence intervals or independent-population validation.
- Decision: NO-GO for decision-grade customer targeting. No learner was selected for deployment.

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
