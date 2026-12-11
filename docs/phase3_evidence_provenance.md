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


## Test-split contamination record

- The original Phase 1 test split was evaluated in multiple exploratory Phase 3 pilot iterations, including the latest pilot run #9 (workflow run [48735823240](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240)).
- The independent audit observed at least nine recorded workflow runs and found that the benchmark runner evaluated both validation and test in each run. A complete per-run branch/SHA/usage table has not been reconstructed from the available historical records; no claim of exhaustive provenance is made here.
- **Decision:** the original test split is contaminated for Phase 3 research. It must not be used for tuning, model selection, confirmatory inference, or a GO decision.
- New benchmark code evaluates validation only and emits `evaluation_split=validation` and `test_split_used=false`. This prevents further test reuse but does not restore the historical holdout.
- Any future confirmatory study requires a newly designed evaluation protocol and an independent population or genuinely new treatment/outcome data. Repartitioning the same snapshot alone does not establish external-population validity.
