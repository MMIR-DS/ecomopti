# Phase 3 Gate 3 — Final outcome v0.2.1

**Decision date:** 18 December 2026  
**Final Phase 3 gate:** Gate 3  
**Protocol:** `phase3_gate3_candidate_b_acceptance_v0_2_1`, version 0.2.1  
**Source commit:** `7dbd09ee08978692d5455dd32386626c0fe88974`  
**Acceptance run:** [GitHub Actions run 50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644)  
**Final verdict:** **CALIBRATED WITH PARTIAL SYNTHETIC USEFULNESS EVIDENCE**

## Decision

Phase 3 is closed at Gate 3. The project owner cancelled Gate 4. Gate 5 was not a formal Phase 3 gate. No additional synthetic confirmation gate is in scope.

The decision is deliberately split into inference robustness and policy usefulness. Passing the first does not imply the second.

## Inference robustness — PASS

- **G3-A coverage:** PASS across seven registered identified synthetic mechanisms.
- **G3-B exact-null false-action control:** PASS across three registered exact-null mechanisms.
- **G3-C execution and provenance integrity:** PASS across all 91 shards and 9,100 unique mechanism/replicate units.
- All seven coverage lower bounds exceeded 90%; all three exact-null false-action upper bounds were below 5%.
- Frozen thresholds: at least 1,197/1,300 coverage successes per primary mechanism; at most 48/1,300 false actions per exact-null mechanism.

The independent raw-shard audit found no missing or duplicate shard identities, mechanism/replicate units, or declared seed-stream values. Training and evaluation IDs were disjoint; no oracle training leakage, Gate 2 acceptance-data reuse, Gate 4 holdout access, or wild-bootstrap draws were found. All 91 shard reports reproduced the aggregate counts and policy-value means.

## Synthetic policy usefulness — PARTIAL

Positive selected synthetic policy value was demonstrated in two of four positive-effect mechanisms:

| Mechanism | Mean selected true net value | One-sided MC lower bound | Holm-adjusted p-value | No-action rate | Positive value |
|---|---:|---:|---:|---:|---|
| Observed constant | 0.018184 | 0.015568 | 9.06e-29 | 90.69% | Yes |
| Observed smooth | -0.003198 | -0.004648 | 1.000 | 96.92% | No |
| Randomized constant | 0.019657 | 0.016945 | 6.54e-31 | 90.08% | Yes |
| Randomized smooth | -0.000946 | -0.001869 | 1.000 | 96.92% | No |

High abstention and the failure to demonstrate positive value in the two smooth-effect mechanisms are substantive limitations. Do not characterize Candidate B as broadly effective or useful for customer targeting.

## Interpretation and limitations

All results are conditional on the fixed Phase 1 covariate population and registered synthetic mechanisms. They do not establish:

- generalization to a newly sampled customer population;
- real-customer causal identification;
- real retention campaign effectiveness;
- actual revenue, contribution margin, ROI, or profit;
- production or customer-targeting readiness.

Real-customer targeting and production use remain **NO-GO**. The separate real-world research readiness stage remains **NO-GO / NOT EVALUABLE** because prospective treatment/outcome data, event clocks, measured economics, and an independent real-world holdout were not available.

The earlier multi-learner exploratory pilots remain historical research evidence and are not the final Gate 3 acceptance study. The Phase 3 → Phase 4 Version A workflow remains a synthetic engineering integration experiment; its estimated-input ILP is optimal only conditional on estimated values, not an oracle.

## Immutable provenance

- Frozen protocol: [`docs/phase3_gate3_acceptance_protocol_v0_2_1.md`](phase3_gate3_acceptance_protocol_v0_2_1.md)
- Protocol metadata errata: [`docs/phase3_gate3_acceptance_v0_2_1_errata.md`](phase3_gate3_acceptance_v0_2_1_errata.md)
- Acceptance workflow: [run 50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644)
- Execution commit: `7dbd09ee08978692d5455dd32386626c0fe88974`
- The frozen protocol, freeze manifest, runner, aggregator, and study artifacts must not be modified or retroactively reinterpreted. The errata is the companion record for stale metadata fields.
