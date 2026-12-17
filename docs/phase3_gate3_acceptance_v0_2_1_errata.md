# Gate 3 v0.2.1 frozen-protocol metadata errata

**Date:** 2026-12-17  
**Applies to:** `phase3_gate3_candidate_b_acceptance_v0_2_1`, version `0.2.1`  
**Frozen execution commit:** `7dbd09ee08978692d5455dd32386626c0fe88974`  
**Acceptance run:** [50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644)

This note records metadata inconsistencies found during the pre-integration audit. It does not change the frozen runner, aggregator, protocol document, freeze manifest, or any acceptance result. Those hashed files are intentionally left untouched so the completed study remains reproducible against its original hashes.

## 1. Protocol-document heading and status wording

The file `docs/phase3_gate3_acceptance_protocol_v0_2_1.md` begins with the heading “Candidate B acceptance protocol v0.2.0” and labels Section 5 criteria “proposed”. These are stale copy-forward labels. The authoritative protocol identity is the freeze manifest:

- Protocol ID: `phase3_gate3_candidate_b_acceptance_v0_2_1`
- Version: `0.2.1`
- Status: `FROZEN`

The exact frozen operating thresholds are:
- Coverage: at least 1,197/1,300 successes in each of seven primary mechanisms, with one-sided Clopper–Pearson lower bound and Bonferroni alpha 0.05/7.
- Exact-null false actions: at most 48/1,300 in each of three null mechanisms, with one-sided Clopper–Pearson upper bound and Bonferroni alpha 0.05/3.

The document body and the v0.2.1 freeze manifest describe these same criteria; the stale heading and “proposed” label do not indicate that the run was unfrozen.

## 2. Duplicate root-seed metadata conflict

The freeze manifest contains two root-seed fields:
- Top-level `root_seed`: `20261219`
- Nested `seed_namespace.root_seed`: `20261218`

The nested value is stale metadata. The executed v0.2.1 runner defines `ROOT_SEED = 20261219`, validates the top-level manifest field against that value, and uses that seed for every registered stream. The v0.2.1 shard reports and independent seed audit are consistent with `20261219`. The nested `20261218` value must not be used to reproduce the run.

## 3. Stale frozen-code commit field

The manifest's `frozen_code_commit_sha` points to `7e5e3aebdc97116ab35c87173d3d45050471128a`, the earlier v0.2.0 protocol-freeze commit. The v0.2.1 collision-free seed correction and its freeze files were committed at `7dbd09ee08978692d5455dd32386626c0fe88974`; this is the source commit recorded by the v0.2.1 acceptance workflow and shard provenance. The stale manifest field is not used by the runner's fail-closed checks. For reproducing the completed v0.2.1 study, use the execution commit `7dbd09ee08978692d5455dd32386626c0fe88974` and the exact per-file hashes in the frozen manifest.

## 4. Stale workflow path in the frozen execution metadata

The v0.2.1 freeze manifest's `execution.workflow` field points to `.github/workflows/phase3-gate3-v02-acceptance.yml`, which is the v0.2.0 workflow. This is a stale copy-forward path and does not identify the workflow that executed the v0.2.1 acceptance.

The actual v0.2.1 acceptance used `.github/workflows/phase3-gate3-v021-acceptance.yml` and completed in [GitHub Actions run 50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644). The v0.2.1 workflow file is included in the freeze manifest's `file_hashes.acceptance_workflow_sha256` entry, and the completed run and shard provenance identify the v0.2.1 execution commit `7dbd09ee08978692d5455dd32386626c0fe88974`.

This is a documentation/provenance-pointer inconsistency, not evidence that the v0.2.1 run used the v0.2.0 workflow. The actual workflow, run, source commit, and workflow hash are independently traceable. For reproducing the completed v0.2.1 study, use `.github/workflows/phase3-gate3-v021-acceptance.yml` and run `50094843644`; do not infer the executed workflow from the stale `execution.workflow` field.

The original freeze manifest, its declared hashes, the frozen runner and aggregator, and all acceptance artifacts remain unchanged. This erratum is interpretive documentation only.

## 5. Preservation and future correction

Do not edit the original v0.2.1 frozen files or regenerate its acceptance artifacts. Treat this errata as the interpretive companion to the immutable study record. Any future protocol version should:
- remove duplicated seed metadata or assert equality between all seed fields;
- bind the frozen source commit explicitly and validate it in both runner and aggregator;
- correct the protocol document's version heading and distinguish frozen criteria from planning rationale.

These metadata defects do not alter the independently verified 9,100-unit results, statistical calculations, or the Gate 3 verdict. Gate 3 inference robustness passed; synthetic policy usefulness was demonstrated in two of four positive-effect mechanisms. The study remains non-decision-grade, and real-customer targeting/production remains NO-GO.
