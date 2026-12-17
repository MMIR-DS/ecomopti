# Phase 3 Gate 3 — Candidate B acceptance protocol v0.2.0

**Status:** FROZEN for this registered synthetic acceptance study. This is not decision-grade evidence and does not authorize real-customer targeting or production use.
**Date:** 2026-12-17
**Candidate:** Candidate B conditional residual moments, unchanged from Gate 2 v2.
**Base evidence:** Gate 3 inference pilot, commit `9ea4c5870145784c5c6dc2db4537ec1000a685e4`, 16 scenarios × 100 replicates.

## 1. Purpose and decision structure

Gate 3 must make two distinct decisions:

1. **Inference robustness:** whether the frozen Candidate B procedure maintains simultaneous lower-bound coverage and exact-null false-action control over a prespecified identified synthetic mechanism family.
2. **Policy usefulness:** whether the policy actually selected by Candidate B delivers positive net value against the exact no-action baseline in positive-effect mechanisms.

These outcomes must never be collapsed into one score. A procedure can pass inference calibration while abstaining so often that it is not useful for policy targeting.

This protocol does not authorize real-customer targeting, CRM export, campaign execution, or production use.

## 2. Frozen method and data

- Candidate B, policy learners S/T/X/R/DR, five-fold training-only OOF construction, Student-t/Bonferroni one-sided 95% lower bounds, 10% capacity, exact-zero no-action, propensity clipping, learner configurations, economic assumptions (treatment value 100 and cost 2), Phase 1 covariate rows and 65/35 split remain unchanged.
- Verify the Gate 2 freeze manifest and exact source/configuration/covariate/split hashes before any model fitting. Fail closed on mismatch.
- No tuning, candidate selection, policy-family changes, altered economics, altered capacity, or split changes.
- No Gate 2 acceptance indices or data reuse.
- No wild bootstrap.
- Oracle truth is evaluator-only, after training and policy selection.

## 3. Scenario roles

### Primary identified acceptance family (7 mechanisms)

1. `dev_randomized_null`
2. `dev_randomized_constant`
3. `dev_randomized_smooth`
4. `dev_observed_null`
5. `dev_observed_constant`
6. `dev_observed_smooth`
7. `gate3_nonlinear_observed_confounding_exact_null`

These are the primary mechanism-specific coverage components. Identification requires randomization or correctly measured exchangeability and positivity. The nonlinear observed-confounding control is included specifically to test measured nonlinear assignment response under the exact null.

### Exact-null false-action family (3 mechanisms)

- `dev_randomized_null`
- `dev_observed_null`
- `gate3_nonlinear_observed_confounding_exact_null`

Each is evaluated separately. No pooling to hide a mechanism-specific failure.

### Secondary stress-only family

- `val_nonlinear_piecewise_harm`, `val_poor_overlap_sparse`: exposed validation scenarios; report separately, not part of the primary acceptance family.
- `gate3_poor_overlap_exact_null`: weak-support sensitivity; not a primary coverage gate. Low ESS is not automatically non-identification.
- Four formerly locked scenarios: exposed stress-only, never blind Gate 4 evidence.
- `gate3_latent_confounding_exact_null` and `gate3_structural_nonoverlap_exact_null`: identification-boundary diagnostics only. Latent confounding violates exchangeability; structural non-overlap violates positivity. Their coverage/false-action values cannot be treated as identification-valid acceptance evidence.

## 4. Replicate and seed plan

- 1,300 fresh replicates per primary scenario, indices 0–1,299.
- Seven primary scenario shards; 9,100 primary scenario-replicate units total.
- Root seed namespace: `20261219`, distinct from Gate 2 (`20261215`) and Gate 3 pilot (`20261217`).
- Dedicated non-overlapping stream IDs for DGP generation, training, calibration, nuisance/moment models, learner random states, and evaluation.
- The four secondary stress families may use the same replicate count only if separately budgeted; they do not affect the primary decision.
- No optional stopping, seed replacement, early acceptance, or post-result sample-size extension. If the run is invalidated by an infrastructure/provenance defect, document the defect and issue a new protocol version before rerunning.

Rationale: 1,300 replicates matches the scale of Gate 2 v2's frozen acceptance design and provides useful exact-binomial precision for mechanism-specific rates. It is not a remedy for low per-customer decision power; it only estimates operating characteristics more precisely.

## 5. Primary statistical criteria — proposed

Use one-sided exact Clopper–Pearson limits. Control family-wise Monte Carlo error separately within each endpoint family.

### G3-A: joint coverage

For each of the seven primary mechanisms, the one-sided Clopper–Pearson lower limit must be at least 0.90, with per-mechanism alpha = 0.05/7. Nominal joint coverage remains 95%; 0.90 is a lower-confidence guardrail, not a change in nominal confidence.

At n=1,300, the implementation must calculate and freeze the exact integer success threshold using the pinned SciPy version; the planning calculation is approximately 1,197 successes per mechanism. The code, not a rounded table, is authoritative.

### G3-B: exact-null false actions

For each of the three exact-null mechanisms, the one-sided Clopper–Pearson upper limit must be at most 0.05, with per-mechanism alpha = 0.05/3. At n=1,300, the planning calculation is approximately 48 or fewer false actions per mechanism. The implementation must calculate exact integer thresholds with the pinned SciPy version.

### G3-C: integrity

All 9,100 primary units must be present exactly once; all seeds unique across their declared namespaces; training/evaluation IDs disjoint; no oracle training leakage; frozen input hashes match; no Gate 2 acceptance access; no Gate 4 blind-holdout access; all reports/artifacts hash-verified; targeted tests and full CI pass.

Overall inference-robustness status is PASS only if G3-A, G3-B, and G3-C all pass. No averaging across mechanisms.

## 6. Policy usefulness — separate decision axis

For the four positive-effect primary mechanisms (randomized/observed × constant/smooth), report per-replicate:

- selected policy and selected fraction;
- selected policy's simulator-truth net value per eligible customer;
- no-action value (exactly zero);
- mean selected value and a one-sided Monte Carlo confidence interval;
- regret versus the simulator oracle;
- learner-menu regret and Candidate B selection penalty as separate decompositions;
- harmful-treatment fraction and abstention rate.

A mechanism demonstrates positive synthetic policy usefulness only if its one-sided Student-t test of mean selected net value > 0 has a Holm-adjusted p-value ≤0.05 across the four positive-effect mechanisms. Also report the ordinary one-sided 95% Monte Carlo lower confidence bound for each mean. Holm-adjusted p-values, not unadjusted intervals, govern the familywise usefulness claim.

This is a synthetic usefulness statement conditional on the fixed Phase 1 population and registered DGP—not a real-customer ROI claim. The Gate 3 report must show inference robustness and usefulness side by side, with each mechanism's adjusted p-value reported separately. If zero of four mechanisms passes, label the result **CALIBRATED BUT NOT DEMONSTRABLY USEFUL**; if some but not all pass, label it **CALIBRATED WITH PARTIAL SYNTHETIC USEFULNESS EVIDENCE**; only if all four pass may the full four-mechanism usefulness claim be made. None of these synthetic outcomes is an overall product GO.

## 7. Precision and reporting

- Report exact binomial counts/rates and familywise-adjusted one-sided Clopper–Pearson limits for the seven coverage and three false-action components.
- For continuous policy-value, regret-decomposition, customer-selection-fraction, and harmful-treatment-fraction metrics, report replicate mean, SD, Monte Carlo SE, and ordinary two-sided 95% Monte Carlo t intervals. For selected-policy net value, also report the ordinary one-sided 95% Monte Carlo lower bound. Holm-adjusted p-values—not these unadjusted intervals—govern the four familywise usefulness claims.
- Report selected-policy counts by learner. Report the replicate-level no-action/any-action rate with exact two-sided 95% Clopper–Pearson intervals. The customer-level selected fraction is a continuous replicate-level metric and must not be pooled as if all repeated customer rows were independent binomial trials.
- Report learner-menu regret separately from Candidate B's selection penalty.
- Include all input hashes, scenario registry version, source commit, seed manifests, environment, runtime, artifact digests, and evidence-boundary fields.
- The 100-replicate pilot is exploratory. Its point estimates must not be used to change Candidate B or tune acceptance thresholds.

## 8. Stop conditions and interpretation

Stop before fitting if any frozen hash, split, source, scenario, or seed-namespace check fails. Stop and mark the run invalid if any duplicate/missing unit, ID overlap, oracle leakage, or prohibited holdout access is detected.

Poor overlap is a support limitation, not automatically non-identification. Latent confounding and structural positivity failure remain nonidentified by design. High empirical coverage in a nonidentified stress does not establish identification.

All findings are conditional on the fixed Phase 1 covariate population and simulator assumptions. No population-generalization, real-customer identification, treatment effectiveness, ROI, or production-readiness claim follows.

## 9. Execution runner and freeze controls

The acceptance execution path is implemented as a manually dispatched, sharded workflow:

- 7 primary mechanisms × 13 shards × 100 replicates = 91 immutable shards and 9,100 primary units.
- Maximum parallelism: 20 shard jobs; each shard has a six-hour timeout, followed by deterministic aggregation.
- Each shard regenerates the same Phase 1 covariate population and fails closed unless the committed freeze manifest matches the protocol ID/version, root seed, primary scenario family, replicate count, frozen Candidate B identity, and SHA-256 hashes of the protocol document, helper, runner, aggregator, workflow, Gate 2 freeze manifest, and selected learner configuration.
- The workflow is push-triggered only by addition of the committed freeze manifest on this research branch; ordinary pushes do not launch the study. A workflow_dispatch fallback is retained where GitHub exposes the branch workflow.
- The aggregator requires all 91 exact shard intervals, 9,100 unique scenario/replicate units, globally unique seeds in each declared stream, identical frozen input hashes and runtime versions, and all evidence-boundary checks.

Runtime planning evidence is limited: the Gate 2 v2 study processed 7,800 units in approximately 39 minutes, while the separate 1,600-unit Gate 3 pilot took approximately 22 minutes. Those workflows differ in runner implementation and parallelism; these observations are not a reliable service-level estimate. The 91-shard primary study therefore uses a conservative per-shard timeout and must report actual elapsed time and runner environment. No secondary stress scenarios are included in this confirmatory run; stress-only mechanisms remain outside the primary decision.

## 10. Freeze review record

The pre-freeze review is complete:

1. **Scenario families:** seven identified primary coverage mechanisms and three exact-null false-action mechanisms are registered. Poor-overlap, latent-confounding, structural-non-overlap, validation, and formerly locked scenarios remain stress-only or identification-boundary diagnostics and are excluded from this acceptance study.
2. **Exact operating thresholds:** under the repository-pinned SciPy 1.13.1, the tests confirm a minimum of 1,197/1,300 joint-coverage successes per primary mechanism (one-sided CP lower bound with Bonferroni alpha 0.05/7) and a maximum of 48/1,300 false actions per exact-null mechanism (one-sided CP upper bound with Bonferroni alpha 0.05/3).
3. **Usefulness inference:** the one-sided Student-t tests and Holm correction across four positive-effect mechanisms are covered by unit tests. The report retains per-mechanism adjusted p-values, two-sided Monte Carlo intervals for continuous metrics, one-sided 95% lower bounds for selected net value, and exact binomial intervals for replicate-level no-action rates. Partial usefulness is reported as partial; it is not collapsed into an all-or-nothing or composite score.
4. **Runtime and cost:** the fixed primary design is 9,100 units in 91 shards of 100, with maximum parallelism 20 and six-hour per-shard timeout. Historical Gate 2 and pilot durations are planning references only. No secondary stress run is part of this acceptance protocol.
5. **Integrity and evidence boundaries:** runner and aggregator enforce file hashes, the separate 20261219 seed namespace and collision-free learner random states, all 91 exact shard intervals, unique seeds per stream, fixed Gate 2 feature/split hashes, train/evaluation disjointness, oracle exclusion from training, no Gate 2 acceptance reuse, no validation/locked-mechanism generation, no wild bootstrap, and no Gate 4 access.

The v0.2.0 execution was invalidated before aggregation because the 32-bit learner-seed derivation produced a deterministic collision. No v0.2.0 shard is carried into this study. Version 0.2.1 uses a fresh root-seed namespace and a bijective 32-bit mapping over the complete registered learner-coordinate domain, with an exhaustive uniqueness regression test. The protocol is frozen only for this synthetic acceptance experiment. A statistical pass does not establish real-customer causal identification, ROI, or production readiness. No PR is merged by this protocol.