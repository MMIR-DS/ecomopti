# Phase 3 Gate 4 — Statistical precision plan (DRAFT)

**Status:** PROVISIONAL PLANNING ADDENDUM — NOT FROZEN — NOT EXECUTABLE  
**Date:** 2026-12-18  
**Applies to:** `phase3/gate4-design-v0.1`  
**Candidate:** Candidate B, unchanged  
**Holdout boundary:** No Gate 4 holdout has been generated, inspected, or evaluated.

## 1. Purpose and limitations

This addendum converts the draft Gate 4 endpoint ideas into a provisional Monte Carlo precision plan. It does not freeze the protocol, select hidden mechanism parameters, authorize a holdout, or authorize confirmatory execution.

The calculations below use exact binomial Clopper–Pearson (CP) limits for replicate-level binary endpoints. The repository pins SciPy 1.13.1. The calculations must be rerun and independently verified in that exact environment before protocol freeze; this planning note is not a substitute for that verification.

## 2. Provisional primary scenario matrix

Use four fixed primary cells:

1. Exact-null negative control under the new heteroskedastic-probit assignment family.
2. Canonical annular benefit band with adjacent harm band.
3. Geometry replication A: predeclared rotation/center change.
4. Geometry replication B: predeclared anisotropy/width change.

Do not include the optional support-shift cell in the primary family. It changes another dimension of the data-generating process and would complicate interpretation. A support-shift study, if later justified, should be separately preregistered and must not be added after any Gate 4 result is seen.

This matrix is a proposal only. The independent custodian must verify that the cells are scientifically distinct, sufficiently identified, and sealed before freeze.

## 3. Family-wise error allocation

For four primary cells, use a conservative Bonferroni allocation:

`alpha_cell = 0.05 / 4 = 0.0125`.

Use this adjusted one-sided alpha for the per-cell coverage lower limits and, conservatively, for the exact-null false-action upper limit. The resulting family-wise confidence protection is at least 95% across the four primary cells for the registered binary endpoints. Any additional confirmatory endpoints or claims require an explicit multiplicity allocation before freeze.

The independent Monte Carlo unit is one complete replicate, not an individual customer row.

## 4. Coverage precision and acceptance threshold

Target a two-sided CP interval half-width of approximately one percentage point when the true coverage is at the nominal 95% operating point. For four simultaneous primary cells, each CP interval uses two-sided alpha 0.0125 (tail probability 0.00625).

A provisional floor of **3,500 independent replicates per cell** meets this precision target at the nominal operating point. At n=3,500 and 3,325 covered replicates (95.0% observed coverage), the CP interval is approximately [0.940061, 0.958760], giving deviations of 0.994 and 0.876 percentage points from 0.95.

Separately, retain the draft per-cell acceptance criterion that the one-sided family-wise-adjusted CP lower limit must be at least 0.90. At n=3,500 and alpha=0.0125, this requires at least **3,190 covered replicates**; the exact lower limit at 3,190/3,500 is approximately 0.900081. The acceptance threshold is not the same thing as the precision target: the 95% nominal procedure is being assessed for coverage, while the 0.90 lower-limit threshold is the proposed minimum robustness guardrail.

These thresholds must be recomputed with SciPy 1.13.1 and independently checked before freeze.

## 5. Exact-null false-action threshold

For the null cell, retain the provisional requirement that the one-sided CP upper limit for replicate-level false action is no greater than 0.05. Using the conservative alpha=0.0125 allocation and n=3,500, this requires no more than **146 false-action replicates**; the corresponding upper limit is approximately 0.049932. At 147 false actions, the limit exceeds 0.05.

This endpoint must use the frozen Candidate B policy/abstention rule. Do not define a false action by inspecting oracle truth after the fact or by changing the decision rule.

## 6. Policy-value precision and final replicate count

A defensible numerical replicate count for policy value cannot yet be calculated because the minimum practically important net-value difference (`delta_min`) and a development-only estimate of the replicate-level standard deviation (`sigma_dev`) have not been approved and documented.

For the three positive-effect cells, use a conservative one-sided family-wise planning allocation of alpha=0.05/3 and target 90% power to detect the predeclared `delta_min` against exact no-action. A normal-approximation planning expression is:

`n_policy = ceil(((z_(1-alpha/3) + z_0.90) * sigma_dev / delta_min)^2)`.

The final per-cell replicate count must be at least:

`n_final = max(3500, n_policy)`.

The final calculation should use an appropriate finite-sample/t-based or simulation-based power analysis, and must account for the actual replicate-level endpoint distribution, dependence, and any planned multiplicity procedure. Estimate `sigma_dev` using development data only, never Gate 4 holdout outcomes. The user/project owner and independent reviewer must approve `delta_min` before freeze; it must not be chosen to make Candidate B pass.

Report policy usefulness separately from inference robustness. A coverage pass with no demonstrable positive net policy value, or with excessive abstention, must not be described as a useful targeting policy.

## 7. Freeze blockers

Before any confirmatory holdout is generated or accessed:

- Name and verify an independent custodian who is not the Candidate B developer, tuner, or primary analyst.
- Agree the exact covariate frame and feature mapping.
- Seal the assignment and annular response parameters and scenario-to-parameter mapping.
- Approve `delta_min`, estimate `sigma_dev` from development-only evidence, and finalize policy-value power/precision.
- Recompute and independently verify all CP integer thresholds in pinned SciPy 1.13.1.
- Complete the repository-wide seed collision audit.
- Freeze candidate, source, environment, runner, workflow, endpoint, multiplicity, threshold, stopping-rule, and report-schema hashes.
- Obtain independent protocol review and produce the signed freeze manifest.

No optional stopping, seed replacement, threshold adjustment, candidate retuning, holdout peek, or reuse of Gate 2/Gate 3 acceptance outcomes is permitted.

## 8. Current decision

**PROVISIONAL DESIGN ONLY.** The 3,500-replicate floor and the integer thresholds above are planning proposals, not frozen acceptance criteria. No Gate 4 holdout or confirmatory runner has been created or accessed. The real-world research gate remains NO-GO / NOT EVALUABLE; this synthetic study cannot establish real-customer effectiveness, ROI, transportability, or production readiness.
