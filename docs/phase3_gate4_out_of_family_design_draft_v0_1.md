# Phase 3 Gate 4 — Out-of-family synthetic confirmation design (DRAFT)

**Status:** DESIGN DRAFT — NOT FROZEN — NOT EXECUTABLE  
**Date:** 2026-12-18  
**Design branch:** `phase3/gate4-design-v0.1`  
**Base commit:** `1058fcf2da17890b82dad06b8fab598c31d724f8`  
**Candidate:** Candidate B conditional residual moments, unchanged from Gate 2 v2 and Gate 3 v0.2.1  
**Data boundary:** No Gate 4 holdout has been generated, inspected, or evaluated.

## 1. Purpose and evidence boundary

Gate 4 is intended to assess whether the frozen Candidate B inference-and-policy procedure generalizes to a genuinely new synthetic causal mechanism family that is structurally distinct from the mechanisms already used in development, validation, Gate 2, and Gate 3.

Gate 4 is not a real-world causal study. Even a successful result would support only a synthetic out-of-family robustness statement under the registered assumptions. It would not establish real-customer treatment effectiveness, ROI, transportability, production readiness, or permission to target customers.

This document is a design proposal only. It does not authorize data generation, holdout evaluation, or production activity.

## 2. Frozen objects and invariants

The following must remain unchanged from the frozen Candidate B/Gate 2/Gate 3 contract:

- Candidate B estimator, nuisance/moment-model specifications, learner menu, training-only OOF construction, propensity handling, inference method, confidence-bound construction, and abstention/selection logic.
- Outcome estimand and sign: for six-month churn (Y=1), define (Delta(x)=P(Y(0)=1mid X=x)-P(Y(1)=1mid X=x)=p_0(x)-p_1(x)). Positive (Delta) means churn reduction / benefit; negative (Delta) means treatment-induced harm.
- Six-month outcome horizon.
- Policy definition, 10% capacity, exact no-action baseline, and frozen economic assumptions (treatment value 100; treatment cost 2), unless a separately approved protocol amendment is made before any holdout access.
- No Gate 2 acceptance indices/outcomes or Gate 3 acceptance outcomes may be reused. No Candidate B tuning, learner replacement, policy redesign, or threshold adjustment based on Gate 4 evidence.
- Oracle truth is evaluator-only and never enters model fitting, nuisance estimation, policy selection, or candidate selection.

Any proposed change to these objects requires a new candidate/protocol version and cannot inherit earlier acceptance results.

## 3. New assignment mechanism family — heteroskedastic probit

### Proposed mathematical form

For standardized pre-treatment covariates (Z), define:

[
e(x)=P(A=1mid X=x)
=epsilon+(1-2epsilon)Phileft(
rac{alpha+eta^	op z+kappa z_1z_2}
{exp(eta z_3)}
ight)
]

where (Phi) is the standard normal CDF, (epsilon) is a fixed overlap floor, and the denominator is a covariate-dependent scale. The intercept (alpha) is calibrated by a deterministic, predeclared procedure to the target assignment rate using covariates only.

The proposed family is structurally distinct from the current randomized, logistic observed-confounding, nonlinear-logistic observed-confounding, poor-overlap logistic, latent-confounding, and structural-nonoverlap assignment regimes.

### Required assumptions and safeguards

- All assignment predictors are pre-treatment and observed by the learner.
- The mechanism is randomized conditional on the declared observed covariates; no hidden confounder is used in the primary identified family.
- (epsilon) is selected before the freeze to ensure strict positivity and adequate overlap; it is not tuned after observing candidate performance.
- The custodian must verify probability bounds, treatment-rate calibration, propensity distribution, and treated/control effective sample size using a sealed validation report.
- The assignment family must be tested for numerical stability and exact reproducibility before it is accepted into the frozen manifest.

Exact coefficients, heteroskedasticity strength, overlap floor, feature mapping, and intercept-calibration target are deliberately not fixed in this draft. They must be selected and sealed by the independent custodian before the confirmatory run.

## 4. New response mechanism family — localized annular benefit and adjacent harm

### Proposed mathematical form

Use at least two standardized pre-treatment covariates to form a rotated/elliptical radial coordinate:

[
r(x)=sqrt{(R_	heta(z-c))^	op
egin{bmatrix}a^{-2}&0\0&b^{-2}end{bmatrix}
R_	heta(z-c)}
]

Define the outcome-scale treatment effect as a difference of two localized radial bands:

[
Delta(x)=
A_bexpleft[-rac{(r(x)-r_b)^2}{2w_b^2}ight]
-
A_hexpleft[-rac{(r(x)-r_h)^2}{2w_h^2}ight]
]

with (r_h>r_b). The inner/first band is beneficial and the adjacent outer band is harmful. This is not a one-dimensional monotone, threshold, product-interaction, or sinusoidal response surface.

Generate control risk (p_0(x)) on a bounded probability scale and set (p_1(x)=p_0(x)-Delta(x)). The custodian must choose amplitudes and baseline bounds so that both potential-outcome probabilities remain strictly inside (0,1) for every eligible unit; clipping after the fact is prohibited because it changes the registered estimand.

### Required scenario roles

The proposed family should contain a small, fixed matrix of cells, all sealed before execution:

1. **Exact-null negative control:** (Delta(x)=0), under the new heteroskedastic-probit assignment family.
2. **Primary mixed-effect case:** localized benefit band plus adjacent harm band.
3. **Geometry-shifted replication:** same functional family, with a predeclared rotation/center/anisotropy change, not selected from candidate results.
4. **Support-shifted replication:** a predeclared covariate-support or baseline-risk shift within the same identified family, if and only if the shift can be justified without tuning on Gate 4 outcomes.

The final number of cells and their parameters must be frozen by the custodian. No scenario may be added, removed, or replaced after any outcome or candidate-performance result is revealed.

## 5. Population and data boundary

The preferred primary question is conditional mechanism generalization on the frozen Phase 1 feature schema and declared target covariate frame, with newly generated assignment and outcome draws and a new seed namespace. This isolates mechanism-family generalization and preserves the explicit limitation that results are conditional on that feature population.

A separate covariate-distribution shift extension may be considered only as a separately preregistered secondary study. It must not be mixed into the primary Gate 4 claim. Reusing the historical Phase 1 test split as a blind holdout is prohibited.

The exact covariate frame, row identifiers, preprocessing digest, exclusions, and population statement must be included in the freeze manifest. The independent custodian must ensure that no Gate 2/Gate 3 outcome, replicate, acceptance index, or result artifact is reused.

## 6. Confirmatory endpoints and proposed statistical contract

The final protocol must preserve mechanism-specific reporting and must not average away a failure.

### Inference robustness

- Primary coverage endpoint: mechanism-specific simultaneous lower-bound coverage for the frozen Candidate B interval procedure.
- Report exact success counts, rates, and one-sided Clopper–Pearson lower limits, with family-wise error control across the frozen primary cells.
- A candidate planning floor is a one-sided familywise-adjusted lower limit of at least 0.90 for each identified primary cell, with nominal interval coverage remaining 95%. This is a proposed guardrail, not yet frozen.
- Calculate exact integer success thresholds using the pinned statistical library and exact final family size before freeze.

### Exact-null false action

- In the exact-null cell, measure the replicate-level false-action rate using the frozen policy/abstention rule.
- Report exact counts/rates and one-sided familywise-adjusted Clopper–Pearson upper limits.
- A candidate planning ceiling is an upper limit no greater than 0.05. This is proposed, not yet frozen.

### Synthetic policy usefulness

- For each predeclared positive mixed-effect cell, report selected-policy net value against exact no-action, harmful-treatment fraction, selected fraction, abstention rate, oracle regret, and learner-menu regret.
- Use replicate-level values as the Monte Carlo unit; never treat repeated customer rows as independent replicates.
- If a familywise usefulness claim is made across multiple positive-effect cells, predeclare the one-sided test and multiplicity correction (Holm is the current candidate) before freeze.
- Report inference robustness and policy usefulness as separate axes. A calibration pass with high abstention or no demonstrated positive value must be described as calibrated but not demonstrably useful.

### Replicate count and precision

Do not copy the Gate 3 replicate count automatically. Determine Gate 4 replicate count by a written precision analysis for each primary endpoint, family size, target operating point, and Monte Carlo uncertainty. The final count must be fixed before execution. No optional stopping, early acceptance, post-result extension, or seed replacement.

## 7. Seed namespace and reproducibility

Candidate namespace proposal: root seed `20261223`, subject to a repository-wide collision audit and independent-custodian approval. This is intended to be distinct from Gate 2 (`20261215`), Gate 3 characterization (`20261217`), and Gate 3 acceptance (`20261219`).

Use separate, named streams for:
- mechanism-parameter generation or sealed parameter assignment;
- assignment draws;
- potential-outcome/factual-outcome draws;
- model/nuisance/learner randomness;
- evaluation and resampling.

The exact stream map, coordinate encoding, collision checks, and deterministic replay tests must be frozen. The secret mechanism parameters must not be encoded in publicly accessible workflow logs, ordinary CI artifacts, or learner-facing inputs.

## 8. Independent custody and access firewall — mandatory

A named independent custodian is a prerequisite. The custodian must not be the Candidate B developer, model tuner, or primary analyst.

The custodian owns:
- exact assignment and response parameters;
- any sealed generator/configuration required to create the holdout;
- the mapping from scenario IDs to sealed parameters;
- oracle truth and row-level potential outcomes;
- the one-time execution credential or controlled runner.

Before the custodian runs the evaluation:
1. Freeze the candidate source/configuration and hashes.
2. Freeze the complete statistical protocol, thresholds, multiplicity, sample size, stop rules, and report schema.
3. Freeze covariate-frame provenance and all input digests.
4. Freeze environment/container digest and exact workflow/runner/aggregator hashes.
5. Freeze the seed namespace and stream map.
6. Record independent review of the protocol and custody controls.
7. Produce a signed/hash-verified manifest and timestamped access log.

The analyst/development repository receives only preregistered aggregate outputs and provenance. It must not receive row-level oracle truth, hidden mechanism parameters, or unregistered diagnostics before the analysis and report are locked.

If a defect invalidates the run, do not repair and rerun against the same holdout. Record the invalidation, issue a new protocol version, and require a new independent holdout family.

## 9. Stop conditions

Stop before execution if any of the following holds:
- no named independent custodian or no enforceable access separation;
- incomplete or ambiguous estimand, outcome, economic, population, or policy definition;
- assignment positivity/overlap cannot be established by design;
- potential-outcome probabilities leave (0,1);
- the new family is not demonstrably structurally distinct from all previously used assignment and response families;
- seed collision or source/configuration/hash mismatch;
- unresolved candidate, protocol, environment, or covariate provenance;
- incomplete preregistration, multiplicity, precision, or acceptance thresholds.

Any row-level holdout/oracle leakage, unregistered peek, optional stopping, threshold adjustment, or candidate retuning invalidates confirmatory status.

## 10. Explicit exclusions

This design does not authorize:
- inspecting, generating, or evaluating Gate 4 holdout data before freeze;
- access to the four formerly locked Gate 3 scenarios as Gate 4 evidence;
- real-customer targeting, CRM export, campaign execution, or production activation;
- a real-world causal-validity, customer ROI, or product-readiness claim;
- changes to Candidate B or the frozen Gate 2/Gate 3 studies.

## 11. Open decisions before protocol freeze

1. Name and verify the independent custodian and access-control mechanism.
2. Approve the exact feature mapping and target covariate frame.
3. Select and seal assignment coefficients, heteroskedasticity, overlap floor, and treatment-rate target.
4. Select and seal radial geometry, benefit/harm amplitudes, widths, and baseline-risk function.
5. Decide the final scenario-cell count and whether a support-shifted cell is justified.
6. Complete precision-based replicate-count calculations and exact familywise operating thresholds.
7. Approve the primary/secondary endpoint hierarchy and multiplicity plan.
8. Complete a repository-wide seed namespace collision audit.
9. Freeze candidate, source, environment, workflow, and report hashes.
10. Obtain independent protocol review and create the signed freeze manifest.

**Current decision:** design direction approved by the project owner; protocol remains DRAFT / NOT FROZEN. No holdout has been generated or accessed. No confirmatory run is authorized.
