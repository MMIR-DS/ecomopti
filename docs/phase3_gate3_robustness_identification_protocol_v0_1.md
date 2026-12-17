# Phase 3 Gate 3 — Robustness and Identification Protocol v0.1.0

**Status:** exploratory characterization protocol; not a frozen acceptance protocol.  
**Created:** 2026-12-17  
**Base commit:** `f3dab161b1932e42adab3b3cab51d05af7a81312`  
**Candidate:** Candidate B conditional residual moments, frozen at Gate 2 v2.

## Purpose

Gate 3 asks two different questions:

1. **Robustness:** how does the frozen inference procedure behave as assignment support and response-surface complexity change?
2. **Identification:** under which registered data-generating assumptions is the target causal effect identified from observed variables at all?

A numerical confidence-interval coverage result under a nonidentified DGP is not evidence that causal identification has been recovered. Gate 3 must label latent confounding and structural positivity failure as identification-boundary cases.

## Scenario inventory

The machine-readable matrix is in `gate3_protocol_v1.py`.

- Six existing development scenarios are the core development reference set.
- Two validation scenarios and four formerly locked scenarios are exposed stress-only scenarios. Their simulator/oracle behavior has already been inspected by code-level contract tests; they are not blind and cannot be relabelled as Gate 4 holdout.
- Four derived exact-null stress controls are added for nonlinear observed confounding, poor overlap, latent confounding, and structural non-overlap. They are protocol-derived combinations, not changes to the existing registry.
- The matrix deliberately retains both null and non-null response cases where the registry supports them.

## Identification interpretation

| Assignment mechanism | Interpretation |
|---|---|
| Randomized | Identified under randomized assignment and consistency assumptions. |
| Observed confounding | Identified only if the relevant confounders are measured, correctly adjusted, and positivity holds. |
| Nonlinear observed confounding | Same identification assumptions; tests misspecification risk when the assignment response is nonlinear. |
| Poor overlap | Weak support; positivity technically remains but practical identification can be unstable. |
| Latent confounding | Not identified from observed covariates by construction. |
| Structural non-overlap | Positivity fails for part of the target population; full-population effect is not identified without additional assumptions. |

These labels are design facts, not empirical diagnoses of real customers.

## Exploratory characterization stage

Version 0.1.0 defines a reproducible 100-replicate DGP characterization pilot using a new root-seed namespace (20261217), separate calibration and generation streams, and the same fixed raw Telco covariate rows. It records:

- assignment rate and propensity range;
- proportions with propensity below 0.05 or above 0.95;
- structural zero/one propensity fraction;
- treated/control inverse-probability effective sample sizes;
- true effect and synthetic net-value distributions;
- scenario exposure and identification labels.

This pilot is **not** Candidate B inference-performance validation. It does not evaluate coverage, false-action rates, policy regret, or real-world identification. It cannot close Gate 3.

## Frozen-method rule

Candidate B remains unchanged. Gate 2 v2 acceptance data and its replicate indices are prohibited for Gate 3 tuning or re-evaluation. Gate 3 uses a separate seed namespace. Any method change prompted by Gate 3 results requires a new candidate/version and cannot inherit Candidate B's Gate 2 pass.

## Final Gate 3 protocol items still open

Before a final Candidate B stress evaluation, separately predeclare:

1. estimands and aggregation hierarchy (per mechanism first; no pooling that masks failures);
2. precision-based replicate count and Monte Carlo uncertainty;
3. joint coverage and exact-null false-action operating characteristics;
4. multiplicity strategy across the mechanism family and endpoints;
5. overlap/ESS and policy-value/regret reporting;
6. a formal advance/no-advance rule and stop conditions.

No acceptance thresholds are inferred from Gate 2 or selected after seeing Gate 3 pilot results. The 100-replicate pilot is used only to understand simulator support and calibrate the design of the final protocol.

## Gate 4 firewall

The four exposed formerly locked scenarios are stress-only. Gate 4 requires a new, independently specified mechanism family, a separate seed namespace, a frozen protocol, and access control preventing code-level or learner-level inspection before confirmation.

## Evidence boundary

All evidence remains synthetic and conditional on the supplied covariate population and simulator assumptions. No real-customer treatment-effectiveness, campaign ROI, or production-readiness claim is authorized.
