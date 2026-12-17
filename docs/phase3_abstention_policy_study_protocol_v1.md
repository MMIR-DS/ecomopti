# Phase 3 abstention and risk-aware policy study protocol v1 (proposal)

**Status:** research proposal only; no policy code or thresholds implemented.  
**Parent work:** development tuning search v1 and one-time frozen validation diagnostic v1.  
**Scope:** synthetic causal policy research only. No real-customer targeting, CRM export, campaign execution, or production deployment.

## 1. Motivation from the completed experiments

The development search improved CATE PEHE for four of five learners. The frozen validation diagnostic then showed why PEHE alone is not a decision criterion:

- All four non-baseline tuned configurations improved PEHE on both validation mechanisms.
- In the nonlinear confounding / piecewise benefit-harm validation mechanism, every learner's tuned policy had negative synthetic net value, while no-action had value zero.
- Effect-ranking correlations remained negative for all learners in that mechanism.
- The current positive-predicted-net-value top-k rule still selected harmful customers and did not reliably abstain.

The current validation mechanisms are now consumed for this v1 diagnostic and must not be reused for policy-rule tuning or threshold selection.

## 2. Research evidence

1. **Athey & Wager (2021), Policy Learning With Observational Data, Econometrica.** Uses doubly robust causal effect scores to learn treatment policies subject to application constraints and establishes regret guarantees under its identification and regularity assumptions. This motivates evaluating policies by causal value, not CATE error alone. https://doi.org/10.3982/ECTA15732
2. **Chernozhukov, Lee, Rosen & Sun (2025; revised 2026), Policy Learning with Confidence (PoLeCe).** Selects policies using simultaneous lower confidence bounds on policy welfare, balancing estimated value and estimation uncertainty. A known control policy can be included with known value and zero standard error. This is the strongest first candidate for a principled no-action option. https://arxiv.org/abs/2502.10653
3. **Ghoummaid & Shalit (NeurIPS 2024), When to Act and When to Ask.** Studies deferral to a human expert under bounded hidden confounding. This is relevant conceptually, but EcomOpti currently has no human-expert decision/outcome data to estimate a deferral policy. https://proceedings.neurips.cc/paper_files/paper/2024/hash/660cf2a1eabe448920a3ab6754555adb-Abstract-Conference.html
4. **Alaa, Ahmad & van der Laan (NeurIPS 2023), Conformal Meta-learners for Predictive Inference of Individual Treatment Effects.** Develops marginal predictive intervals for ITEs on top of CATE meta-learners. These are not conditional confidence intervals for each customer's CATE and do not by themselves establish individual-level causal certainty. https://proceedings.neurips.cc/paper_files/paper/2023/hash/94ab02a30b0e4a692a42ccd0b4c55399-Abstract-Conference.html
5. **Kallus (Management Science 2023), Treatment Effect Risk: Bounds and Inference.** Studies bounds and inference for lower-tail risk (CVaR) of individual treatment effects, addressing the risk that average benefit hides harm to a subpopulation. https://doi.org/10.1287/mnsc.2023.4819
6. **Mandal (NeurIPS 2026), Distributionally-Robust Policy Learning with Observational Data.** Combines cross-fitted doubly robust scores with f-divergence/CVaR ambiguity sets to optimize worst-case policy value under covariate distribution shift. This may be a later robustness extension; it does not, by itself, resolve hidden confounding. https://arxiv.org/abs/2610.25591

## 3. Recommended primary design: policy-value lower confidence bounds with no-action

### 3.1 Define the utility estimand

For the current binary churn outcome (`Y=1` means churn), the simulator's incremental utility can be written as:

```text
U(a) = - treatment_value × Y - treatment_cost × a
```

The target is the incremental policy value relative to assigning no treatment:

```text
ΔV(π) = E[U(π(X))] - E[U(0)]
```

The no-action policy `π₀(X)=0` has known incremental value exactly zero. Keep simulator treatment value and treatment cost explicitly labelled as assumptions, not observed business margin or realized revenue.

### 3.2 Fixed policy menu

Use a small, predeclared menu, not a new unconstrained learner search:

- `π₀`: no action.
- Existing positive-predicted-net-value rule, capped at the current 10% capacity.
- Frozen S/T/X/R/DR score policies, with their development-selected configurations fixed.
- A risk-aware policy selected by maximizing a simultaneous lower confidence bound on incremental policy value (PoLeCe-style).

Keep the same policy menu across development replicates. If additional capacities or thresholds are added, version the menu before running outcomes.

### 3.3 Doubly robust policy-value estimation

Estimate each candidate policy's incremental value using cross-fitted doubly robust/AIPW scores built from factual `X, A, Y`, propensity estimates, and outcome regressions. Include treatment cost in the utility. Do not use oracle outcomes or true CATE for fitting, policy construction, nuisance estimation, or policy-value estimation; oracle truth is evaluator-only.

Use a policy-learning sample to construct the finite policy menu and a separate evaluation sample to estimate its values. Account for selection over the entire policy menu with a simultaneous confidence band rather than pointwise intervals.

### 3.4 No-action/abstention rule

For each policy `π`, estimate `ΔV(π)` and its standard error. Construct a simultaneous lower confidence bound:

```text
LCB(π) = estimated_ΔV(π) - critical_value × SE(estimated_ΔV(π))
```

Select the policy with the largest LCB, including `π₀` with LCB exactly zero. If every nonzero policy has LCB at or below zero, the selected policy is no-action.

This is a policy-level uncertainty rule. It does not imply that each treated individual has a positive treatment effect, and its guarantee depends on valid identification, nuisance estimation, cross-fitting, and confidence-band assumptions.

## 4. Comparators and evaluation

Compare:
1. No-action.
2. Current positive predicted-net-value top-k.
3. Frozen learner score policies.
4. PoLeCe-style policy-value LCB selection.
5. Optional CATE interval / conformal deferral as a secondary research comparator, only after its estimand and marginal-versus-conditional coverage are made explicit.

Primary evaluation dimensions:
- Estimated incremental policy value and simultaneous lower confidence bound.
- Empirical coverage of the policy-value lower bound across independent simulator replicates.
- Frequency of selecting a nonzero policy under exact-null mechanisms (false-action probability).
- Oracle regret and true synthetic incremental net value (evaluator-only).
- Harmful-treatment fraction among selected units and lower-tail harm diagnostics.
- Selected fraction, capacity utilization, treatment cost, and policy stability across seeds.
- Comparison with no-action in every mechanism; never report only the best-performing mechanism.

Do not combine PEHE, policy value, harm, and false-action metrics into one arbitrary weighted score.

## 5. Data design and leakage controls

- Use new development mechanisms/replicates for policy-rule construction. The two v1 validation mechanisms are no longer untouched and must not be reused for tuning.
- Reserve new, distinct validation mechanism families for one post-freeze diagnostic.
- Keep the four existing locked-test families ungenerated and unevaluated until the full confirmatory protocol and precision plan are frozen.
- Cross-fit nuisance estimates and evaluate policy value on observations not used to construct that policy.
- Use identical simulator draws for paired policy comparisons.
- Explicitly cross independent covariate/bootstrap population seeds, assignment seeds, outcome seeds, hidden-confounder seeds, and learner/model seeds. Current repeated mechanism draws on one fixed covariate frame are conditional Monte Carlo evidence only.
- If covariate rows are resampled, cluster/bootstrap at the customer level and state that inference is conditional on the empirical covariate distribution unless a genuinely new covariate generator is introduced.

## 6. Confounding and robustness boundaries

- Doubly robust policy-value estimation does not solve unmeasured confounding; its causal interpretation still requires identification assumptions (or a valid alternative such as an instrument).
- The human-deferral approach is not directly implementable without a defined expert decision process and suitable expert outcome/decision data.
- Distributionally robust optimization may address bounded covariate shift, but it does not repair hidden confounding or structural non-overlap.
- ITE conformal intervals have marginal predictive coverage under their assumptions; they are not individual causal-effect certainty or conditional CATE confidence bands.
- CVaR/tail-harm bounds are a possible secondary analysis, but require careful estimand alignment and inference.

## 7. Decisions required before confirmatory work

**Decision recorded 13 December 2026:** 95% is approved as the primary simultaneous policy-value confidence level for the first exploratory development-only prototype. The prototype also reports 90% and 99% sensitivity checks. This does not establish a confirmatory acceptance threshold or authorize customer targeting.

The following remain undecided and must be set before any new validation outcomes are opened:

1. Confirmatory simultaneous confidence level for policy-value lower bounds; the exploratory 95% choice is a candidate, not automatically the final confirmatory choice.
2. Maximum acceptable false-action probability under exact null.
3. Harmful-treatment tolerance or tail-risk criterion, with explicit recognition that individual harm is not directly observed outside simulation.
4. Minimum policy-value/effect of interest, if a nonzero practical-benefit margin is required.
5. Monte Carlo precision target and independent replicate count.
6. Whether 10% capacity remains the primary operating constraint or whether a different capacity/budget is intended.

A development-only sensitivity analysis may compare a predeclared grid of confidence levels and policy menus, but must not choose the final level by inspecting the reserved validation mechanisms.

## 8. Proposed next gate

**Implementation update:** a first development-only sample-split prototype has been added in `src/ecomopti/phase3/research/abstention_policy_v1.py`. It uses the approved 95% primary level, with 90%/99% sensitivity checks, and keeps no-action as an exact zero-value policy. The pilot must assess policy-value estimator bias and lower-bound coverage under randomized null and benefit mechanisms before stress testing confounding and overlap. Then stress it under observed confounding, poor overlap, and mechanism shift. Do not run new validation until the confidence level, false-action tolerance, harmful-action tolerance, estimand, and precision plan are approved.

**Current verdict remains:** real-customer targeting NO-GO; all results remain synthetic and exploratory.
