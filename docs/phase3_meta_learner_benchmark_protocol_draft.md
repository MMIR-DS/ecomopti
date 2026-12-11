# Phase 3 meta-learner benchmark protocol — draft, not frozen

**Status:** Design draft only. No confirmatory benchmark has been run under this protocol.  
**Current scientific verdict:** Phase 3 S-Learner/LCB decision policy remains NO-GO.  
**Implementation scope:** Research-only comparison of S-, T-, X-, R- and DR-Learners. No integration into Phase 4, API, dashboard, or customer exports.

This document is intended to prevent post-hoc changes to the data-generating process, metrics, model-selection rules, or acceptance criteria. It is not a preregistration until all items marked **TBD / approval required** have been resolved and a frozen copy is committed before confirmatory test evaluation.

## 1. Question and estimand

Compare the ability of five CATE meta-learners to recover conditional treatment effects and rank treatment policies under declared semi-synthetic churn scenarios.

- Outcome: Y=1 means six-month churn.
- Treatment: A in {0,1}.
- CATE convention: tau(x)=E[Y(1)-Y(0)|X=x]. Negative values indicate reduced churn.
- DGP truth convention: Delta_p(x)=p0(x)-p1(x)=-tau(x). Positive values indicate reduced churn.
- Economic truth: V_net(x)=Delta_p(x)*V(x)-C(x), where V(x) and C(x) are explicitly synthetic value and treatment cost.

The primary scientific question is whether an estimator recovers the known CATE and supports safe policy ranking across more than one declared response-function structure. It is not whether a synthetic policy creates real revenue, profit, CLV, or campaign ROI.

## 2. Existing infrastructure and required extension

Merged research foundations:
- DGP v2: train-only historical-risk calibration; Bernoulli treatment and outcome assignment; known potential-outcome probabilities; explicit sign and economic identities.
- DGP v3: independent random and DGP-parameter seeds; fixed Phase 1 covariate rows; synthetic economic scenarios; hashed split artifacts.
- Meta-learners: S/T/X/R/DR with shared initial HistGradientBoosting base settings.\n- Scenario parameter seed: the current exploratory layer perturbs the nominal feature-score coefficients using independent Normal draws with means [0.65, -0.45, 0.25] and standard deviations [0.06, 0.06, 0.025]. This distribution is implementation scaffolding only; it is not approved or frozen for confirmatory use.

**Required before confirmation:** add a separately versioned scenario layer (do not overwrite v2/v3) with explicit response-function scenarios, including an exact-null negative control. The current v2/v3 generators do not by themselves provide the full scenario matrix below. Scenario definitions, parameter values, and seed-generation rules must be fixed and hashed before any confirmatory test results are inspected.

## 3. Scenario matrix to implement

Each scenario must be generated from a declared mathematical function, not selected by inspecting model results.

| Scenario | Required truth structure | Purpose |
|---|---|---|
| Exact null | Delta_p(x)=0 for every customer | Detect false treatment actions and spurious apparent uplift |
| Constant benefit | Same positive absolute churn reduction for all customers | Test recovery without heterogeneity |
| Smooth heterogeneous benefit | Benefit varies continuously with pre-treatment covariates | Test CATE recovery |
| Risk-correlated benefit | Treatment effect is associated with baseline churn risk | Test whether risk-only ranking is competitive or misleading |
| Risk-orthogonalized effect | A predeclared feature-based response score is projected off train-set baseline risk; the resulting train-set effect has zero linear covariance with baseline risk | Stress-test separation between risk ranking and treatment-effect ranking without claiming statistical independence |
| Sparse benefit | Only a predeclared subset has non-zero benefit | Test concentration and false-positive targeting |
| Mixed benefit and harm | Some customers benefit and some are harmed | Test harmful-treatment avoidance |
| Mechanism-shift sensitivity | Declared response-function parameters differ across train/validation/test generation according to a fixed rule | Probe sensitivity to response-function shift; not new-population generalization |

The risk-orthogonalized scenario is not statistically independent of baseline risk: it enforces zero linear covariance with train-set baseline risk by construction only. Nonlinear dependence and out-of-split covariance may remain. The scenario layer must validate all potential-outcome probabilities, retain exact truth columns for evaluation only, and reject any use of truth fields as model features. The fixed Phase 1 covariate population remains a limitation: repeated seeds quantify simulation variability conditional on these source rows, not uncertainty over a new customer population.

## 4. Data separation and leakage controls

- **Train:** fit each learner, nuisance models, and the separate risk-only baseline.
- **Validation:** select any model or hyperparameter configuration and any policy operating point. No test outcomes or test truth may influence selection.
- **Test:** evaluate the frozen model and frozen policy exactly once per declared confirmatory replicate. Do not tune, select scenarios, or revise thresholds based on test results.
- Keep customer IDs for joins and audit only; never use them as model features.
- Exclude historical outcome labels, treatment, observed synthetic outcome, potential-outcome truth, propensity truth, true effects, and synthetic economics from CATE model features.
- Historical churn label E may train the risk-only baseline using the training split only. It must not be supplied as a feature to the CATE learners.
- The risk-only baseline must be an independently fitted deployable model using training-only X,E. Never use true_p0 as the risk-only comparator; it is an oracle quantity and may be used only for diagnostic truth analyses.
- Keep the existing source split IDs disjoint and verify hashes, schema, feature order, and row counts for every replicate.

## 5. Learners and model selection

Initial controlled comparison:
1. S-Learner
2. T-Learner
3. X-Learner
4. R-Learner
5. DR-Learner

The current common HistGradientBoosting configuration is a controlled first comparison, not evidence of optimal tuning. Report it separately from any tuned comparison. If tuning is performed, define the candidate search space and compute budget before execution; select using validation only and apply the same declared selection discipline to all learners. Any learner-specific nuisance settings must be documented.

Causal Forest is not in this first comparison. It may be added only after its optional dependency, supported Python versions, cross-fitting/inference contract, and CI behavior are separately reviewed.

## 6. Baselines and policy comparators

Evaluate every eligible scenario against:
- **No action:** treat nobody; net incremental value is zero by definition.
- **Random feasible policy:** random assignment among eligible customers under the same capacity/budget constraint; average over predeclared random seeds.
- **Risk-only policy:** rank by a training-only estimate of baseline churn risk from historical E, with no access to synthetic treatment-effect truth.
- **CATE policy:** rank by estimated incremental net value, using the frozen sign conversion -tau_hat(x), synthetic value-at-risk, and treatment cost.
- **Oracle upper bound:** rank by known test-set true incremental net value. This is a simulation diagnostic only and must never be described as deployable.

Use identical eligible populations and constraints for every policy. Compare value curves over a predeclared capacity/budget grid rather than selecting a favorable single operating point after seeing test results. **The grid and primary operating point are TBD / approval required.**

## 7. Metrics

### CATE recovery
- Test-set CATE RMSE / PEHE against known tau(x).
- Mean bias and calibration across predeclared effect strata.
- Rank association between estimated and true effects.
- Sign accuracy only on a predeclared non-negligible-effect subset; the subset definition is TBD / approval required.

### Policy quality and safety
- Mean true incremental net value per eligible customer and total value under each constraint.
- Regret relative to the oracle upper bound.
- Fraction of selected customers with truly harmful treatment effects.
- Fraction selected in the exact-null scenario and the resulting net value/cost.
- Budget/capacity feasibility, treatment count, and unused budget.
- Compare CATE and risk-only policies directly; do not use oracle risk as a baseline.

### Identification and diagnostics
- Raw propensity distribution, overlap summaries, and clipping fraction.
- R-Learner residual-weight effective sample size.
- DR pseudo-outcome distribution and nuisance diagnostics.
- Treatment-arm counts and outcome rates by split.
- Failure rate and explicit failure reasons. Failed replicates must not be silently dropped or converted to zero-valued scores.

## 8. Repeated-seed design and uncertainty

- Keep three random axes separate: parameter_seed for response-function coefficient perturbations, random_seed for treatment assignment/outcome draws, and model_seed for learner/risk-model randomness.\n- The current parameter-coefficient distribution is exploratory only and must be reviewed/frozen before confirmatory use. The number and values of seeds on each axis remain TBD / approval required.
- Predeclare the number of assignment seeds, DGP seeds, and scenario replicates (TBD / approval required).
- Report per-replicate results and distributions across seeds; do not report only pooled means.
- State explicitly that seed intervals are conditional on the fixed Phase 1 covariate rows. They do not provide external-population confidence intervals.
- Do not treat repeated Monte Carlo runs on the same fixed rows as independent customer samples.
- Preserve manifests, hashes, configuration, software versions, and exact commit SHA for every run.

## 9. Confirmatory gate — not yet frozen

No GO/NO-GO decision may be made until the user approves a complete, frozen acceptance table before confirmatory runs. The following values remain **TBD / approval required**:

- Minimum effect size of practical interest (MDE) by scenario.
- Maximum acceptable CATE RMSE / PEHE and bias.
- Minimum rank performance / policy-value improvement over risk-only and random baselines.
- Maximum harmful-treatment selection rate.
- Maximum exact-null false-action rate and null-policy regret.
- Required fraction of seeds/scenarios passing and treatment of failed replicates.
- Primary capacity/budget operating point and any multiplicity adjustment.

Previously discussed candidate values (including a 3-percentage-point MDE, synthetic value tolerances, and 200 contexts) were planning values only; they were not approved or frozen. They must not be silently reused as acceptance criteria.

A confirmatory run is prohibited until:
1. The scenario generator and scenario parameters are versioned and tested.
2. The train/validation/test protocol and model-selection space are frozen.
3. The risk-only model and policy comparators are specified without oracle inputs.
4. All metrics and acceptance thresholds are approved and frozen.
5. A preregistration commit SHA is recorded before test evaluation.

## 10. Interpretation boundary

Even a successful benchmark would establish performance only under the declared semi-synthetic scenarios and fixed Phase 1 covariate population. It would not establish causal identification in real observational campaign data, transportability to a new population, observed treatment benefit, real CLV, realized margin, ROI, production readiness, or authorization for customer targeting.

The current Phase 3 S-Learner/LCB NO-GO remains in force until a new method passes a separately frozen confirmatory protocol.