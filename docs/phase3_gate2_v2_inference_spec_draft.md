# Phase 3 Gate 2 v2 — inference specification draft

**Status:** Authorized research specification, pending independent mathematical review before any v2 experiment.
**Scope:** Gate 2 only. This document does not authorize use of the four locked mechanisms, reserved acceptance indices, production, CRM export, customer targeting, or PR merge.
**Source implementation audited:** PR #57 head `cf1931ada8a816623596f4b3144327ca81cec699`.
**Scientific contract:** Notion Gate 2 v2 decision dated 15 December 2026.

## 1. Frozen target and experiment contract

Retain the approved six-month binary churn estimand, generic baseline-risk design, separate scalar treatment value and cost, S/T/X/R/DR policy family, 10% capacity, policy weights, point estimator, and positive-LCB abstention rule. Within each replicate, construct one-sided 95% lower bounds with Bonferroni adjustment across the five nonzero policies. No-action has exact value and LCB zero.

The evaluation covariate rows, learned policies, policy weights, training sample, and fitted nuisance functions are fixed for conditional inference. Evaluation units are independent conditional on these fixed quantities and their covariates. Do not resample evaluation rows or covariates for the primary target.

The approved seed partitions remain disjoint:
- Selection/development comparison: replicate indices 550–1849 inclusive, 1,300 per development mechanism.
- Final acceptance: 1850–3149 inclusive, 1,300 per development mechanism; untouched until all methods, code, environment, protocol, and hashes are frozen.
- Four existing locked mechanisms remain untouched. Later independent confirmation requires a fresh mechanism family and seed namespace.

## 2. Exact score and target

For evaluation unit i, let:
- X_i be fixed pre-treatment covariates;
- A_i in {0,1} and Y_i in {0,1} be evaluation treatment and outcome;
- e_i = P(A_i=1 | X_i) be the true assignment probability;
- p_{ai} = P(Y_i=1 | A_i=a, X_i) be the true arm-specific outcome probability;
- \hat e_i be the fitted propensity after the deployed clipping operation, denoted \tilde e_i;
- \hat m_{0i}, \hat m_{1i} be fitted outcome regressions;
- w_{ik} in [0,1] be fixed policy-k inclusion weights;
- V be treatment value and C be treatment cost.

Define the deployed AIPW residual component:
\[
R_i = \frac{(1-A_i)(Y_i-\hat m_{0i})}{1-\tilde e_i}
      -\frac{A_i(Y_i-\hat m_{1i})}{\tilde e_i}.
\]

The deployed utility score and policy estimator are:
\[
S_i=V(\hat m_{0i}-\hat m_{1i}+R_i)-C,
\qquad
\hat\theta_k=\frac{1}{n}\sum_{i=1}^n w_{ik}S_i.
\]

The finite-cohort oracle target is:
\[
\theta_k=\frac{1}{n}\sum_{i=1}^n w_{ik}\{V(p_{0i}-p_{1i})-C\}.
\]

This is a conditional finite-cohort target, not a superpopulation target over new customer covariates.

## 3. Exact conditional moments and the key separation

Conditional on fixed X and fitted nuisance functions, define:
\[
q_{ai}=E[(Y_i-\hat m_{ai})^2\mid A_i=a,X_i]
=p_{ai}(1-p_{ai})+(p_{ai}-\hat m_{ai})^2.
\]

Then:
\[
\mu_i=E[R_i\mid X_i]
=\frac{(1-e_i)(p_{0i}-\hat m_{0i})}{1-\tilde e_i}
 -\frac{e_i(p_{1i}-\hat m_{1i})}{\tilde e_i},
\]
\[
M_{2i}=E[R_i^2\mid X_i]
=\frac{(1-e_i)q_{0i}}{(1-\tilde e_i)^2}
 +\frac{e_iq_{1i}}{\tilde e_i^2},
\qquad
v_i=\operatorname{Var}(R_i\mid X_i)=M_{2i}-\mu_i^2.
\]

The complete score has deterministic offset V(\hat m_0-\hat m_1)-C, so:
\[
\operatorname{Var}(w_{ik}S_i\mid X,T)
=w_{ik}^2V^2v_i,
\qquad
\operatorname{Var}(\hat\theta_k\mid X,T)
=\frac{V^2}{n^2}\sum_i w_{ik}^2v_i.
\]

**Variance is not bias.** The conditional mean error relative to the finite-cohort oracle target is:
\[
E[\hat\theta_k\mid X,T]-\theta_k
=\frac{V}{n}\sum_i w_{ik}(\tilde e_i-e_i)
\left[
\frac{p_{0i}-\hat m_{0i}}{1-\tilde e_i}
+\frac{p_{1i}-\hat m_{1i}}{\tilde e_i}
\right].
\]
Thus the AIPW score is conditionally unbiased when the propensity is correct (including no active clipping mismatch), or when both outcome regressions are correct. Otherwise a second-order nuisance-error term can remain. A larger SE cannot be described as correcting this bias. The development report must show variance calibration and conditional-bias diagnostics separately; oracle quantities remain evaluator-only.

## 4. Candidate A — conditional-mean-adjusted robust influence-function variance

This candidate estimates the conditional mean of the residual component using training data only, then uses the observed evaluation residuals to estimate heteroskedastic conditional variance.

1. On the outer training split only, create 5-fold out-of-fold nuisance predictions for every training row. Each row's propensity and arm-specific outcome predictions must come from nuisance models that did not train on that row. Use the same clipping rule as deployment.
2. Form the out-of-fold residual pseudo-outcome R_j^cf with the same formula as R_i.
3. Fit a predeclared regression \hat\mu_R(x) to (X_j, R_j^cf). Fit/tune only within the outer training split. The initial fixed candidate is HistGradientBoostingRegressor with the nuisance model's frozen regularization family; a constant-mean comparator is retained to detect whether nonlinear conditional-mean modeling adds value.
4. On the untouched evaluation rows, compute \hat\epsilon_i=R_i-\hat\mu_R(X_i).
5. For policy k, use the HC0 finite-cohort conditional variance estimate:
\[
\widehat{SE}_{IF,k}^2
=\frac{V^2}{n^2}\sum_i w_{ik}^2\hat\epsilon_i^2.
\]

No Bessel correction is applied: the target is a sum of row-specific conditional variances, and the conditional-mean model is trained independently of evaluation outcomes. Report an HC1 sensitivity diagnostic, but do not choose it post hoc. If all policy weights are zero, the policy estimate and bound remain exactly zero.

Interpretation and limitations:
- This is heteroskedasticity-robust with respect to the distribution of observed residuals, conditional on the fitted conditional-mean model.
- It is consistent for the target variance only if the training-derived conditional mean transports adequately to evaluation residuals and the evaluation units are conditionally independent.
- Conditional-mean model error adds a nonnegative squared-error component to expected residual squares when the target mean is correctly defined; it can therefore be conservative, but finite-sample behavior is not guaranteed.
- It does not correct the AIPW conditional bias shown in Section 3 and does not include training-stage model uncertainty.

## 5. Candidate B — model-based conditional second-moment variance

Use the same outer-training-only 5-fold out-of-fold residual pseudo-outcomes R_j^cf. Fit two separate conditional moment regressions on training rows:
\[
\hat\mu_R(x)\approx E[R\mid X=x],
\qquad
\hat M_{2,R}(x)\approx E[R^2\mid X=x].
\]
Predict both moments for each fixed evaluation row and set:
\[
\hat v_i=\max\{\hat M_{2,R}(X_i)-\hat\mu_R(X_i)^2,0\},
\qquad
\widehat{SE}_{M2,k}^2=\frac{V^2}{n^2}\sum_iw_{ik}^2\hat v_i.
\]

The moment regressors are trained only on the outer training split. Their model family and hyperparameters must be frozen before the selection comparison; no evaluation residuals or oracle probabilities may enter their fitting. Report the fraction of rows truncated at zero and the distribution of predicted variances. This estimator is model-based and may be misspecified; it is not automatically more robust than Candidate A.

## 6. Studentized bootstrap procedures

### 6.1 Wild multiplier bootstrap paired with Candidate A

Keep evaluation X, weights, fitted nuisance functions, learned policies, and training sample fixed. Let \hat\epsilon_i be Candidate A's residualized evaluation influence component. For each bootstrap draw b, generate independent Mammen multipliers \xi_i^{(b)} with mean zero, variance one, and third moment one. Reuse each row multiplier across all five policies.

For policy k:
\[
\hat\theta_{k}^{*(b)}-\hat\theta_k
=\frac{V}{n}\sum_iw_{ik}\xi_i^{(b)}\hat\epsilon_i,
\]
\[
\widehat{SE}_{k}^{*(b)}
=\frac{V}{n}\sqrt{\sum_iw_{ik}^2(\xi_i^{(b)}\hat\epsilon_i)^2},
\qquad
T_k^{*(b)}
=\frac{\hat\theta_k^{*(b)}-\hat\theta_k}
{\widehat{SE}_{k}^{*(b)}}.
\]

Use 9,999 draws and the deterministic per-replicate bootstrap seed. For each policy separately, take the empirical higher quantile at 0.99, corresponding to Bonferroni alpha 0.01 per policy. The lower bound is:
\[
LCB_k=\hat\theta_k-c_{k,0.99}\widehat{SE}_{IF,k}.
\]
Do not replace Bonferroni with max-t in the primary v2 architecture. Shared multipliers preserve dependence for diagnostics and paired comparisons. Degenerate zero-weight policies retain estimate/LCB zero and are excluded from studentization.

This bootstrap is conditional on the fitted conditional-mean model and fixed evaluation cohort. It does not correct nuisance bias or include training-stage uncertainty.

### 6.2 Conditional parametric bootstrap comparator

As a diagnostic comparator only, simulate shared evaluation assignments and binary outcomes for the fixed evaluation covariate rows from fitted \hat e_i, \hat m_{0i}, and \hat m_{1i}. For each draw, recompute the complete five-policy estimates and studentized standard errors using the frozen variance procedure. Keep all policies on the same simulated A/Y draw. Use a deterministic seed and 9,999 draws.

This procedure treats fitted nuisance models as the data-generating truth. It cannot reveal or correct their misspecification and is not eligible for candidate selection or a deployability claim unless separately justified and approved. It must not be confused with resampling evaluation rows.

## 7. Fixed comparisons and reporting

Compare, on the same method-selection partition:
1. Existing empirical full-score Student-t/Bonferroni baseline.
2. Existing Bernoulli plug-in conditional SE.
3. Existing residual-IPW second-moment diagnostic (historical comparator; do not rerun unless needed for exact reproducibility).
4. Candidate A robust IF SE + Student-t/Bonferroni.
5. Candidate A + studentized wild multiplier bootstrap with Bonferroni.
6. Candidate B model-based conditional second moment + Student-t/Bonferroni.
7. Conditional parametric bootstrap comparator.
8. Oracle conditional variance, evaluator-only reference.

Freeze point estimates, policy weights, candidate policy construction, economic parameters, clipping, five-policy family, and 95% confidence level. For each candidate method, apply the exact existing selector rule (largest candidate LCB; abstain unless the maximum is positive) to that candidate's own five bounds when measuring candidate-specific false actions and selected-policy frequencies. This does not change the selector; it evaluates the same selector under each candidate's bounds. Do not use the original method's bounds to stand in for a candidate's false-action rate. Report joint coverage separately for all six mechanisms, false actions separately for both exact-null mechanisms, marginal coverage by policy, interval widths, selected-policy frequencies, per-training-fit variation, conditional-bias diagnostics, and all integrity/provenance checks.

## 8. Method-selection and acceptance rules

Selection partition: indices 550–1849 only. Compare candidates paired on identical mechanism/replicate seeds. Candidate-specific selection and false-action metrics must use each candidate's own bounds with the unchanged selector rule. Candidate-specific selection and false-action metrics must use each candidate's own bounds with the unchanged selector rule. A deployable candidate is eligible to advance only if its observed selection-stage false-action rate is at most 3.0% in EACH exact-null mechanism. Oracle methods are never eligible. If no candidate meets the screen, stop before acceptance; do not relax 3.0%.

After candidate selection, freeze formulas, source, environment, protocol, hashes, and power analysis. Only then may acceptance indices 1850–3149 be generated and inspected. Final acceptance uses the approved intersection-union gate:
- Each of six joint-coverage mechanisms: one-sided 95% Clopper–Pearson lower limit >= 90% (currently 1,189/1,300 successes).
- Each of two exact-null mechanisms: one-sided 95% Clopper–Pearson upper limit <= 5% (currently at most 51/1,300 false actions).
- G2-C integrity/reproducibility requirements all pass.
Every component must pass. No pooling to conceal a mechanism failure.

The 3% development screen is the planning operating point, not a final guarantee. Its operating characteristics are strict: with n=1,300 and a screen of at most 39 false actions, a candidate whose true false-action rate is exactly 3.0% passes with probability about 54.2% in each null mechanism (about 29.4% across both if the mechanism-specific counts are independent). At a true 2.5% rate, the corresponding probabilities are about 89.1% per mechanism and 79.4% jointly. This screen can therefore reject a genuinely 3%-rate candidate due to Monte Carlo variation; report that risk and do not silently change the approved threshold. The 90% coverage lower-limit floor is not a direct proof of true coverage >=95%. At n=1,300 and the 1,189-success cutoff, true 92% coverage passes with probability about 78.0% (fails about 22.0%), while true 94% coverage passes about 99.99% of the time. Report the approved power curves and assumptions prominently.

## 9. Independent-review checklist — required before implementation/experiments

The independent reviewer must inspect the source implementation and this document, not merely comment on generic theory. Require explicit answers to:

1. Does Section 2 exactly match the deployed sign, clipping, weighting, normalization, and policy-value target?
2. Are the conditional mean, second moment, variance, and conditional-bias equations algebraically correct when true propensity e differs from clipped fitted propensity \tilde e?
3. Does the variance expression cover the complete weighted AIPW score, including all deterministic and random terms and covariance terms?
4. Is Candidate A a valid conditional HC0 estimator for the fixed-cohort target? What assumptions are needed for the training cross-fitted conditional-mean model to transport to evaluation?
5. Does Candidate B estimate the right conditional moments? Are truncation, nonnegativity, and finite-sample behavior adequately specified?
6. Is the Mammen wild multiplier statistic and its studentization correct? Does the 0.99 per-policy quantile correctly implement one-sided 95% Bonferroni simultaneous coverage across five policies?
7. Does the conditional parametric bootstrap correctly preserve the fixed-cohort target, and are its limitations properly stated?
8. Does any method inadvertently use evaluation outcomes to fit nuisance or variance models, oracle information, validation/locked-test data, or future acceptance indices?
9. Are the 3% feasibility screen, six coverage components, two false-action components, Clopper–Pearson limits, and power calculations consistent with the approved Notion v2 contract?
10. Identify any algebraic, statistical, software, or protocol defect that should block implementation. Provide corrected equations and a minimal test plan for every issue.

**Decision boundary:** no candidate is selected by oracle SE agreement. Candidate selection uses only the predeclared development outcomes and feasibility screen. Gate 2 remains NOT VALIDATED until the frozen acceptance partition passes every component.
