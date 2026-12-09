# Phase 3 — Causal uplift benchmark (DGP v2)

## Status and scope

Phase 3 is a semi-synthetic causal-method benchmark, not evidence of real campaign effectiveness. It uses the public Telco snapshot as pre-treatment covariates and creates a known randomized intervention/outcome process. It does not estimate actual customer-level intervention effects from the original Telco data.

**Phase 4 is intentionally blocked from consuming DGP v2 outputs.** Its current optimizer assumes positive relative uplift and multiplies it by the Phase 2 model-derived six-month charge proxy. DGP v2 estimates churn CATE with the opposite sign convention and has no observed economic outcome. Do not run Phase 4 until a separately reviewed Stage D changes its sign, units, value model, and policy objective.

## Run

After Phase 1 has generated the train, val and test splits:

    PYTHONPATH=src python -m ecomopti.phase3.build

## DGP and estimands

- A=1: treatment; assignment is Bernoulli with deterministic, saved e(X)=P(A=1|X).
- Y=1: churn.
- p0_churn: deterministic P(Y(0)=1|X).
- p1_churn: deterministic P(Y(1)=1|X).
- tau_cate_churn = p1_churn - p0_churn = E[Y(1)-Y(0)|X]. Beneficial treatment is negative.
- absolute_churn_reduction = p0_churn - p1_churn. Beneficial treatment is positive.
- Propensity is bounded by the predeclared [0.20, 0.80] design interval. No fixed-quota ranking is used.
- DGP context and potential risks are deterministic functions of pre-treatment covariates and invariant across splits. Baseline churn risk and treatment-response heterogeneity use distinct feature families so a risk-only policy is a meaningful baseline. Only assignment and observed outcomes use split-specific, recorded random seeds.
- DGP truth, propensity, identifiers, treatment, outcomes, E and T are excluded from the ordered feature contract.
- Random CLV quantiles, individual treatment-effect noise and revenue-weighted uplift are removed from the primary causal benchmark.

## Estimation

- S-Learner tuning and fitting use the same [X,A] representation.
- DR-Learner nuisance predictions are out-of-fold and include separate outcome regressions for A=0 and A=1 plus an estimated propensity model.
- DR final-stage hyperparameters are tuned against the cross-fitted DR pseudo-outcome, not raw Y.
- The DR score is m1(X)-m0(X)+A(Y-m1(X))/e(X)-(1-A)(Y-m0(X))/(1-e(X)). Propensity truncation is used only inside this estimator; raw overlap diagnostics are retained.

## Evaluation

Validation and test reports include CATE RMSE/PEHE, rank correlation, equal-count calibration bins, expected churn rate under a model-selected top-20% policy, no-treatment, random, risk-only and oracle policy values, and regret against the oracle. Report normalized PEHE and compare the learned policy directly with the risk-only policy. The random allocation is the no-ranking/constant-effect baseline. Random-policy uncertainty is summarized over 200 independent random allocations. Unit tests repeat the DGP under multiple independent seeds.

The policy-value unit is expected churn probability under known potential risks, not revenue, CLV, contribution margin, ROI or real campaign impact.

## Artifacts

- processed train/val/test CSVs and feature_contract.json
- propensity_diagnostics.json
- causal_metrics.json
- S-Learner, DR-Learner and ensemble prediction arrays
- training_diagnostics.json

Legacy AUOC/revenue-simulation artifacts and Phase 4 compatibility are not supported by this DGP version.
