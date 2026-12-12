# Phase 3 meta-learner comparison — implementation checkpoint

The isolated research package now includes five CATE estimators with a shared
HistGradientBoosting base learner:

- S-Learner: one outcome model with treatment appended to X.
- T-Learner: separate control and treatment outcome models.
- X-Learner: T-Learner outcome models, cross-arm imputed effects, two effect
  models, and propensity-weighted combination.
- R-Learner: cross-fitted marginal outcome and propensity nuisances, followed
  by weighted residualized-effect regression.
- DR-Learner: cross-fitted arm-specific outcome and propensity nuisances,
  AIPW pseudo-outcomes, and a final effect model.

All methods estimate tau(x) = E[Y(1)-Y(0)|X=x]. With Y=1 denoting churn,
negative values mean treatment reduces churn.

The common base learner and fixed parameters make this an initial controlled
comparison, not a claim that each learner has been optimally tuned. Nuisance
cross-fitting is used for R and DR. The X-Learner uses the standard propensity
blend of its two imputed-effect models.

## Explicit baseline configuration

The estimator module now exposes a versioned configuration manifest, and each
cross-family benchmark report records the exact configuration and random state
used for every learner. The fixed HistGradientBoosting settings are:

| Parameter | Value |
|---|---:|
| learning_rate | 0.06 |
| max_iter | 80 |
| max_leaf_nodes | 7 |
| min_samples_leaf | 15 |
| l2_regularization | 1.0 |
| early_stopping | false |

The shared propensity model is LogisticRegression with C=1.0, max_iter=3000,
and solver=lbfgs. R/DR use five-fold StratifiedKFold nuisance cross-fitting by
default; R/DR and the X-Learner clip estimated propensity scores to [0.05, 0.95]
at the points recorded in the estimator code. The benchmark assigns learner
random states as model_seed + learner_index × 101; component models use
documented deterministic offsets.

These are deliberately fixed baseline settings. No learner-specific
hyperparameter search has been performed. A fair baseline comparison is not
evidence that all five methods are equally well tuned. Hyperparameter selection
must use development data only, be budget-matched, and be frozen before any
locked-test evaluation.

## Not included yet

- Causal Forest is not included in this implementation slice. It needs a
  separately reviewed optional dependency and its own cross-fitting and
  inference contract.
- No confirmatory benchmark or GO/NO-GO gate is declared here.
- No learner output is wired into Phase 4, API, dashboard, or customer exports.

## Research references

- Künzel et al. (2019), Metalearners for estimating heterogeneous treatment
  effects using machine learning, PNAS.
- Nie and Wager (2021), Quasi-Oracle Estimation of Heterogeneous Treatment
  Effects, Biometrika.
- Kennedy (2020), Towards optimal doubly robust estimation of heterogeneous
  causal effects.

The estimator implementations are research-only and require a separate
benchmark protocol using the isolated DGP and locked validation/test splits.
