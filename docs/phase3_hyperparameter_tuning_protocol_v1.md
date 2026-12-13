# Phase 3 learner hyperparameter tuning protocol v1

**Status:** protocol design; no search has been run and no learner has been selected.  
**Parent:** Monte Carlo precision pilot PR #56, head `a57b23105854a88f830de9a829382526fb6285d8`.  
**Scope:** research-only simulation; no customer targeting, CRM export, campaign execution, or production deployment.

## 1. Rationale

The current S/T/X/R/DR configurations are fixed baselines, not optimized configurations. Causal-ML tuning is not equivalent to ordinary outcome prediction tuning. In particular, predictive accuracy of nuisance models does not automatically imply accurate CATE estimates or better intervention decisions.

The protocol therefore keeps three evaluation layers distinct:

1. **Causal estimation:** held-out PEHE/RMSE, MAE, bias, and effect-ranking correlation against simulator truth.
2. **Decision consequences:** incremental policy net value against no-action, regret against the oracle policy, harmful-treatment fraction, selected fraction, and false-action fraction under exact null.
3. **Identification and robustness:** overlap, confounding, mechanism shift, and abstention/no-action behavior. Tuning cannot repair unmeasured confounding or positivity violations.

## 2. Data boundaries

- Development scenarios only may be used for hyperparameter selection.
- Candidate comparisons must use paired simulator seeds and the same covariate draws.
- Each candidate is fitted using factual `X, A, Y` only.
- Simulator oracle fields are evaluator-only and may be read only after predictions have been generated.
- Preprocessing/calibration is fitted on the corresponding training fold and reused unchanged on its held-out fold.
- The two registered validation mechanisms are reserved for a single post-freeze external mechanism assessment.
- The four locked-test mechanisms must not be generated, evaluated, tuned against, or otherwise inspected until the complete confirmatory protocol and precision plan are frozen.

## 3. Search design

### Learners

Run separate searches for S, T, X, R, and DR. Keep CausalPFN as a separately reported pretrained comparator; it is not part of the same tuning budget.

### Search strategy and budget

Use deterministic-seed randomized search over bounded, predeclared spaces. A small runtime/feasibility pilot precedes the full search. The pilot may identify software failures and compute cost but must not be used to change search spaces after seeing performance outcomes without versioning the protocol.

Candidate budgets must be identical across the five learners. All candidates, including failures, must be retained. A search-space or budget change creates a new protocol version.

### Parameters to consider

- HistGradientBoosting: `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`.
- X/R/DR propensity nuisance model: LogisticRegression `C`.
- X/R/DR propensity stabilization: clipping interval as a predeclared sensitivity parameter.
- Cross-fitting fold count remains fixed in the first search round; changing it would alter the estimation procedure and confound hyperparameter comparisons.

Suggested initial bounded domains (to be frozen after the feasibility pilot):
- `learning_rate`: log-uniform [0.02, 0.20].
- `max_iter`: discrete {50, 100, 200, 400}.
- `max_leaf_nodes`: discrete {3, 7, 15, 31}.
- `min_samples_leaf`: discrete {10, 20, 40, 80}.
- `l2_regularization`: log-uniform [0.001, 10].
- propensity `C`: log-uniform [0.001, 1000].
- clipping intervals: [0.01, 0.99], [0.025, 0.975], [0.05, 0.95], [0.10, 0.90].

These are candidate search ranges, not claims of optimality. They must be checked against fold sizes, treatment-arm counts, convergence, and the simulator's overlap regimes.

## 4. Selection objective and diagnostics

### Primary tuning objective

Select configurations by mean held-out CATE PEHE across development-only grouped folds and independent development seeds. This is the most direct available synthetic-truth criterion for the causal estimation task. It does not establish external causal validity.

### Required secondary metrics

- CATE MAE and bias.
- Spearman correlation of predicted versus true conditional effects, where defined.
- Policy net value and value per eligible unit at the predeclared capacity.
- Regret versus oracle and comparison with no-action.
- Harmful-treatment fraction among selected units.
- False-action fraction under exact null.
- Propensity range, clipping fraction, and cross-fitting diagnostics.
- Fit failures, warnings, runtime, and resource use.

Do not collapse all metrics into an arbitrary weighted score. Report the Pareto trade-offs and retain the current baseline as a paired comparator. A configuration with lower PEHE but materially worse policy harm/value must not be described as an unqualified improvement.

### Policy sign and value

The simulator defines `delta = p0 - p1`; positive `delta` means churn reduction. The learner effect convention is `tau = p1 - p0`; therefore estimated incremental value before treatment cost is `-tau * treatment_value`. Use the simulator's documented oracle net-value definition for evaluation. Verify sign and units in tests before using any policy metric for model selection.

## 5. Resampling and freeze

- Use grouped inner folds over development scenario cells; never split duplicated/correlated customer records across folds.
- For each fold, fit the learner on factual data generated for the training development scenarios; evaluate predictions on an independently seeded held-out development scenario draw.
- Reuse identical seed/covariate pairs for all candidate configurations (common random numbers) to reduce comparison noise.
- Repeat over independent simulator data seeds and model seeds. Keep data, assignment, outcome, hidden-confounder, and learner randomness explicitly recorded; do not conflate them.
- Select configurations using only the inner development scores. Freeze search space, candidate budget, scoring code, seeds, and selected configurations before validation.
- Refit each selected configuration on all development data.
- Assess the frozen tuned configurations once on the two validation mechanisms. This is a mechanism-generalization assessment, not a new tuning loop.
- Only after the acceptance criteria and Monte Carlo precision plan are frozen may the locked-test protocol be executed.

## 6. Comparison and reporting

For each learner report:
- baseline configuration and tuned configuration;
- all candidate configurations and fold/seed-level scores;
- paired baseline-minus-tuned differences with uncertainty;
- selected configuration stability across folds/seeds;
- estimation metrics and policy metrics side by side;
- failed trials, runtime, software versions, data and feature hashes;
- search-space version, random seeds, simulator version, and protocol hash.

No learner is selected for production by this benchmark. No real-customer causal effect or campaign ROI claim is permitted.

## 7. Research references

- Bach et al. (2024), *Hyperparameter Tuning for Causal Inference with Double Machine Learning: A Simulation Study*, PMLR 236:1065–1117. https://proceedings.mlr.press/v236/bach24a.html
- scikit-learn, *Nested versus non-nested cross-validation*. https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
- scikit-learn, *Tuning the hyper-parameters of an estimator*. https://scikit-learn.org/stable/modules/grid_search.html
- Google, *A scientific approach to improving model performance*. https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific
- *Avoiding common machine learning pitfalls*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11573893/

## 8. Open items before confirmatory evaluation

1. Approve explicit false-action and harmful-action tolerances; proposed values must not be silently treated as evidence-based.
2. Define a defensible DGP parameter grid/distribution and independent assignment/outcome seed axes.
3. Set primary policy capacity, minimum effect of interest, and Monte Carlo precision target.
4. Freeze the complete analysis protocol and its hash before any locked-test access.
