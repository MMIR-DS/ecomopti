# Phase 3 mechanism-family registry v1

## Status and purpose

This is a predeclared structural protocol, not a confirmatory benchmark and not a learner-selection result. It fixes which causal mechanism families belong to development, validation, and locked-test partitions before model comparison. The registry is immutable metadata; it does not itself train or evaluate a model.

The split is by causal mechanism family, not by customer-row split:

- Development: mechanism families available for model fitting and engineering.
- Validation: entirely different assignment and response families, available for model/policy selection.
- Locked test: entirely different assignment and response families, not to be inspected until the analysis protocol is frozen.

The locked-test scenarios are named in source code. “Locked” therefore means governed against outcome inspection and adaptive decisions, not secret or cryptographically inaccessible. A future runner must record protocol hashes and enforce the no-feedback workflow.

## Registry contents

The registry contains 12 combinations: 6 development, 2 validation, and 4 locked-test scenarios.

| Partition | Assignment mechanism families | Response mechanism families | Use |
|---|---|---|---|
| Development | Randomized; observed confounding | Exact null; constant benefit; monotone smooth heterogeneity | Fit and develop |
| Validation | Poor overlap; nonlinear observed confounding | Sparse benefit; piecewise benefit/harm | Select models/policies only |
| Locked test | Latent confounding; structural non-overlap | Feature interaction; non-monotone response | One-time final stress test |

The family identifiers are intentionally disjoint across all three partitions. The legacy smooth_heterogeneous and mixed_benefit_harm regimes are both monotone tanh functions of the first standardized feature; they are one functional family, not independent forms of novelty. The new response forms are:

- sparse_benefit: positive effect only above a fixed standardized-feature threshold.
- piecewise_benefit_harm: benefit below a lower threshold, no effect in the middle, and harm above an upper threshold.
- nonlinear_interaction: response depends on the product of the first two standardized features.
- nonmonotone: response follows a sinusoidal feature function.

These are controlled mathematical stress mechanisms, not asserted models of actual customer behavior.

## Assignment and response family separation

Assignment families are mapped as follows:

- randomized → randomized assignment.
- observed_confounding → linear observed covariate-dependent assignment.
- nonlinear_observed_confounding → nonlinear observed assignment with an interaction term.
- poor_overlap → weak-overlap logistic assignment.
- latent_confounding → hidden-confounder assignment and baseline risk.
- structural_nonoverlap → deterministic assignment with positivity failure.

Response families are mapped as follows:

- exact_null → null response.
- constant_benefit → constant response.
- smooth_heterogeneous and mixed_benefit_harm → monotone tanh response family.
- sparse_benefit → sparse positive threshold response.
- piecewise_benefit_harm → piecewise threshold response with benefit, neutral, and harm regions.
- nonlinear_interaction → feature-interaction response.
- nonmonotone → sinusoidal non-monotone response.

The registry validation function fails if an assignment or response family appears in more than one partition. It also rejects unsupported simulator regimes and duplicate scenario IDs.

## Evaluation protocol requirements

The next benchmark runner must implement the following order:

1. Fit candidate learners using only factual data generated from development mechanism families. Oracle truth must be physically separated from learner inputs.
2. Use validation-family data only for predeclared model/policy selection and threshold calibration.
3. Freeze feature contracts, estimator configurations, tuning spaces, policy rules, cost assumptions, metrics, acceptance thresholds, seed plan, and code/protocol hashes.
4. Generate locked-test outcomes only after the freeze. Do not revise models, thresholds, or policies in response to locked results.
5. Evaluate locked-test estimates against evaluator-only truth after all predictions and decisions are serialized and hashed.
6. Report each mechanism family separately as well as aggregate results; never allow a favorable aggregate to conceal failure on null, overlap, confounding, or harm stress cases.

The registry intentionally does not prescribe a final seed count. A precision-based Monte Carlo design is still required, with independent axes for response-parameter draws, assignment/outcome draws, and model algorithm seeds. The count must be justified from pilot variance and confidence-interval width, not chosen to make results favorable.

## Primary scientific diagnostics to predeclare

At minimum, the later protocol must specify:

- Effect estimation: ATE error, CATE RMSE/PEHE, bias, and ranking correlation where defined.
- Policy: value against no-action, regret against the oracle policy, harmful-treatment fraction, false-action fraction under exact null, capacity and budget feasibility.
- Identification: true propensity distribution, overlap/positivity diagnostics, effective sample size, and explicit non-identifiability labels.
- Robustness: performance by assignment family, response family, covariate population, and seed axis.
- Uncertainty: interval coverage and width, calibration, and abstention behavior; these are not implemented by this registry.

Structural non-overlap and latent confounding are identification stress tests. A learner must not be credited with recovering a causal effect where the observed data do not identify it without additional assumptions. Such cases should be reported as assumption-violating or non-identifiable, not simply ranked by prediction error.

## Important limitations and evidence boundary

- The simulator uses one static binary outcome; no offer-versus-receipt non-compliance, censoring, delayed outcomes, repeated treatment, interference, or survival process is modeled.
- Economic values are synthetic inputs. No campaign ROI or actual contribution-margin claim is supported.
- The simulator exposes fit_simulator_calibration so the runner can fit scaling and assignment offsets on development covariates and apply them unchanged to validation and locked-test generation. The default frame-local generator path remains available for compatibility but must not be used for cross-partition confirmatory evaluation.
- The existing Telco covariate rows are a fixed empirical covariate sample. Reusing them across scenarios does not create independent customer populations or establish population generalization.
- The historical Phase 1 test split is contaminated by previous exploratory use and must not be reused as a confirmatory holdout. A new covariate sample or a strictly conditional synthetic-population claim is required.
- This registry does not make the existing Phase 3 pilot confirmatory. The previous NO-GO for real-customer targeting remains unchanged.

## Files and tests

- Registry: src/ecomopti/phase3/research/scenario_registry_v1.py
- Simulator: src/ecomopti/phase3/research/simulator_v1.py
- Tests: tests/test_phase3_scenario_registry_v1.py

Run:

    PYTHONPATH=src pytest -q tests/test_phase3_simulator_v1.py tests/test_phase3_scenario_registry_v1.py
