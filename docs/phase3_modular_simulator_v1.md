# Phase 3 modular causal simulator v1

## Purpose and evidence boundary

This simulator is a research component for generating controlled semi-synthetic causal problems. It is not a real-customer causal model and does not establish real campaign ROI. It complements rather than replaces the existing DGP v2.1 and scenario layer used by the historical Phase 3 pilot.

The API returns two distinct data objects:

- **Factual learner data:** pre-treatment covariates, treatment assignment A, and one observed binary outcome Y.
- **Evaluator-only oracle:** known assignment propensities, potential-outcome probabilities p0 and p1, true effects, hidden confounder U, and synthetic incremental net value.

Only the factual object may be passed to feature construction, fitting, tuning, or policy construction. Join the oracle only after predictions have been frozen for evaluation.

For churn-style outcomes, Y=1 means churn. The simulator defines delta=p0-p1, so positive delta means a reduction in churn; the conventional treatment effect E[Y(1)-Y(0)|X] is -delta.

## Supported mechanisms

### Assignment regimes

| Regime | Assignment mechanism | Intended diagnostic |
|---|---|---|
| randomized | Constant known Bernoulli propensity | Reference case with random assignment |
| observed_confounding | Propensity depends linearly on observed pre-treatment X | Whether adjustment recovers effects under measured confounding |
| nonlinear_observed_confounding | Nonlinear propensity score with an observed X interaction | Robustness to nonlinear measured confounding |
| latent_confounding | Hidden U affects assignment and baseline outcome; U is absent from factual features | Identification failure under unmeasured confounding |
| poor_overlap | Steep logistic assignment score with propensity bounded to [0.005, 0.995] | Sensitivity to extreme propensities and weak support |
| structural_nonoverlap | Deterministic assignment in feature space; propensity is 0 or 1 | Explicit positivity violation |

The poor-overlap regime is finite-sample weak support, not structural non-positivity. Structural non-overlap is a separate regime.

### Effect regimes

- exact_null
- constant_benefit
- smooth_heterogeneous
- mixed_benefit_harm
- sparse_benefit
- piecewise_benefit_harm
- nonlinear_interaction
- nonmonotone

Response-function details:

- smooth_heterogeneous and mixed_benefit_harm are both monotone tanh functions of the first standardized feature, with different slopes; they belong to the same functional family.
- sparse_benefit applies a positive effect only above a fixed standardized first-feature threshold.
- piecewise_benefit_harm has a beneficial low-feature region, a neutral middle region, and a harmful high-feature region.
- nonlinear_interaction applies a tanh function to the product of the first two standardized features.
- nonmonotone applies a sinusoidal function to the first standardized feature.

The baseline risk uses the first two standardized features. These deliberately simple functions are mechanism stress tests, not claims of realistic churn-response mechanisms.

## Usage

```python
import pandas as pd

from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    generate_causal_dataset,
)

covariates = pd.DataFrame({
    "tenure": [4, 12, 36, 60],
    "monthly_charges": [90.0, 75.0, 65.0, 55.0],
})

result = generate_causal_dataset(
    covariates,
    SimulatorConfig(
        assignment_regime="latent_confounding",
        effect_regime="mixed_benefit_harm",
        seed=123,
    ),
)

factual = result["factual"]  # learner-facing only
oracle = result["oracle"]    # evaluator-only; never fit on this
manifest = result["manifest"]
```

For a real identifier column, pass `id_column="customerID"`. IDs are returned as `unit_id` and are not model features.

## Frozen development calibration

The default generator path fits feature means/scales and assignment calibration on the frame passed to that call. That frame-local behavior remains for compatibility and is not suitable for cross-partition confirmatory evaluation.

Fit calibration once using development covariates only, then pass the same object to validation or locked-test generation:

```python
from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)

config = SimulatorConfig(
    assignment_regime="observed_confounding",
    effect_regime="sparse_benefit",
    seed=101,
)
calibration = fit_simulator_calibration(
    development_covariates,
    config,
    id_column="customerID",
)
validation_result = generate_causal_dataset(
    validation_covariates,
    config,
    id_column="customerID",
    calibration=calibration,
)
```

The calibration freezes feature names/order, development means/scales, and the assignment intercept. It contains no outcomes or oracle truth. The assignment regime, assignment rate, confounding strength, and overlap strength must match at generation time; the random seed may change for independent Monte Carlo replicates. The calibration source-feature hash and calibration seed are recorded in the manifest. For latent confounding, calibration uses a separate deterministic hidden-U stream and generation draws fresh hidden U values.

The calibration primitive does not itself create independent customer populations, lock outcomes, or implement the cross-family benchmark runner.


## Frozen development calibration

The default generator path fits feature means/scales and assignment calibration on the frame passed to that call. That frame-local behavior is retained for compatibility and is **not suitable for cross-partition confirmatory evaluation**.

Fit calibration once using development covariates only, then pass the same object to validation and locked-test generation:

```python
from ecomopti.phase3.research.simulator_v1 import (
    SimulatorConfig,
    fit_simulator_calibration,
    generate_causal_dataset,
)

config = SimulatorConfig(
    assignment_regime="observed_confounding",
    effect_regime="sparse_benefit",
    seed=101,
)

calibration = fit_simulator_calibration(
    development_covariates,
    config,
    id_column="customerID",
)

validation_result = generate_causal_dataset(
    validation_covariates,
    config,
    id_column="customerID",
    calibration=calibration,
)
```

The calibration freezes feature names/order, development means/scales, and the assignment intercept. It contains no outcomes or oracle truth. The assignment regime, assignment rate, confounding strength, and overlap strength must match at generation time; the random seed may change for independent Monte Carlo replicates. The calibration source-feature hash and calibration seed are recorded in the generated manifest. For latent confounding, the assignment intercept is calibrated using a separate deterministic hidden-confounder stream; generation draws fresh hidden confounders.

The calibration primitive does not itself create independent customer populations, lock outcomes, or implement the cross-family benchmark runner.

## Causal and statistical assumptions

1. A is both assignment and treatment receipt. There is no non-compliance or treatment-version model.
2. One static binary outcome is generated: Y is sampled from Bernoulli(p1) if A=1 and Bernoulli(p0) otherwise.
3. p0 and p1 are conditional outcome probabilities. The evaluator knows both, so it can compute expected effects and expected policy value without inventing a joint coupling between individual binary potential outcomes Y0 and Y1.
4. In latent_confounding, U affects the assignment propensity and p0. U is not present in factual learner features. The treatment contrast delta depends on X, not U, so the conditional effect target given X remains defined by the known delta function; identification from factual observational data is nevertheless confounded through the baseline outcome.
5. Economic value and treatment cost are synthetic configuration inputs.
6. Results are conditional on the supplied covariate population and the selected DGP.

## Current exclusions

- No non-compliance (offer Z versus receipt D).
- No delayed outcomes, censoring, survival estimands, repeated decisions, or interference.
- No feature measurement error or generated population model.
- No calibrated effect uncertainty or abstention policy.
- A mechanism-family registry is now defined in scenario_registry_v1.py, but the multi-family benchmark runner, seed-precision plan, and confirmatory acceptance thresholds are not yet implemented.
- No claim of real-world treatment-effect validity.

## Tests

Run:

```bash
pytest -q tests/test_phase3_simulator_v1.py
```

Tests cover assignment/effect regimes, factual/oracle separation, hidden-U behavior, randomized propensity, poor and structural overlap, reproducibility, input validation, and probability bounds.

## Next research steps

1. Validate the simulator and mechanism-family registry in full repository CI.
2. Implement a cross-family runner with development-only fitting, validation-only selection, the frozen calibration API, and one-time locked evaluation.
3. Add a precision-based independent seed plan and predeclared acceptance thresholds.
4. Add evaluator-only diagnostics for overlap, effective sample size, bias, policy value, regret, harmful actions, and uncertainty calibration.
5. Implement conservative abstention only after uncertainty estimates are calibrated.
6. Add non-compliance and temporal outcomes as separate, independently tested extensions.
7. Do not choose another learner based on this first simulator release.