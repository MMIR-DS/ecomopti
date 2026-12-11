# Phase 2 synthetic validation laboratory

This package is reserved for **predictive-model validation**, not causal/uplift simulation.

## Planned modules

- `classification.py`: reproducible classification DGP with known probability, binary outcome, nonlinear effects/interactions, configurable imbalance/noise, and optional distribution shift.
- `survival.py`: Weibull PH and non-PH survival DGPs with event time, censoring time, observed time, event indicator, and exact survival truth at declared horizons.
- `schemas.py`: typed configuration, output schema, and manifest validation.
- `build.py`: deterministic CLI/orchestration for named scenarios and seeds.

## Required metadata

Every generated artifact must record:

- schema and generator version;
- scenario ID and DGP family;
- seed and all DGP parameters;
- sample size, feature names/types, and split assignment;
- exact target estimand and time horizon (where applicable);
- event/censoring mechanism for survival data;
- source commit and artifact checksum.

## Acceptance criteria

- Fixed configuration/seed produces byte-stable logical outputs.
- Probabilities are finite and in [0, 1].
- Classification labels follow the declared Bernoulli mechanism.
- Survival event/observed times and censoring indicators are internally consistent.
- Exact survival truth is available at every evaluation horizon.
- Train/validation/test rows are disjoint.
- Tests verify known-truth recovery on simple parameter settings.

Synthetic performance validates code and methods under the specified DGP only. It does not validate transfer to the Telco population.

Implementation is intentionally not included in this scaffold.
