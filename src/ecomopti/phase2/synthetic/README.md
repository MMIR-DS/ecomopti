# Phase 2 synthetic validation laboratory

This package is for predictive-model validation, not causal/uplift simulation.

## Generators

- Classification: known conditional churn probabilities, linear or nonlinear/interacting covariate effects, configurable intercept/class balance and latent noise.
- Survival: Weibull proportional-hazards and time-varying non-proportional-hazards scenarios, known event times, right censoring, and exact conditional survival probabilities at declared horizons.

Each dataset is split into disjoint stratified 70/15/15 train/validation/test partitions. Each manifest records generator version, scenario, seed, parameters, feature/truth columns, split sizes/rates, source revision when supplied by CI, and SHA-256 checksums.

## Run

Generate the datasets:

```bash
python -m ecomopti.phase2.synthetic.build --n 5000 --seed 42
```

Evaluate predeclared classifiers and survival models against known truth:

```bash
python -m ecomopti.phase2.synthetic.evaluate
```

Outputs are written beneath artifacts/phase2/synthetic/ by default:

- classification/{train,val,test}.csv and manifest;
- survival_ph/{train,val,test}.csv and manifest;
- survival_non_ph/{train,val,test}.csv and manifest;
- evaluation/evaluation.json with held-out known-truth recovery metrics.

The classification evaluator selects between Logistic Regression and HistGradientBoosting on validation PR-AUC, then reports test metrics and error against the exact conditional churn probability. The survival evaluator compares Cox PH and Random Survival Forest on PH and non-PH scenarios using per-row error against exact conditional survival probabilities at declared horizons.

## Evidence boundary

Synthetic truth validates code and model behavior under the declared DGP only. It does not show that Telco customers follow the synthetic process and does not provide causal treatment effects to Phase 4. Phase 3's causal/uplift DGP remains a separate laboratory.
