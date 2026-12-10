# Stage C — DGP v2 validation protocol

This implementation is isolated from the historical Phase 3 artifacts. It does not overwrite v1 data, models, or metrics.

## Data contract

- Source covariates and customer IDs come from the Phase 1 train/validation/test splits.
- Historical churn label `E` is used only in the training partition to fit a logistic risk-ranking model. Training risk scores are out-of-fold; validation/test scores come from the train-fitted model.
- The synthetic six-month baseline churn probability is calibrated to a train mean of 18% by default, using a bounded monotone map with support (5%, 35%). The 12% and 24% sensitivity cases are explicit parameters. The bounds ensure the predeclared ±3.5 percentage-point absolute treatment effect can produce valid potential-outcome probabilities without clipping.
- Treatment is sampled independently as Bernoulli with a covariate-dependent propensity bounded by construction to (0.10, 0.60), targeting a 35% train assignment rate.
- The conditional absolute effect is deterministic given pre-treatment covariates: `true_delta_p = p0 - p1 = 0.035 * tanh(response_score - threshold)`. Both beneficial and harmful regions are retained.
- Observed six-month churn `Y` is sampled from Bernoulli(`p1`) for treated customers and Bernoulli(`p0`) otherwise.
- `true_effect_y1_minus_y0 = p1 - p0 = -true_delta_p`. EconML-style churn CATE is negative when treatment is beneficial; the policy adapter negates it.
- Truth, treatment, outcome, historical labels, identifiers, and synthetic economics are never model features. Prediction and evaluation rows retain `customerID`.

## Synthetic economic comparison

`synthetic_value_at_risk = MonthlyCharges * 6 * 0.30`; treatment cost is 5 synthetic value units. These are assumptions, not real currency, observed margin, CLV, ROI, or campaign impact. Policies share the same 20% maximum customer cap and cost assumptions. The cap is not a quota: policies may select fewer customers or none, and no candidate with negative expected net value may be selected. Random allocations with negative aggregate value are rejected in favor of no action.

## Validation

Run:
```bash
python -m ecomopti.phase3.benchmark_v2 --seeds 30 --bootstrap-replicates 500 --random-draws 1000
```

The primary 30-seed paired policy gate requires the lower 95% Student-t confidence bound of S-Learner minus risk-only expected net value to exceed zero on both validation and locked test. A separate absolute-economics gate also requires the lower 95% confidence bound of the uplift policy's true expected net value to exceed the no-action baseline (zero) on both splits; relative superiority to a loss-making risk-only policy is not sufficient. A 500-replicate split-stratified customer bootstrap with model refitting and a 95% percentile interval is a second required gate. DR-Learner is a challenger; no fixed ensemble is promoted. The test split is not used for model or hyperparameter selection.

A passing synthetic benchmark is not evidence of real campaign efficacy or production readiness.
