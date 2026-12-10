# Phase 3 DGP v3 — RCA remediation

DGP v3 is an isolated, versioned validation path. It does not rewrite v2 outputs or change the Phase 4 boundary.

## Run

```bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase3.benchmark_v3 --seeds 30 --bootstrap-replicates 500 --random-draws 1000 --economic-scenario reference_infeasible
```

Repeat with `low_cost_sensitivity` and `higher_margin_sensitivity`. These are deliberately synthetic sensitivity cases, not estimates of actual customer contribution margin or intervention cost.

## Corrective changes

1. Separate `random_seed` (assignment/outcome randomness) from `dgp_seed` (response-function parameter variation). Thirty DGP seeds now vary the underlying response coefficients and amplitude, rather than repeatedly reusing identical truth vectors.
2. Preserve the Phase 1 customer covariate rows. DGP-seed intervals therefore quantify response-function uncertainty conditional on this fixed source sample; they do not establish new-population generalization.
3. Define absolute churn reduction as `p0 - p1`, and expected incremental net value as `(p0 - p1) * value_at_risk - treatment_cost`.
4. Replace the invalid `true_p0`-as-treatment-benefit comparator. The risk-priority diagnostic uses known synthetic `p0 * value_at_risk` as an oracle ranking score, not as a treatment-effect estimate or deployable model. Selected customers are evaluated using true synthetic incremental net value.
5. Add a repeated fixed-capacity random-targeting diagnostic (1,000 draws per seed/split by default). Absolute policy value remains compared with no action.
5. Compare a predeclared HistGradientBoosting S-Learner with a regularized interaction-logistic S-Learner. Select the candidate on validation policy net value only; score the locked test split only for the selected candidate.
6. Report top-decile predicted-versus-true CATE calibration, CATE RMSE, absolute policy net value versus no action, and relative net value versus risk priority.
7. Bootstrap training and evaluation customers separately, refit the selected model in every replicate, and report both absolute net value and the relative comparator difference.

Seed-level intervals jointly reflect response-function parameter variation and assignment/outcome randomness, conditional on the fixed Phase 1 source rows. The 500-replicate customer bootstrap is conditional on one fixed DGP seed. The risk-priority baseline uses known synthetic baseline-risk truth and is an oracle diagnostic, not a deployable risk model.

## Economic scenarios

- `reference_infeasible`: 30% synthetic contribution margin and 10-unit intervention cost. This is a negative-control scenario; given the DGP's bounded effect amplitude and the source charge range, it is constructed so no customer can be profitable.
- `low_cost_sensitivity`: 30% margin and 0.50-unit intervention cost.
- `higher_margin_sensitivity`: 50% margin and 0.50-unit intervention cost.

No sensitivity scenario is evidence of real-world profitability. A future business case requires observed contribution margin, treatment cost, retention horizon, and an independently justified value model.

## Decision gate

A GO requires, on both validation and locked test:

- the lower 95% seed-level confidence bound for absolute policy net value versus no action to be positive;
- the lower 95% seed-level confidence bound for improvement over risk-priority to be positive;
- the lower 95% customer-bootstrap bound for absolute net value to be positive; and
- the lower 95% customer-bootstrap bound for improvement over risk-priority to be positive.

The gate is intentionally fail-closed. CATE calibration remains a reported diagnostic and must be reviewed before any decision-use claim. Even a passing synthetic benchmark does not authorize Phase 4 or establish real campaign impact, revenue, ROI, or generalization to a new customer population.