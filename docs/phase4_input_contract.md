# Phase 4 synthetic input contract

Phase 4 no longer consumes legacy positional Phase 3 `.npy` uplift arrays, reconstructs baseline churn independently, or treats Phase 2 `CLV_6_proxy` as contribution margin.

The only supported Phase 4 input is an explicit CSV of known synthetic six-month truth, joined to the Phase 1 split by `customerID`.

## Required columns

| Field | Meaning |
|---|---|
| `customerID` | Unique customer key; exact one-to-one coverage with the selected Phase 1 split is required |
| `base_churn_probability` | Synthetic six-month (p_0), without intervention |
| `treated_churn_probability` | Synthetic six-month (p_1), with intervention |
| `treatment_cost` | Nonnegative synthetic intervention cost |
| `artifact_type` | Constant `synthetic_six_month_p0_p1` |
| `estimand` | Constant `six_month_churn_probability` |
| `horizon_months` | Constant integer `6` |
| `split` | Constant selected split: `train`, `val`, or `test` |
| `source_commit` | Non-empty source commit identifier, constant across the artifact |
| `truth_status` | Constant `known_synthetic_truth`; model predictions are not accepted as oracle truth |

The Phase 1 split must contain `customerID` and `MonthlyCharges`. Missing, duplicate, unexpected, stale, or incomplete customer IDs cause a hard failure. Row order is not used for alignment.

## Equations

- (Delta p = p_0 - p_1), with positive values indicating reduced churn.
- (M = MonthlyCharges \times 6 \times margin_rate).
- Gross expected retained contribution (= Delta p \times M).
- Expected net value (= gross - treatment_cost).

The margin rate is an explicit CLI input and must be between zero and one. It is a synthetic assumption. Costs are subtracted exactly once. Signed effects are preserved. The output report records the declared source commit and SHA-256 of the exact input CSV.

## Run

After Phase 1 has produced the selected split and a correctly keyed synthetic truth CSV exists:

```bash
PYTHONPATH=src python -m ecomopti.phase4.build \
  --split val \
  --predictions-artifact path/to/known_synthetic_truth_val.csv \
  --margin-rate 0.25 \
  --budget 7500
```

Optional capacity: `--max-customers N`.

By default, CLI outputs are saved under `data/phase4/` and `reports/phase4/`. The CLI also accepts `--selection-dir` and `--report-dir`; the API always supplies UUID-scoped per-job directories to isolate concurrent processes and manual CLI runs. The Phase 4 CLI writes local diagnostic selection CSVs keyed by the public dataset's `customerID`, alongside the aggregate JSON report. These files are synthetic evaluation artifacts only; they are not CRM exports or valid customer-targeting instructions. The API and dashboard expose aggregate metrics only. The report records the risk-only baseline, greedy approximation, exact ILP oracle upper-bound diagnostic, and repeated budget-feasible random baseline. This Phase 4 comparator enforces budget and capacity; it is distinct from the Phase 3 capacity-only `random_capacity_limited` comparator. The ILP is labeled optimal only when both the PuLP problem status is `Optimal` and the separate solution status is `LpSolutionOptimal`; a feasible incumbent without proof fails closed. The solver requests a zero relative MIP gap. Missing solver or unproven status fails rather than silently falling back.

## Scientific boundary

The current Phase 3 S-Learner/LCB campaign policy remains NO-GO. The required input is known synthetic truth for engineering validation, not a Phase 3 model prediction. The oracle is an upper-bound diagnostic, not a deployable policy. Every result is marked `decision_grade: false` and uses `synthetic_value_unit`, not USD, realized revenue, contribution margin, profit, CLV, or ROI.

There is deliberately no automatic CRM export or real campaign recommendation. A future uplift challenger requires a separately approved and scientifically validated Phase 3 prediction artifact contract.
