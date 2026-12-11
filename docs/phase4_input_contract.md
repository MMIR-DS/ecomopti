# Phase 4 synthetic input contract

Phase 4 supports two deliberately separate input paths:

1. **Known synthetic truth** — the original benchmark/oracle path. This contract remains unchanged.
2. **Estimated Phase 3 effect + known synthetic baseline** — a separately labelled Version A engineering experiment. It does not turn the Phase 3 model into a decision-grade policy.

Legacy positional Phase 3 `.npy` uplift arrays remain unsupported. Phase 2 `CLV_6_proxy` is not treated as contribution margin.

## A. Known synthetic truth (existing benchmark)

The original Phase 4 input is an explicit CSV of known synthetic six-month truth, joined to the Phase 1 split by `customerID`.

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

### Existing equations

- `delta_p = p0 - p1`, with positive values indicating reduced churn.
- `M = MonthlyCharges * 6 * margin_rate`.
- Gross expected retained contribution = `delta_p * M`.
- Expected net value = `gross - treatment_cost`.

The margin rate is an explicit input and must be between zero and one. It is a synthetic assumption. Costs are subtracted exactly once. Signed effects are preserved.

### Existing run

```bash
PYTHONPATH=src python -m ecomopti.phase4.build \
  --split val \
  --predictions-artifact path/to/known_synthetic_truth_val.csv \
  --margin-rate 0.25 \
  --budget 7500
```

The report's ILP result remains the synthetic-truth oracle upper-bound diagnostic only for this input type.

## B. Version A: estimated treatment effect + known synthetic baseline

This is a separate adapter and execution path. It combines:

- Known simulator baseline churn probability `p0`.
- Phase 3 estimated treatment effect `tau_hat = E[Y(1)-Y(0)|X]`.
- Simulated intervention cost.

With `Y=1` denoting churn, negative `tau_hat` is beneficial. The adapter calculates:

```text
p1_hat = p0_known_synthetic + tau_hat
delta_p_hat = p0_known_synthetic - p1_hat = -tau_hat
```

The adapter rejects probabilities outside [0, 1]; it never silently clips them. It validates unique customer IDs, finite effects/costs, the six-month estimand, split, model metadata, and source provenance. It does not export `true_p1` or true CATE into the Phase 4 artifact.

### Version A artifact fields

| Field | Meaning |
|---|---|
| `customerID` | Exact customer key |
| `base_churn_probability` | Known synthetic six-month p0 |
| `treated_churn_probability` | Estimated p1 = known p0 + estimated tau |
| `estimated_tau` | Phase 3 estimate, E[Y(1)-Y(0)|X] |
| `treatment_cost` | Synthetic intervention cost |
| `artifact_type` | `estimated_tau_with_known_synthetic_p0` |
| `estimand` | `six_month_churn_probability` |
| `horizon_months` | 6 |
| `split` | train, val, or test |
| `source_commit` | Source commit identifier |
| `model_name`, `model_version` | Estimator provenance |
| `evidence_status` | `estimated_effect_known_synthetic_baseline` |

### Python entry point

```python
from ecomopti.phase3.portfolio import run_phase3_to_phase4

result = run_phase3_to_phase4(
    base_splits=base_splits,
    feature_names=feature_names,
    output_dir="reports/phase3_phase4",
    source_commit="<source-commit>",
    scenario="smooth_heterogeneous",
    learner_name="t",
    budget=7500.0,
    margin_rate=0.25,
)
```

The supplied `base_splits` must be the same Phase 1 customer splits used by the repository; Phase 1's validation split must exist under `data/splits/val.csv`. The example budget and margin rate are illustrative assumptions and must be chosen explicitly for an experiment.

### Interpretation of optimization

The estimated-input ILP is labelled `estimated_input_ilp_optimum`. It is the exact optimum **conditional on the estimated values supplied**. It is not an oracle, true upper bound, or evidence of real-world optimality. The known-truth Phase 4 path retains its separate `oracle_upper_bound` label.

Version A's report explicitly records that baseline p0 is known simulator truth while the treatment effect is estimated. All economic values remain `synthetic_value_unit`, not USD, observed revenue, contribution margin, profit, CLV, or ROI. Every result remains `decision_grade: false`.

## Scientific and operational boundary

- Phase 3 estimates are not approved for real-customer targeting or campaign execution.
- Synthetic treatment assignment and outcomes do not establish causal identification in real customer data.
- The exact optimizer cannot correct inaccurate treatment-effect estimates.
- No CRM export, campaign execution, or real-customer recommendation is introduced.
- Version B (both potential outcomes estimated) is a separate future enhancement and is not part of Version A.
