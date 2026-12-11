# Phase 4 — Synthetic Economic Optimization

**Status: GO for an engineering simulation; NO-GO for real campaign decisions.**

Phase 4 is an isolated, contract-first simulation. It does not consume legacy Phase 3 uplift arrays or model predictions. It requires an explicit artifact of known synthetic six-month churn probabilities with and without intervention.

## Prerequisites

1. Install the root requirements.
2. Generate Phase 1 splits.
3. Build the clearly synthetic local demo artifact, or prepare another CSV that satisfies [the Phase 4 input contract](../../../docs/phase4_input_contract.md).

The repository includes a deterministic **synthetic example builder** for the validation split. It is not a causal model, not observed intervention data, and not suitable for customer targeting.

The artifact must contain exact customer-ID coverage for the selected split, synthetic baseline and treated churn probabilities, treatment costs, and required provenance metadata.

## Run

From the repository root:

```bash
PYTHONPATH=src python -m ecomopti.phase1.pipeline
python scripts/build_phase4_synthetic_example.py

PYTHONPATH=src python -m ecomopti.phase4.build \
  --split val \
  --predictions-artifact artifacts/phase4/known_synthetic_truth_val.csv \
  --margin-rate 0.25 \
  --budget 2500
```

Optional customer cap: `--max-customers 250`.

The margin rate, treatment costs, and probabilities are synthetic assumptions. Example values are illustrative, not business estimates. The CLI rejects legacy model, sweep, and scenario flags rather than silently ignoring them.

## Economic definition

- Absolute churn reduction: `p0 - p1`.
- Synthetic contribution at risk: `MonthlyCharges × 6 × margin_rate`.
- Gross expected retained contribution: `(p0 - p1) × contribution at risk`.
- Expected net value: `gross expected retained contribution - treatment cost`.

Signed effects are preserved and costs are subtracted once.

## Comparators

- **Risk-only baseline:** prioritizes baseline churn risk under the budget constraint.
- **Greedy approximation:** deterministic positive-net-value selection.
- **Random feasible baseline:** repeated random allocations satisfying constraints.
- **ILP oracle upper bound:** solves the binary knapsack formulation; it is labeled optimal only when the solver reports `Optimal`.

The oracle uses known synthetic truth. It is an upper-bound diagnostic, not a deployable strategy.

## Outputs and limitations

The CLI writes a JSON report and local diagnostic selection CSVs keyed by the public dataset's `customerID`. Optional `--report-dir` and `--selection-dir` arguments isolate outputs; the API uses unique job-scoped directories to avoid shared-path races. These are synthetic evaluation artifacts, not CRM exports or valid targeting instructions. The API and dashboard expose aggregate metrics only.

Every result is marked `decision_grade: false`, `phase3_policy_status: NO_GO`, and uses `synthetic_value_unit`. These values are not currency, realized revenue, profit, observed contribution margin, CLV, or ROI.

See [the input contract](../../../docs/phase4_input_contract.md) for the required schema, equations, provenance checks, and scientific boundary.

## Historical note

The previous Phase 4 README documented an older uplift × CLV optimizer, CRM exports, automatic solver fallback, and CLI options that are no longer supported. This README supersedes those instructions.