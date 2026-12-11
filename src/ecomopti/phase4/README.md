# Phase 4 — Synthetic Economic Optimization

**Status: GO for an engineering simulation; NO-GO for real campaign decisions.**

Phase 4 has two deliberately separate engineering-simulation paths:

1. The original CLI and known-truth benchmark require an explicit artifact of known synthetic six-month churn probabilities with and without intervention. They do not consume legacy positional Phase 3 uplift arrays.
2. The separate Version A adapter accepts a Phase 3 estimated treatment effect plus known synthetic baseline risk and creates a validated estimated-input artifact. This is not a change to the original CLI contract and is not decision-grade.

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
- **Known-truth ILP oracle upper bound:** solves the binary knapsack formulation using known synthetic truth; it is labelled optimal only when the solver reports `Optimal`.
- **Version A estimated-input ILP:** solves the binary knapsack formulation using Phase 3 estimated effects and known synthetic baseline risk. Its label is `estimated_input_ilp_optimum`; it is exact conditional on the supplied estimates, not an oracle or true upper bound.

Only the known-truth path has a synthetic-truth oracle. Neither optimization path is a deployable strategy.

## Version A — Phase 3 estimated effects + known synthetic baseline

This separate workflow is available from the repository root after Phase 1 splits exist:

```bash
PYTHONPATH=src python scripts/run_phase3_phase4_integration.py \
  --scenario smooth_heterogeneous \
  --learner t \
  --budget 2500 \
  --margin-rate 0.25
```

The adapter combines known synthetic baseline probability `p0` with Phase 3's estimated treatment effect `tau_hat = E[Y(1)-Y(0)|X]` and computes `p1_hat = p0 + tau_hat`. Negative effects reduce churn. Invalid probabilities are rejected; they are never silently clipped.

The estimated-input ILP is exact conditional on the estimates, not an oracle. The workflow evaluates its allocation separately against known synthetic truth after optimization; truth is not passed to the Phase 4 optimizer. It writes an estimated artifact, Phase 4 report, and integration report under `reports/phase3/phase4_integration/`.

This mixed-evidence experiment remains synthetic, `decision_grade: false`, and NO-GO for real-customer targeting. It is not part of the Phase 5 API or Phase 6 dashboard. Version B (both potential outcomes estimated) remains out of scope.

## Outputs and limitations

The CLI writes a JSON report and local diagnostic selection CSVs keyed by the public dataset's `customerID`. Optional `--report-dir` and `--selection-dir` arguments isolate outputs; the API uses unique job-scoped directories to avoid shared-path races. These are synthetic evaluation artifacts, not CRM exports or valid targeting instructions. The API and dashboard expose aggregate metrics only.

Every result is marked `decision_grade: false`, `phase3_policy_status: NO_GO`, and uses `synthetic_value_unit`. These values are not currency, realized revenue, profit, observed contribution margin, CLV, or ROI.

See [the input contract](../../../docs/phase4_input_contract.md) for the required schema, equations, provenance checks, and scientific boundary.

## Historical note

The previous Phase 4 README documented an older uplift × CLV optimizer, CRM exports, automatic solver fallback, and CLI options that are no longer supported. This README supersedes those instructions.