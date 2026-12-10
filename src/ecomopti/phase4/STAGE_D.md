# Stage D — Synthetic Economic Optimization Contract

## Status and scope

This is a bounded Stage D implementation on the isolated branch
feature/stage-d-economic-optimizer, based on the unchanged main
commit 91cb05ece6d675d3013f1aa60e0876a3ad62cdbd.

The implementation is a research/portfolio demonstration. It does not
authorize merging, deployment, network exposure, or a business-facing
retention decision. It does not consume Phase 2 predicted_clv.

## Six-month synthetic economics

For customer i:

- p0_i: baseline churn probability over the six-month synthetic horizon.
- estimated_delta_p_i: estimated absolute churn-probability reduction.
  Positive is beneficial; negative is harmful.
- M_i: synthetic six-month contribution value at risk.
- C_i: synthetic intervention cost.

The objective is:

    expected_net_value_i = estimated_delta_p_i * M_i - C_i

When a contribution-at-risk field is not supplied, the illustrative proxy is:

    M_i = MonthlyCharges_i * 6 * margin_rate

The margin rate is an assumption, not a measured company margin. The model
does not represent the exact churn month, discounting, tax, or service-level
variable costs. All outputs are synthetic value units, not USD, actual
revenue, contribution margin, profit, or ROI.

## Input contract

build_economic_candidates requires:

| Field | Meaning |
| --- | --- |
| customerID | Unique, non-null customer identifier |
| baseline_churn_probability | Six-month synthetic untreated churn probability, strictly between 0 and 1 |
| estimated_absolute_churn_reduction | Signed estimated p0-p1; no clipping |
| treatment_cost | Non-negative synthetic intervention cost |
| contribution_at_risk | Optional direct synthetic contribution value at risk |
| MonthlyCharges | Required only when contribution_at_risk is not supplied |
| true_absolute_churn_reduction | Optional simulator truth, evaluation only; never used to form predicted value |

The implied treated probability p1=p0-estimated_delta_p must remain strictly
between zero and one. Invalid values fail closed instead of being clipped.
Customer IDs are validated before any selection.

## Optimization

The binary knapsack formulation is:

    maximize sum(expected_net_value_i * x_i), x_i in {0,1}
    subject to sum(C_i * x_i) <= budget
               sum(x_i) <= max_customers, when configured

- Negative and zero expected-value customers remain in the candidate table;
  the objective naturally permits no action.
- There are no mandatory minimum-per-segment constraints.
- The ILP uses the complete supplied candidate population. It does not silently
  truncate candidates or fall back to a heuristic.
- The ILP reports the actual PuLP/CBC problem status and whether optimality
  was proven. A timeout is not reported as an optimum.
- The greedy value-per-cost method is explicitly a heuristic and never claims
  global optimality.
- The risk-priority comparator ranks p0*M/C and does not use treatment
  response. It is a comparator, not an assertion that risk targeting is
  economically beneficial.

## Use

~~~python
from ecomopti.phase4.economic_optimizer import (
    build_economic_candidates,
    greedy_optimizer,
    ilp_optimizer,
    risk_priority_optimizer,
    compare_policy_benchmarks,
)

candidates = build_economic_candidates(
    customer_frame,
    margin_rate=0.30,  # illustrative assumption only
    horizon_months=6,
)

selected, metrics = ilp_optimizer(
    candidates,
    budget=2500.0,      # synthetic value units
    max_customers=500,
)
~~~

Install src/ecomopti/phase4/requirements.txt to use the PuLP/CBC ILP
solver. The greedy and risk-priority functions do not require PuLP.

For a simulator fixture containing true_absolute_churn_reduction, compare
risk-priority, 1,000+ repeated random feasible allocations, and the oracle:

~~~python
benchmark = compare_policy_benchmarks(
    candidates,
    budget=2500.0,
    max_customers=500,
    random_draws=1000,
    seed=2026,
)
~~~

The oracle uses simulator truth only for evaluation and is labelled a proven
upper bound only when CBC reports optimality. The random interval is the
2.5th–97.5th percentile of the simulated random-allocation distribution, not
a confidence interval for a population parameter. The risk-only comparator
uses baseline risk exposure per treatment cost; ties are resolved without
using treatment-response estimates.

## Current integration boundary

The existing Phase 4 loader and reporting path remain unchanged in this
bounded implementation. The new optimizer is a separately testable core;
it is not yet wired to the legacy API, dashboard, or Phase 1–3 artifact
pipeline.

Stage C v2's central-economics policy gate was NO-GO. Stage C v4 later passed
its own frozen synthetic confirmation protocol, but that result does not by
itself supply a validated customer-ID-keyed prediction artifact for this
optimizer. Therefore no uplift model is automatically connected here.
A future integration must identify the exact approved model artifact, validate
customer-ID lineage, and pass a predeclared policy-value gate on validation
before any locked-test confirmation. Oracle truth is evaluation-only.

## Verification

Run:

~~~bash
PYTHONPATH=src python -m pytest -q tests/test_phase4_economic_optimizer.py
~~~

The tests cover the economic formula, sign preservation, truth isolation,
input validation, customer caps, budgets, risk-only independence including tie
handling, no-action, reproducible random allocation, oracle upper-bound logic,
and exact ILP agreement with exhaustive enumeration on a small instance.

This is not production approval. API authentication, job lifecycle,
dashboard data integrity, packaging, and deployment remain separate stages.
