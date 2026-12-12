# Phase 3 exploratory benchmark runner

The research-only benchmark runner compares the fixed S/T/X/R/DR meta-learner suite against no-action, random-feasible, risk-only, CATE-ranked, and oracle-upper-bound policies.

## Example

The Phase 1 split frames are the original historical source data. In particular, the train frame supplied as historical_train must retain historical churn label E.

~~~python
from ecomopti.phase3.research.dgp_v2 import generate_v2_splits
from ecomopti.phase3.research.scenarios import generate_scenario_splits
from ecomopti.phase3.research.benchmark import run_meta_learner_benchmark

base = generate_v2_splits(phase1_splits, "artifacts/phase3/v2/base", seed=20261210)
scenario = generate_scenario_splits(
    base["splits"], "artifacts/phase3/scenarios/exact-null",
    scenario="exact_null", random_seed=20261211,
)
evaluation_splits = {
    name: scenario["splits"][name] for name in ("train", "val")
}
report = run_meta_learner_benchmark(
    evaluation_splits,
    historical_train=phase1_splits["train"],
    feature_names=scenario["manifest"]["source_feature_names"],
    capacity_fractions=(0.05, 0.10, 0.20),
    random_seed=20261211,
    output_path="reports/phase3/exact-null/benchmark.json",
    scenario_manifest=scenario["manifest"],
)
~~~

For DGP v3, pass the splits returned by generate_v3_splits into the scenario generator in the same way. Keep the original Phase 1 training frame (including E) as historical_train.

## Guardrails

- The risk-only comparator is a separate HistGradientBoostingClassifier fitted on historical_train.E and pre-treatment features only. It does not use true_p0.
- S/T/X/R/DR learners are fitted only on the scenario train split's X, A, and Y.
- IDs, treatment, observed outcomes, historical labels, potential-outcome truth, and synthetic economics are forbidden CATE features.
- The capacity grid is a required explicit argument. The runner does not silently select a favorable capacity.
- The runner accepts only train and validation frames and reports validation diagnostics for the predeclared fixed learner suite. The contaminated test split is not passed to the benchmark function. It performs no hyperparameter tuning, model selection, threshold selection, or acceptance-gate decision.
- CATE policy ranking uses (-tau_hat) * synthetic_value_at_risk - synthetic_treatment_cost. A CATE policy treats only customers with positive estimated net value, subject to the stated capacity.
- Random-capacity-limited policy results average over the predeclared number of random draws; they are not treatment-budget-constrained. The same random draws are used across learners for fair comparison.
- Oracle policy is a known-truth upper bound for simulation diagnosis only.
- Exact-null reports the fraction of customers selected by the CATE policy as a false-action diagnostic.
- Effect diagnostics include prediction spread and quantiles, benefit/harm sign fractions, predicted positive-net-value fraction, and predicted net-value quantiles.
- The output is always marked decision_grade: false and confirmatory: false.

## Interpretation

This runner is an exploratory comparison tool, not a preregistered confirmatory analysis. No acceptance thresholds, MDE, seed counts, or primary operating point are frozen by this implementation. Results remain conditional on the fixed Phase 1 covariate rows and semi-synthetic assumptions. They do not establish real-world causal identification, treatment benefit, customer-level ROI, or production readiness.

Before a confirmatory run, freeze the scenario parameters, seed plan, capacity grid, model-selection procedure, metrics, and acceptance thresholds in a versioned protocol. Do not reuse the locked test split for post-hoc tuning.


## Multi-seed exploratory suite

The suite runner keeps three seed axes separate:

- `parameter_seed`: perturbs the response-function score coefficients using a small independent Normal perturbation around the nominal coefficients. This distribution is exploratory and **not** a frozen confirmatory DGP distribution.
- `random_seed`: redraws treatment assignment and observed outcomes while keeping the response-function parameters fixed.
- `model_seed`: controls the stochastic learner and risk-model fits while keeping the generated dataset fixed.

Call `run_meta_learner_benchmark_suite` with explicit scenario and seed lists. There are deliberately no default seed counts or default capacity grid.

~~~python
from ecomopti.phase3.research.benchmark import run_meta_learner_benchmark_suite
from ecomopti.phase3.research.scenarios import SCENARIOS

suite = run_meta_learner_benchmark_suite(
    base_splits=base["splits"],
    historical_train=phase1_splits["train"],
    feature_names=scenario["manifest"]["source_feature_names"],
    scenarios=SCENARIOS,
    parameter_seeds=(101, 202),
    random_seeds=(11, 22, 33),
    model_seeds=(7, 17),
    capacity_fractions=(0.05, 0.10, 0.20),
    output_dir="reports/phase3/exploratory-suite",
)
~~~

The example seed values above are illustrative only; they are not an approved confirmatory seed plan. The suite writes one scenario manifest and benchmark report per replicate plus `suite_summary.json`, which reports means and standard deviations across the supplied seed combinations. These are conditional Monte Carlo summaries on the same fixed Phase 1 rows, not population confidence intervals.


## Evaluation split policy after the December 2026 audit

The Phase 1 test split was evaluated repeatedly in exploratory pilot iterations and is contaminated. The benchmark runner now accepts exactly `train` and `val`; its input validator rejects any mapping that includes `test`. It records `evaluation_split=validation` and `test_split_evaluated=false`. Historical test-split results are preserved only as descriptive records; they must not be used for tuning, model selection, confirmatory inference, or a GO decision. This code change prevents further reuse but does not restore holdout independence.


## Current supported data-flow DAG

The following is the repository's engineering data flow, not a validated causal pathway or deployment authorization.

```mermaid
flowchart TD
    raw["Phase 1: source snapshot"] --> prep["Schema validation, preprocessing, immutable split manifest"]
    prep --> p2["Phase 2: snapshot classification and survival diagnostics"]
    prep --> dgp["Phase 3: v2/v3 semi-synthetic DGP on fixed covariate rows"]
    dgp --> learners["Phase 3: S/T/X/R/DR benchmark and validation-only policy diagnostics"]
    p2 --> api["Phase 5: risk-priority API and provenance/readiness checks"]
    learners --> p4["Phase 4: estimated-input optimizer and synthetic economics"]
    p4 --> api
    api --> ui["Phase 6: local dashboard"]
    legacy["Legacy Phase 3 build and relative-uplift generator"] -. "quarantined" .-> excluded["Not in supported data flow"]
    orphan["Legacy plotly_factory"] -. "deprecated" .-> excluded
```

### Seed and covariate-noise contract

There is no active `x_noise` argument in the supported v2/v3 DGP interface. The Phase 1 covariate rows are reused without feature-measurement perturbation. The parameter seed perturbs response-function coefficients; the assignment/outcome seed redraws treatment assignment and Bernoulli outcomes; the model seed controls learner randomness. None of these is a covariate measurement-noise experiment. Repeated-seed summaries therefore remain conditional on the fixed Phase 1 rows.

If a future study adds covariate noise, it must define the perturbation distribution, whether perturbations are independent by feature/customer, and whether the same perturbed covariates are shared by both potential-outcome worlds. It must be reported as a separate sensitivity axis rather than silently folded into the current seed definitions.

### Quarantined components

The legacy `phase3.build` and `generate_semi_synthetic.main` entry points now raise a clear error. Their historical `true_uplift` field represents relative churn reduction, while the outcome-scale estimand for churn is `E[Y(1)-Y(0)|X] = p1-p0). Do not use the legacy output for CATE validation, policy ranking, or economics. The old Phase 6 `plotly_factory` is deprecated and is not imported by the supported dashboard.
