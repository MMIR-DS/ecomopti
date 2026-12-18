> **Holdout warning:** the original Phase 1 test split was evaluated in four actual exploratory pilot runs. It is contaminated and is not a clean holdout. The current benchmark runner evaluates validation only; historical test metrics are retained as descriptive evidence and cannot support confirmatory claims.

# Phase 3 — Causal/Uplift Research Infrastructure

> **Holdout warning:** the original Phase 1 test split was evaluated in four actual exploratory pilot runs. It is contaminated and is not a clean holdout. The current benchmark runner evaluates validation only; historical test metrics are retained as descriptive evidence and cannot support confirmatory claims.

# Phase 3 — Causal/Uplift Research Infrastructure

**Final Phase 3 status: CLOSED at Gate 3 v0.2.1 — CALIBRATED WITH PARTIAL SYNTHETIC USEFULNESS EVIDENCE.** The inference-robustness acceptance criteria passed on the registered synthetic family. Positive selected synthetic policy value was demonstrated in only two of four positive-effect mechanisms. Real-customer targeting and production use remain **NO-GO**.

The project owner cancelled Gate 4. Gate 5 was not a formal Phase 3 gate. No further synthetic confirmation gate is part of the project scope. This closure does not mean that real-world causal readiness was achieved; the separate real-world research readiness status remains **NO-GO / NOT EVALUABLE**.

## Final Gate 3 v0.2.1 evidence

- **G3-A coverage: PASS** across all seven registered identified synthetic mechanisms.
- **G3-B exact-null false-action control: PASS** across all three registered null mechanisms.
- **G3-C provenance and execution integrity: PASS** across 91 shards and 9,100 unique mechanism/replicate units.
- **Policy usefulness: PARTIAL.** Positive selected synthetic value in observed-constant and randomized-constant mechanisms; not demonstrated in observed-smooth or randomized-smooth mechanisms.
- Candidate B abstained in approximately 90–97% of positive-effect replicates.

The frozen acceptance study is [GitHub Actions run 50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644), source commit `7dbd09ee08978692d5455dd32386626c0fe88974`. Read the [frozen protocol](../../../docs/phase3_gate3_acceptance_protocol_v0_2_1.md) with its [metadata errata](../../../docs/phase3_gate3_acceptance_v0_2_1_errata.md). The detailed [final outcome record](../../../docs/phase3_gate3_final_outcome_v0_2_1.md) separates inference robustness from policy usefulness.

All findings are conditional on the fixed Phase 1 covariate population and registered synthetic mechanisms. They do not establish new-population generalization, real-customer causal identification, actual campaign effectiveness, ROI, or production readiness.

## Supported implementation

- S-, T-, X-, R-, and DR-Learners behind a common estimator interface.
- Versioned semi-synthetic data-generating processes and response scenarios.
- Train-only historical-churn risk baseline.
- CATE error, ranking, effect-distribution, policy-value, regret, and harmful-action diagnostics.
- Capacity-constrained comparisons against no-action, random, risk-only, and synthetic oracle baselines.
- Multi-seed exploratory benchmark orchestration and commit-tied CI artifacts.

The supported implementation is under `ecomopti.phase3.research`, with the applied portfolio workflow under `ecomopti.phase3.portfolio`. The retired pre-v2 pipeline is not part of the supported package.

## Run the exploratory pilot

After Phase 1 splits exist:

```bash
PYTHONPATH=src python scripts/run_phase3_exploratory_pilot.py
```

The runner uses a fixed exploratory configuration. It does not tune hyperparameters, select a winner, or establish a confirmatory GO/NO-GO gate.

## Historical exploratory learner pilot (not the final Gate 3 acceptance study)

The 11 December 2026 pilot completed 32 benchmark replicates across eight scenarios using the same Phase 1 customer rows. It varied two DGP parameter seeds and two assignment/outcome seeds per scenario while holding the model seed fixed.

- Exact-null behavior exposed apparent predicted-effect variation and false actions for several learners.
- No learner established consistently reliable policy value across the tested scenarios.
- No-action was at least as good as most learned policies in six of eight scenarios.
- These results are conditional Monte Carlo diagnostics, not independent-population validation or population confidence intervals.

Evidence: [GitHub Actions exploratory pilot](https://github.com/MMIR-DS/ecomopti/actions/runs/48956500128). The commit-tied source and report documentation are the durable record.

## Interpretation boundaries

- The estimand is `tau(x) = E[Y(1)-Y(0) | X=x]`; negative values indicate churn reduction.
- CATE prediction accuracy does not by itself establish useful ranking or policy value.
- Repeated seeds on fixed covariate rows do not establish generalization to a newly sampled customer population.
- The historical risk-only comparator is trained on historical churn label `E`, not synthetic oracle baseline risk `p0`.
- All treatment effects, outcomes, and economic values in this benchmark are semi-synthetic.
- No learner has been selected as a reliable campaign policy.

## Relationship to Phase 4

There are two deliberately separate Phase 4 paths:

1. **Known-synthetic-truth benchmark:** the original Phase 4 CLI consumes a separately supplied, ID-keyed artifact containing known synthetic six-month `p0` and `p1`. This remains the synthetic oracle benchmark.
2. **Version A estimated-input experiment:** an adapter combines known synthetic baseline risk `p0` with the Phase 3 estimated effect `tau_hat = E[Y(1)-Y(0)|X]`, then calculates `p1_hat = p0 + tau_hat`. Negative `tau_hat` is beneficial because `Y=1` denotes churn.

After Phase 1 splits exist, run the end-to-end Version A experiment from the repository root:

```bash
PYTHONPATH=src python scripts/run_phase3_phase4_integration.py \
  --scenario smooth_heterogeneous \
  --learner t \
  --budget 2500 \
  --margin-rate 0.25
```

The workflow writes the estimated input artifact, Phase 4 report, and an integration JSON report under `reports/phase3/phase4_integration/`. It evaluates allocations separately against known synthetic truth after optimization; true treated outcomes/effects are not included in the optimizer's input artifact. The estimated-input ILP is labelled `estimated_input_ilp_optimum`: it is exact conditional on estimated values, not a true oracle.

Version A is a mixed-evidence engineering simulation (known synthetic baseline + estimated synthetic treatment effect). It does not make Phase 3 decision-grade, and it is not exposed through Phase 5 or Phase 6. Every result remains `decision_grade: false`.

See the [Phase 4 input contract](../../../docs/phase4_input_contract.md).

## Applied portfolio demonstration

The research benchmark remains separate from the applied portfolio workflow. The latter asks: with limited contact budget, how does targeting by estimated treatment benefit differ from ranking customers by historical churn risk?

After Phase 1 splits exist, run:

```bash
PYTHONPATH=src python scripts/run_phase3_portfolio.py
```

Outputs are written under `reports/phase3/portfolio_demo/` as a Markdown report, JSON detail file, and policy-comparison CSV.

The workflow compares S- and T-Learners on synthetic treatment/outcome data; compares no action, random allocation, historical snapshot churn-risk ranking, estimated-uplift value ranking, and an exact synthetic oracle; and enforces both a synthetic monetary budget and a contact-capacity limit. It reports selected count, spend, expected incremental net value under known synthetic truth, harmful-action share, and regret versus the synthetic oracle.

The uplift policy is a transparent greedy value-per-cost heuristic. The oracle solves the binary budget/capacity problem exactly using known simulator truth and is only an upper bound within that synthetic exercise. Neither output is a real campaign estimate or production recommendation. Validation is illustrative rather than confirmatory, the contaminated test split is excluded, and the Version A Phase 3 → Phase 4 path is a separate mixed-evidence engineering experiment, not a deployment policy.

## Historical implementation note

The retired pre-v2 generator used `tau` as a relative churn reduction and generated `p1 = p0 * (1 - tau)`. Since `Y=1` means churn, its outcome-scale treatment effect is `E[Y(1)-Y(0)|X] = p1 - p0 = -p0*tau`, not `+tau`. Its historical `true_uplift` therefore had the wrong sign and scale for direct CATE validation or policy-value evaluation.

That implementation and its quarantine-only tests have been removed from the active source tree. Git history preserves the original code for auditability; historical results must not be treated as current verified evidence. The supported v2/v3 DGPs do not expose an `x_noise` parameter: they reuse Phase 1 covariate rows without adding feature-measurement noise. Repeated-seed results are therefore conditional Monte Carlo diagnostics on fixed covariates, not measurement-noise robustness tests or new-population generalization.

## Stage 3 research readiness gate

A future real-world causal evaluation is blocked until prospective treatment/outcome data, event clocks, measured economics, an untouched independent holdout, and a pre-registered evaluation protocol are available. See the [Stage 3 research readiness gate](../../../docs/phase3_research_gate.md). Current status remains **NO-GO / NOT EVALUABLE**.
