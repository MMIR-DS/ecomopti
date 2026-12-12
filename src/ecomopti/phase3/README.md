> **Holdout warning:** the original Phase 1 test split was evaluated in four actual exploratory pilot runs. It is contaminated and is not a clean holdout. The current benchmark runner evaluates validation only; historical test metrics are retained as descriptive evidence and cannot support confirmatory claims.

# Phase 3 — Causal/Uplift Research Infrastructure

**Status: NO-GO for decision-grade customer targeting.**

Phase 3 is retained as an exploratory research and engineering component. The current evidence does not justify using its estimated treatment effects to select real customers, launch retention campaigns, or claim incremental business impact. This is a scoped conclusion about the tested estimator/policy procedures and available semi-synthetic evidence, not a general rejection of uplift modeling.

## Current implementation

- S-, T-, X-, R-, and DR-Learners behind a common estimator interface.
- Versioned semi-synthetic data-generating processes and response scenarios.
- Train-only historical-churn risk baseline.
- CATE error, ranking, effect-distribution, policy-value, regret, and harmful-action diagnostics.
- Capacity-constrained comparisons against no-action, random, risk-only, and synthetic oracle baselines.
- Multi-seed exploratory benchmark orchestration and commit-tied CI artifacts.

## Run the exploratory pilot

After Phase 1 splits exist:

```bash
PYTHONPATH=src python scripts/run_phase3_exploratory_pilot.py
```

The runner uses a fixed exploratory configuration. It does not tune hyperparameters, select a winner, or establish a confirmatory GO/NO-GO gate. The older `ecomopti.phase3.build` and `generate_semi_synthetic.main` entry points are quarantined and raise an error; they are not the current five-meta-learner benchmark.

## Latest exploratory evidence

The 11 December 2026 pilot completed 32 benchmark replicates across eight scenarios using the same Phase 1 customer rows. It varied two DGP parameter seeds and two assignment/outcome seeds per scenario while holding the model seed fixed.

- Exact-null behavior exposed apparent predicted-effect variation and false actions for several learners.
- No learner established consistently reliable policy value across the tested scenarios.
- No-action was at least as good as most learned policies in six of eight scenarios.
- These results are conditional Monte Carlo diagnostics, not independent-population validation or population confidence intervals.

Evidence: [GitHub Actions exploratory pilot #9](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240). The report artifact has limited retention; the commit-tied source and report documentation are the durable record.

## Interpretation boundaries

- The estimand is `tau(x) = E[Y(1)-Y(0) | X=x]`; negative values indicate churn reduction.
- CATE prediction accuracy does not by itself establish useful ranking or policy value.
- Repeated seeds on fixed covariate rows do not establish generalization to a newly sampled customer population.
- The historical risk-only comparator is trained on historical churn label `E`, not synthetic oracle baseline risk `p0`.
- All treatment effects, outcomes, and economic values in this benchmark are semi-synthetic.
- No learner has been selected as a reliable campaign policy.

## Relationship to Phase 4

There are now two deliberately separate Phase 4 paths:

1. **Known-synthetic-truth benchmark:** the original Phase 4 CLI still consumes a separately supplied, ID-keyed artifact containing known synthetic six-month `p0` and `p1`. This remains the synthetic oracle benchmark.
2. **Version A estimated-input experiment:** a new adapter combines known synthetic baseline risk `p0` with the Phase 3 estimated effect `tau_hat = E[Y(1)-Y(0)|X]`, then calculates `p1_hat = p0 + tau_hat`. Negative `tau_hat` is beneficial because `Y=1` denotes churn.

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

## Decision and future work

Keep the five learners, DGPs, diagnostics, tests, and benchmark runner as portfolio research infrastructure. Do not tune against the pilot test split, relax thresholds, or promote a learner to deployment.

Any future causal-targeting investigation is a new research phase. It should begin with a materially justified question and a frozen evaluation protocol; real randomized or credible treatment-outcome data would materially strengthen the evidence.

## Historical note

Earlier Phase 3 documentation and metrics described an older S-/DR-Learner pipeline and should not be treated as current verified results. This README supersedes those legacy claims.

## Stage 3 readiness gate

A future real-world causal evaluation is blocked until prospective treatment/outcome data, event clocks, measured economics, an untouched independent holdout, and a pre-registered evaluation protocol are available. See the [Stage 3 research readiness gate](../../../docs/phase3_research_gate.md). Current status remains **NO-GO / NOT EVALUABLE**.

## Applied portfolio demonstration

The research benchmark remains separate from the applied portfolio workflow. The latter answers a practical question: with limited contact budget, how does targeting by estimated treatment benefit differ from ranking customers by historical churn risk?

After Phase 1 splits exist, run:

    PYTHONPATH=src python scripts/run_phase3_portfolio.py

Outputs are written under reports/phase3/portfolio_demo/ as a Markdown report, JSON detail file, and policy-comparison CSV.

The workflow compares S- and T-Learners on synthetic treatment/outcome data; compares no action, random allocation, historical snapshot churn-risk ranking, estimated-uplift value ranking, and an exact synthetic oracle; and enforces both a synthetic monetary budget and a contact-capacity limit. It reports selected count, spend, expected incremental net value under known synthetic truth, harmful-action share, and regret versus the synthetic oracle.

The uplift policy is a transparent greedy value-per-cost heuristic. The oracle solves the binary budget/capacity problem exactly using known simulator truth and is only an upper bound within that synthetic exercise. Neither output is a real campaign estimate or production recommendation. Validation is illustrative rather than confirmatory, the contaminated test split is excluded, and the Version A Phase 3 → Phase 4 path is a separate mixed-evidence engineering experiment, not a deployment policy.


## Legacy pipeline quarantine and noise semantics

The former `phase3.build` pipeline is disabled. Its legacy generator defines `tau` as a *relative churn reduction* and generates `p1 = p0 * (1 - tau)`. Since `Y=1` means churn, the outcome-scale effect is `E[Y(1)-Y(0)|X] = p1 - p0` (approximately `-p0 * tau`), not `tau`. The historical `true_uplift` column therefore has the wrong sign and scale for direct CATE validation or policy-value evaluation. It is retained only for historical inspection; do not feed it into the current learners, Phase 4, or business-value claims.

The supported v2/v3 exploratory DGPs do **not** expose an `x_noise` parameter. They reuse the Phase 1 covariate rows without adding feature-measurement noise; the DGP/assignment/outcome seeds vary treatment assignment and generated outcomes, not the observed covariate matrix. Consequently, repeated-seed results are conditional Monte Carlo diagnostics on fixed covariates, not a test of measurement-noise robustness or new-population generalization. A future covariate-noise experiment must define its perturbation distribution and whether the same perturbed X is shared by both potential-outcome worlds before it is interpreted.

The old `phase6.plotly_factory` module is also deprecated and is not imported by the supported dashboard. Its legacy narrative helpers can emit ROI/profit language and its calibration chart assumes the invalid legacy `true_uplift` convention.
