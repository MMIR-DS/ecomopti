# Stage C v4 — hierarchical confirmation protocol

This is a new, isolated confirmation implementation. It does not modify the v2/v3 generators or connect Phase 3 outputs to Phase 4.

## Frozen design

- **Outer DGP draws:** 50.
- **Inner repetitions per outer draw:** 10.
- **Total complete pipeline repetitions:** 500.
- **Economic scenarios:** reference_infeasible, low_cost_sensitivity, and higher_margin_sensitivity.
- **Capacity:** maximum 20% of the evaluation cohort; the policy may select nobody.
- **Model candidates:** HistGradientBoosting S-Learner and regularized interaction-logistic S-Learner.
- **Model selection:** highest validation DR-estimated policy value, separately for each economic scenario. No-action is also a selectable policy.
- **Primary evaluation:** simulator-truth total incremental net value on the locked test cohort.
- **DR role:** validation-only candidate selection and secondary estimator diagnostic; not a mandatory superiority GO gate.

## Data and uncertainty structure

Phase 1 train/validation/test covariate rows are held fixed as the source population. One train-only v2 baseline-risk and assignment-propensity realization is generated once and reused throughout confirmation.

For each outer draw, response coefficients and effect amplitude are drawn from the v3 distributions:

- Coefficient means: (0.55, 0.35, 0.20).
- Coefficient standard deviations: (0.06, 0.06, 0.025).
- Effect amplitude: 0.035 × Uniform(0.85, 1.15).
- Response threshold: 35th percentile of the frozen source-train response score.

The response parameters, feature scaling, and threshold are fixed within an outer draw. Each of its ten inner repetitions independently resamples train, validation, and test customers with replacement within their corresponding fixed Phase 1 split and regenerates treatment assignment and outcomes with fresh random streams.

This estimates uncertainty over response-function draws and customer-sampling/assignment/outcome variation **conditional on the fixed Phase 1 source population and baseline-risk/propensity realization**. It does not establish generalization to a new source population.

## Economics and policy value

All values are synthetic units, not currency, realized revenue, contribution margin, profit, or ROI.

\[
V_i = \text{MonthlyCharges}_i \times 6 \times \text{margin rate}
\]

\[
NB_i = (p_{0,i}-p_{1,i})V_i - C_i
\]

| Scenario | Synthetic margin | Treatment cost |
|---|---:|---:|
| reference_infeasible | 30% | 10.00 |
| low_cost_sensitivity | 30% | 0.50 |
| higher_margin_sensitivity | 50% | 0.50 |

All three scenarios use common random numbers: the same resampled cohorts, treatment assignments, observed outcomes, and random-targeting draws. Scenario-specific values and costs can change the selected model and policy, but not the underlying generated observations.

## Estimation and comparators

For each repetition:

1. Fit both candidate S-Learners on training data.
2. Fit a deployable risk-priority model using a logistic regression trained only on observed controls in the training split.
3. Predict untreated and treated outcome risks for validation.
4. Construct each candidate's policy by ranking predicted incremental net benefit, selecting at most 20%, and never selecting customers with non-positive predicted net benefit.
5. Estimate validation policy value using the known randomization propensity in the doubly robust (AIPW) estimator.
6. Select the candidate with the highest validation DR policy value, or select no-action if neither candidate has positive validation DR value.
7. Freeze the selected model/policy rule and evaluate on the locked test cohort.

The deployable risk-priority comparator ranks by predicted untreated churn risk multiplied by value-at-risk. It is a risk ranking, not a treatment-effect estimate. Random targeting uses the same fixed-capacity random draw across economic scenarios. The oracle selects customers with positive simulator-truth net benefit and is diagnostic only.

No simulator-truth CATE, potential outcome, or net-benefit value is used for model fitting, validation selection, or policy construction. Simulator truth is used only for scientific evaluation and diagnostics.

## Inference and decision gates

- Primary 95% confidence intervals use a t interval over the 50 independent outer-DGP cluster means. The 500 inner repetitions are not treated as independent.
- A nested hierarchical bootstrap resamples outer draws and inner repetitions as a sensitivity analysis.
- Report mean policy value, paired advantage over risk priority, random baseline, oracle value/regret, model-selection stability, calibration, CATE RMSE, DR bias, DR coverage, and per-cohort DR uncertainty.
- DR is not a mandatory GO gate. It is reported as an estimator diagnostic against simulator truth.
- Low-cost and higher-margin scenarios each require positive lower 95% bounds for absolute policy value versus no action and paired superiority over deployable risk priority.
- The reference-infeasible negative control must have an upper 95% bound no greater than zero. Because no-action is feasible, a zero-valued no-action result is acceptable; the negative control is not required to be strictly negative.
- A synthetic confirmation GO remains conditional on the specified simulation. It does not authorize Phase 4 or support real-world campaign, revenue, profitability, or ROI claims.

## Run

~~~bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase3.benchmark_v4 \
  --outer-draws 50 \
  --inner-repetitions 10 \
  --fraction 0.20 \
  --baseline-seed 85001 \
  --outer-seed-start 82000 \
  --assignment-seed-start 1100000 \
  --resample-seed-start 1200000 \
  --hierarchical-bootstrap-replicates 2000 \
  --output artifacts/phase3/v4/confirmation
~~~

The dedicated GitHub Actions workflow runs the existing v2/v3 tests plus v4 tests, then the complete 50 × 10 experiment, and uploads commit-tied evidence.

## Execution environment and reproducibility

The dedicated confirmation workflow installs the exact versions in
`requirements-stage-c-v4.lock`, pins pip, and constrains native BLAS/OpenMP
thread pools to one thread. The benchmark also applies a runtime thread limit
through `threadpoolctl`.

Each evidence bundle includes `pip-freeze.txt` and
`runtime_environment.json`; the manifest records numerical-library versions,
platform, native thread-pool details, and thread-related environment variables.
These controls reduce execution-level variation but do not, by themselves,
prove bitwise reproducibility across different runner images or CPU
architectures. A duplicate run on the same locked environment must be compared
at the per-repetition level before exact reproducibility is claimed.

## Evidence outputs

- manifest_v4.json: frozen parameters, seeds, source-split hashes, environment, and commit SHA.
- repetition_metrics.csv: all 500 repetition results per scenario.
- outer_draw_summary.csv: outer-cluster summaries.
- model_selection_stability.csv: candidate/no-action selection frequencies.
- calibration_diagnostics.csv: CATE calibration and RMSE summaries.
- decision.json and summary.json: gates, confidence intervals, DR diagnostics, and limitations.
