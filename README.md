# EcomOpti — Customer Retention Analytics and Decision Simulation

EcomOpti is a research and engineering prototype built around the public Telco churn dataset. It contains six software phases, but it is **not a validated campaign decision-support system**.

## Current phase status

| Phase | Scope | Current status |
|---|---|---|
| 1 | Data preparation, leakage controls, and splits | Implemented; covered by unit and integration tests |
| 2 | Snapshot churn classification, exploratory Cox/RSF survival, synthetic prediction/survival validation | Implemented, numerically reviewed, and CI-verified on the feature branch |
| 3 | Causal/uplift research and Version A engineering bridge | **NO-GO for decision-grade targeting; synthetic Phase 3 → Phase 4 integration verified separately** |
| 4 | Six-month synthetic economic optimization | Known-truth benchmark plus estimated-input ILP experiment pass CI; **not decision-grade** |
| 5 | Unified API | v1 analytics, risk-priority, synthetic-benefit, and budget-sensitivity job endpoints implemented and CI-verified |
| 6 | Interactive dashboard | Two-mode dashboard with editable costs, budget-sensitivity curves, job polling, and evidence labels implemented and CI-verified |

Phase 3's NO-GO is scoped to the tested estimator/policy procedures and available semi-synthetic evidence. It is not a general rejection of uplift modeling. Do not use Phase 3 outputs to select real customers.

## Scientific and business boundaries

- Phase 2 now has a separate conventional classifier for the current Telco snapshot Churn label. It is not a prospective next-month or next-six-month forecast because the dataset has no prediction timestamp or follow-up. The classifier uses train-only fitting, validation-only model/threshold selection, and one held-out test evaluation. Its scores are not treatment effects or ROI.
- Phase 2 retains Cox PH and RSF as exploratory survival analyses. Its S(6) × MonthlyCharges × 6 target remains a terminal-survival-weighted charge proxy, not expected recurring contribution, observed customer lifetime value, realized revenue, or a validated CLV estimate. Artifacts use `proxy_target` and `predicted_clv_proxy`; no `actual_clv` alias is emitted.
- Phase 2 also generates separate synthetic classification, Weibull PH, and time-varying non-PH datasets with known probabilities/survival truth and deterministic split manifests. These validate method behavior under declared DGPs only; they do not establish transfer to Telco or provide treatment effects.
- Phase 1 derives E from current Churn status and T from reported tenure in the public snapshot. Event dates, account-start dates, extraction date, and cohort sampling design are not supplied; survival results are exploratory and may be affected by prevalent-cohort/length bias.
- The original Phase 4 CLI requires an explicit, customer-ID-keyed known-synthetic-truth artifact containing six-month churn probabilities with and without intervention, plus synthetic treatment costs and metadata. A separate Version A experiment connects Phase 3 estimated treatment effects to Phase 4 using known synthetic baseline risk; it does not change the CLI contract.
- The synthetic margin rate is an assumption, not a measured company margin.
- The known-truth Phase 4 path compares a risk-only baseline, greedy approximation, random feasible allocations, and an exact ILP synthetic-truth oracle. Version A's estimated-input ILP is an exact optimum conditional on estimated values, not an oracle.
- The oracle is not a deployable policy. The tested Phase 4 output is always marked `decision_grade: false` and `phase3_policy_status: NO_GO`.
- Synthetic value units are not currency, revenue, profit, CLV, or ROI.
- No deployable customer-targeting list, CRM export, or campaign launch is supported. The Phase 4 CLI does write local diagnostic selection CSVs keyed by the public dataset's `customerID`; these are synthetic evaluation artifacts, not valid targeting instructions. The API and dashboard expose aggregate metrics only.

See [survival-data limitations](docs/survival_data_limitations.md), [Phase 4 input contract](docs/phase4_input_contract.md), and the [Phase 3 research status and evidence](#phase-3-research-status).

## Phase 3 research status

**Current verdict: NO-GO for decision-grade targeting.** The original S-Learner / lower-confidence-bound (LCB) policy-selection procedure did not establish reliable superiority over its risk-priority comparator. Subsequent exploratory work expanded the research infrastructure to S-, T-, X-, R-, and DR-Learners, multiple semi-synthetic effect scenarios, and repeated seed combinations. It did not identify a reliable learner/policy suitable for real-customer decisions.

The expanded exploratory pilot used 32 benchmark replicates across eight scenarios, conditional on the same Phase 1 Telco customer rows. It varied parameter and assignment/outcome seeds while holding the model seed fixed. These are conditional Monte Carlo experiments, not independent-population validation, population confidence intervals, or formal confirmatory tests.

Key observations from [exploratory pilot run #9](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240):

- Under the exact-null scenario, the true treatment effect is zero. S-Learner predicted little effect variation and selected no customers at the 10% capacity setting. T-, X-, R-, and DR-Learners produced apparent effect variation and selected customers despite the null; their simulated policy value was negative.
- Across heterogeneous, sparse, risk-orthogonalized, mixed benefit/harm, and mechanism-shift scenarios, no learner consistently established safe and reliable policy value. No-action was at least as good as most learned policies in six of eight scenarios.
- The risk-only comparator in this pilot was trained on historical churn labels from training data; it did not use the synthetic oracle baseline risk as a deployable predictor.
- Lower CATE prediction error alone did not establish good customer ranking or useful policy value. No learner winner was selected.

The pilot remains exploratory. Its four replicates per scenario are descriptive summaries, not confidence intervals. Because the same customer covariate population is reused, the results do not establish external-population generalization, real campaign effectiveness, or formal false-positive rate/power. The parameter-seed distribution and economic assumptions are exploratory, not a frozen confirmatory protocol. No acceptance thresholds were relaxed or used to manufacture a GO.

The current decision is to **close this line of Phase 3 investigation at NO-GO for deployment and prioritize the engineering portfolio**. Retain the generators, five meta-learners, benchmark runner, diagnostics, reports, and reproducibility workflows as research infrastructure. The original Phase 1 test split was evaluated four times across actual exploratory pilot runs and is now explicitly contaminated; the benchmark runner evaluates validation only. Do not use the historical test metrics for tuning, confirmatory inference, or a GO decision, and do not promote a learner to deployment. Any future causal-targeting study should be treated as a new research phase, with a materially justified design and preregistered evaluation protocol before confirmatory runs; real treatment-outcome data would materially strengthen the evidence.

- [Expanded OC pilot v0.3](https://github.com/MMIR-DS/ecomopti/actions/runs/48626065238).
- [Nested cross-fit sensitivity v0.1](https://github.com/MMIR-DS/ecomopti/actions/runs/48633689444).
- [32-replicate, five-meta-learner exploratory pilot #9](https://github.com/MMIR-DS/ecomopti/actions/runs/48735823240) — artifact SHA-256: `d2d1711aabb1e6da9674e098bcef294ff7788ee6a0877967db26aac857384d13` (artifact retained until 25 December 2026).

## Architecture

```text
Public Telco snapshot -------------------------------> Phase 2 synthetic DGPs
    |                                                        |
    v                                                        v
Phase 1 — preparation and splits                    Known prediction/survival truth
    |
    v
Phase 2 — snapshot churn classification + exploratory survival
    |
    +----> Phase 3 causal/uplift research (NO-GO for decision-grade targeting)
    |                         |
    |                         v
    |                Version A adapter:
    |                known synthetic p0 + estimated tau
    |                         |
    |                         v
    |                Phase 4 estimated-input ILP
    |                (exact conditional optimum; not oracle)
    |
    +----> Phase 4 known-synthetic-truth benchmark
                       |
                       v
              Phase 5 — unified v1 API
              (separate risk and known-truth simulations)
                       |
                       v
              Phase 6 — two-mode interactive dashboard with budget sensitivity
```

## Installation

The artifact-independent unit suite is tested on Python 3.9 and 3.11. The full Phase 1–6 integration workflow is tested on Python 3.11; Python 3.9 end-to-end support is not currently claimed. From the repository root:

```bash
python -m venv .venv
# Activate the environment using your operating system's instructions.
python -m pip install --upgrade pip
python -m pip install -e ".[phase2,phase3,phase5,phase6,dev]"
```

The repository-root `requirements.txt` is the canonical pinned manifest for shared core dependencies. The installable package exposes explicit `phase2`, `phase3`, `phase5`, and `phase6` extras; the `all` extra includes every optional runtime. Per-phase `requirements-dev.txt` files include the shared pinned development toolchain. Phase 2's LightGBM dependency remains required, with no fallback to another estimator. See [dataset provenance and redistribution notice](DATA_NOTICE.md). The raw Telco CSV is intentionally excluded from built wheels and source distributions until its data-specific redistribution terms are confirmed; obtain the source data separately and verify the documented SHA-256 before running Phase 1.

## Run individual phases

Set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH = "src"`) and run:

```bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase2.build
python -m ecomopti.phase2.classification
python -m ecomopti.phase2.synthetic.build --n 5000 --seed 42
python -m ecomopti.phase2.synthetic.evaluate
```

Phase 3's exploratory runner is retained for reproducibility and software exploration only. It is not a validated targeting policy. After Phase 1 splits exist, run:

```bash
PYTHONPATH=src python scripts/run_phase3_exploratory_pilot.py
```

The applied Phase 3 portfolio workflow is also available for synthetic comparison. It remains exploratory and is not a validated targeting policy:

```bash
PYTHONPATH=src python scripts/run_phase3_portfolio.py
```

**Version A Phase 3 → Phase 4 engineering experiment:** after Phase 1 splits exist, run the separate end-to-end workflow:

```bash
PYTHONPATH=src python scripts/run_phase3_phase4_integration.py \
  --scenario smooth_heterogeneous \
  --learner t \
  --budget 2500 \
  --margin-rate 0.25
```

Each execution writes to a unique run directory under `reports/phase3/phase4_integration/runs/<run_id>/`; existing run outputs are not overwritten. This combines known synthetic baseline churn probability with a Phase 3 estimated treatment effect. The estimated-input ILP is exact only conditional on those estimates. A separate post-hoc synthetic-truth evaluation measures regret and false actions; truth is not supplied to the Phase 4 optimizer. All values remain synthetic and the result remains `decision_grade: false`. This runner is not exposed through Phase 5 or Phase 6.

Phase 4 requires a separately constructed artifact that follows the exact schema and metadata contract. No legacy Phase 3 uplift array is accepted:

```bash
python -m ecomopti.phase4.build \
  --split val \
  --predictions-artifact path/to/known_synthetic_truth_val.csv \
  --margin-rate 0.25 \
  --budget 2500
```

The margin rate and treatment costs are explicit synthetic assumptions. The example values above are illustrative, not business estimates.

## Start the local API and dashboard

Configure the Phase 4 validation artifact at a path inside the repository:

```bash
export ECOMOPTI_PHASE4_ARTIFACT_VAL="artifacts/phase4/known_synthetic_truth_val.csv"
python run_api.py
```

If no valid artifact is configured, `/health/ready` correctly reports `not_ready`. The API does not accept an arbitrary artifact path in a request.

In a second terminal:

```bash
python run_dashboard.py
```

Open:

- Dashboard: [http://127.0.0.1:8050](http://127.0.0.1:8050)
- API liveness: [http://127.0.0.1:8000/health/live](http://127.0.0.1:8000/health/live)
- API readiness: [http://127.0.0.1:8000/health/ready](http://127.0.0.1:8000/health/ready)
- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Phase 5 v1 endpoints:

- `GET /v1/analytics/churn/summary`, `GET /v1/analytics/churn/candidates`, and `GET /v1/analytics/survival/summary` — observed snapshot analytics and exploratory survival diagnostics.
- `POST /v1/simulations/risk-priority` — maximize snapshot score mass under a budget and capacity constraint.
- `POST /v1/simulations/synthetic-benefit` — separate known-synthetic-truth economic scenario.
- `POST /v1/simulations/budget-sensitivity` — solve 3–11 budgets while holding cohort, costs, capacity, and other scenario assumptions fixed.
- `GET /v1/jobs/{job_id}` — poll opaque simulation/sensitivity job IDs.

Legacy `POST /phase4/simulations` and `GET /jobs/{job_id}` remain for compatibility.

Both services bind to loopback. The API rejects non-loopback clients and the dashboard rejects non-loopback API URLs. The API is single-process, single-user, and stores job state in memory. Run one worker only. Do not expose either service to a public or shared network.

## CI and verification

The post-merge main-branch CI run [#699](https://github.com/MMIR-DS/ecomopti/actions/runs/48895006258) passed on commit `120c8f5afb71435f581bb304edd4f786934c8ac8`. All six jobs completed successfully:

- Core unit tests: 129 passed on each of Python 3.9 and Python 3.11.
- Configured core coverage subset: 81.21% (this is not whole-repository coverage).
- Phase 5 API tests: 21 passed.
- Phase 6 dashboard tests: 33 passed.
- Phase 1 → Phase 2 → Phase 4 integration passed.
- Phase 3 → Phase 4 Version A integration passed.
- The runtime dependency audit reported no known vulnerabilities in the audited manifests.

The six CI jobs verify the declared software contracts and synthetic workflows on this commit. They do not establish causal validity, real campaign impact, production readiness, or external security validation. Lint/format checks are selective rather than repository-wide; Phase 5 and Phase 6 tests are reported separately from the configured core coverage subset.

The Phase 5 v1 API is mounted under `/v1`, including `GET /v1/health/live` and `GET /v1/health/ready`. The unversioned `/health/live` and `/health/ready` routes remain as legacy Phase 4 API compatibility endpoints; their readiness check is narrower and should not be confused with v1 readiness.

The current Phase 3 findings are summarized in the [canonical exploratory pilot report](docs/phase3_pilot_report.md), with immutable run/commit/digest references in the [evidence provenance record](docs/phase3_evidence_provenance.md). Both supersede earlier summaries whose run metadata does not match the latest pilot.

## Not supported

- Production or public-network deployment.
- Authentication, multi-user access, durable job storage, multi-worker coordination, or cancellation.
- Real-campaign targeting, CRM export, or campaign execution.
- Real ROI/profit claims or measured contribution-margin assumptions.
- Docker deployment: the root Dockerfile and compose file are retired and intentionally non-buildable/empty; the old configuration is quarantined because it used a public bind address and machine-specific mounts.

## Repository layout

- `src/ecomopti/phase1` … `phase6`: phase implementations.
- `docs/phase4_input_contract.md`: required synthetic Phase 4 input schema.
- `tests/`: unit, integration, API, dashboard, and test-only fixture coverage.
- `reports/` and `data/`: generated local artifacts; do not treat synthetic outputs as real campaign records.
