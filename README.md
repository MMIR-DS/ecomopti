# EcomOpti — Customer Retention Analytics and Decision Simulation

EcomOpti is a research and engineering prototype built around the public Telco churn dataset. It contains six software phases, but it is **not a validated campaign decision-support system**.

## Current phase status

| Phase | Scope | Current status |
|---|---|---|
| 1 | Data preparation, leakage controls, and splits | Implemented; covered by unit and integration tests |
| 2 | Snapshot churn classification, exploratory Cox/RSF survival, synthetic prediction/survival validation | Implemented; main-branch integration workflow verified; scientific limits documented |
| 3 | Causal/uplift research and Version A engineering bridge | **Final Gate 3 v0.2.1: calibrated with partial synthetic usefulness evidence; real-customer use NO-GO** |
| 4 | Six-month synthetic economic optimization | Known-truth benchmark plus estimated-input ILP experiment pass CI; **not decision-grade** |
| 5 | Unified API | v1 analytics, risk-priority, synthetic-benefit, and budget-sensitivity job endpoints implemented and CI-verified |
| 6 | Interactive dashboard | Two-mode dashboard with editable costs, budget-sensitivity curves, job polling, and evidence labels implemented and CI-verified |

Phase 3 is complete at Gate 3 v0.2.1. Inference-robustness criteria passed on the registered synthetic family, while positive synthetic policy usefulness was demonstrated in only two of four positive-effect mechanisms. This is not a real-world validation or deployment approval; do not use Phase 3 outputs to select real customers. Gate 4 was cancelled by the project owner; Gate 5 was not a formal Phase 3 gate.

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
- No deployable customer-targeting list, CRM export, or campaign launch is supported. The Phase 4 CLI writes local diagnostic selection CSVs keyed by the public dataset's `customerID`; these are synthetic evaluation artifacts, not valid targeting instructions. The dashboard presents aggregate summaries. The API also exposes a local-only snapshot analytics endpoint that returns public-dataset customer IDs with snapshot churn probabilities; this is descriptive risk analytics, not a treatment-effect or targeting recommendation.

See [survival-data limitations](docs/survival_data_limitations.md), [Phase 4 input contract](docs/phase4_input_contract.md), and the [Phase 3 research status and evidence](#phase-3-final-research-outcome).

## Phase 3 final research outcome

**Final Gate 3 verdict: CALIBRATED WITH PARTIAL SYNTHETIC USEFULNESS EVIDENCE.** Phase 3 is closed at Gate 3 v0.2.1. Gate 4 was cancelled by the project owner; Gate 5 was not a formal Phase 3 gate. No further synthetic confirmation gate is part of this project scope.

### Inference robustness

The frozen Candidate B acceptance study passed all three registered integrity/robustness components:

- **G3-A coverage:** all seven registered identified synthetic mechanisms passed their simultaneous coverage guardrails.
- **G3-B exact-null control:** all three registered exact-null mechanisms passed their false-action guardrails.
- **G3-C integrity:** all 91 shards and 9,100 mechanism/replicate units passed provenance, uniqueness, split-separation, and evidence-boundary checks.

The frozen acceptance thresholds were at least 1,197/1,300 coverage successes per primary mechanism and no more than 48/1,300 false actions per exact-null mechanism. The acceptance run was [GitHub Actions run 50094843644](https://github.com/MMIR-DS/ecomopti/actions/runs/50094843644), using source commit `7dbd09ee08978692d5455dd32386626c0fe88974`. The [frozen protocol](docs/phase3_gate3_acceptance_protocol_v0_2_1.md) and its [metadata errata](docs/phase3_gate3_acceptance_v0_2_1_errata.md) must be read together; do not edit the frozen study files or reinterpret stale metadata as execution inputs.

### Synthetic policy usefulness — separate result

Positive selected synthetic policy value was demonstrated in **2 of 4** positive-effect mechanisms:

| Mechanism | Mean selected true net value | One-sided MC lower bound | Holm-adjusted p-value | No-action rate | Positive value |
|---|---:|---:|---:|---:|---|
| Observed constant | 0.018184 | 0.015568 | 9.06e-29 | 90.69% | Yes |
| Observed smooth | -0.003198 | -0.004648 | 1.000 | 96.92% | No |
| Randomized constant | 0.019657 | 0.016945 | 6.54e-31 | 90.08% | Yes |
| Randomized smooth | -0.000946 | -0.001869 | 1.000 | 96.92% | No |

Candidate B's high abstention and the two smooth-effect failures are substantive limitations. Do not describe the estimator as broadly effective or useful for customer targeting.

### Interpretation boundary

All findings are conditional on the fixed Phase 1 covariate population and registered synthetic mechanisms. They do not establish new-population generalization, real-customer causal identification, actual campaign effectiveness, ROI, or production readiness. Real-customer targeting and production use remain **NO-GO**.

Earlier multi-learner exploratory pilots remain historical research evidence, not the final Gate 3 acceptance study. The Phase 3 → Phase 4 Version A workflow remains a synthetic engineering integration experiment; its estimated-input ILP is optimal only conditional on estimated inputs and is not an oracle.

For a concise final record, see [Phase 3 Gate 3 final outcome](docs/phase3_gate3_final_outcome_v0_2_1.md).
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
python -m pip install -e ".[phase2,phase5,phase6,dev]"
```

The repository-root `requirements.txt` is the canonical pinned manifest for shared core dependencies. The installable package exposes `phase2`, `phase5`, and `phase6` runtime extras; there is no `phase3` extra. The `all` extra includes every optional runtime. Per-phase `requirements-dev.txt` files include the shared pinned development toolchain. Phase 2's LightGBM dependency remains required, with no fallback to another estimator. See [dataset provenance and redistribution notice](DATA_NOTICE.md). The raw Telco CSV is intentionally excluded from built wheels and source distributions until its data-specific redistribution terms are confirmed; obtain the source data separately and verify the documented SHA-256 before running Phase 1.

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

The latest verified main-branch integration run is [EcomOpti CI #1222](https://github.com/MMIR-DS/ecomopti/actions/runs/50165244054) on commit `1058fcf2da17890b82dad06b8fab598c31d724f8`. All seven jobs passed:

- Artifact-independent core tests: 289 passed on Python 3.9 and 289 on Python 3.11.
- Configured core coverage subset: 83.75% (not whole-repository coverage).
- Phase 5 API safety/lifecycle tests: 24 passed.
- Phase 6 dashboard contract tests: 37 passed.
- Phase 1 → Phase 2 artifact integration and Phase 3 → Phase 4 synthetic engineering integration passed.
- Packaging and optional-dependency smoke test passed.
- Runtime dependency audit reported no known vulnerabilities in the manifests it audited.

These checks verify the declared software contracts and synthetic workflows on this commit. They do not establish causal validity, real campaign impact, production readiness, or external security validation. Lint/format checks are selective rather than repository-wide; Phase 5 and Phase 6 tests are reported separately from the configured core coverage subset. The detailed branch-protection rules were not independently readable, so required status-check enforcement is not claimed.

The Phase 5 v1 API is mounted under `/v1`, including `GET /v1/health/live` and `GET /v1/health/ready`. The unversioned `/health/live` and `/health/ready` routes remain legacy Phase 4 compatibility endpoints; their readiness check is narrower and should not be confused with v1 readiness.

The final Gate 3 outcome is summarized in [Phase 3 Gate 3 final outcome](docs/phase3_gate3_final_outcome_v0_2_1.md). The frozen protocol and [metadata errata](docs/phase3_gate3_acceptance_v0_2_1_errata.md) preserve the exact study provenance and interpretation boundaries.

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
