# EcomOpti — Churn, Survival CLV Proxy, and Synthetic Economic Simulation

EcomOpti is a research and engineering prototype built around the public Telco churn dataset. It contains six software phases, but it is **not a validated campaign decision-support system**.

## Current phase status

| Phase | Scope | Current status |
|---|---|---|
| 1 | Data preparation, leakage controls, and splits | Implemented; covered by unit and integration tests |
| 2 | Cox/RSF survival analysis and CLV proxy | Implemented; artifact-dependent tests and metrics available |
| 3 | Causal/uplift research | **NO-GO for the tested S-Learner / LCB targeting policy** |
| 4 | Six-month synthetic economic optimization | Engineering simulation passes CI; **not decision-grade** |
| 5 | API | Local-only, single-process interface for Phase 4 synthetic simulations |
| 6 | Dashboard | Local-only interface for aggregate synthetic simulation results |

Phase 3's NO-GO is scoped to the tested estimator/policy procedure and evidence. It is not a general rejection of uplift modeling. Do not use its current outputs to select real customers.

## Scientific and business boundaries

- Phase 2's CLV target is a survival-derived proxy, not observed customer lifetime value or realized revenue.
- Phase 4 requires an explicit, customer-ID-keyed artifact containing six-month synthetic churn probabilities with and without intervention, plus synthetic treatment costs and metadata.
- The synthetic margin rate is an assumption, not a measured company margin.
- Phase 4 compares a risk-only baseline, greedy approximation, random feasible allocations, and an exact ILP oracle upper-bound using known synthetic truth.
- The oracle is not a deployable policy. The tested Phase 4 output is always marked `decision_grade: false` and `phase3_policy_status: NO_GO`.
- Synthetic value units are not currency, revenue, profit, CLV, or ROI.
- No deployable customer-targeting list, CRM export, or campaign launch is supported. The Phase 4 CLI does write local diagnostic selection CSVs keyed by the public dataset's `customerID`; these are synthetic evaluation artifacts, not valid targeting instructions. The API and dashboard expose aggregate metrics only.

See [Phase 4 input contract](docs/phase4_input_contract.md) and the [Phase 3 research status and evidence](#phase-3-research-status).

## Phase 3 research status

**NO-GO for the current S-Learner / lower-confidence-bound (LCB) policy-selection procedure.** The tested procedure did not establish reliable superiority over the risk-priority baseline. This verdict is specific to the declared estimand, semi-synthetic mechanisms, estimator, policy rule, and comparator.

Evidence includes the expanded operating-characteristic pilot and nested cross-fit sensitivity work. These were exploratory semi-synthetic experiments conditional on the Telco covariates and specified mechanisms; they do not establish formal confirmatory false-positive rate, power, external-population generalization, or real campaign effectiveness.

- [Expanded OC pilot v0.3](https://github.com/MMIR-DS/ecomopti/actions/runs/48626065238) — artifact SHA-256: `f42fb673a4c1ef0660f9a512132aa1e3b7eefeb94d772d3bee401adecfe6c4af`.
- [Nested cross-fit sensitivity v0.1](https://github.com/MMIR-DS/ecomopti/actions/runs/48633689444) — artifact SHA-256: `64cc8abad452b35f6c5144b4da40610012e6f271cc7a48b6d660239ba531b9af`.

## Architecture

```text
Public Telco data
    |
    v
Phase 1 — preparation and splits
    |
    v
Phase 2 — survival models and CLV proxy
    |
    +----> Phase 3 research (current policy NO-GO; not used downstream)
    |
    v
Explicit known-synthetic-truth p0/p1 artifact
    |
    v
Phase 4 — synthetic economic simulation
    |
    v
Phase 5 — local-only API
    |
    v
Phase 6 — local-only dashboard
```

## Installation

Python 3.9+ is supported for the core pipeline. From the repository root:

```bash
python -m venv .venv
# Activate the environment using your operating system's instructions.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r src/ecomopti/phase5/requirements.txt
python -m pip install -r src/ecomopti/phase6/requirements.txt
```

## Run individual phases

Set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH = "src"`) and run:

```bash
python -m ecomopti.phase1.pipeline
python -m ecomopti.phase2.build
```

Phase 3's research build is retained for reproducibility and software exploration only. It is not a validated targeting policy:

```bash
python -m ecomopti.phase3.build --model ensemble
```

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

Phase 5 endpoints:
- `POST /phase4/simulations` — queue one validation-split synthetic simulation; request requires `budget` and `margin_rate`.
- `GET /jobs/{job_id}` — poll the opaque in-memory job ID.

Both services bind to loopback. The API rejects non-loopback clients and the dashboard rejects non-loopback API URLs. The API is single-process, single-user, and stores job state in memory. Run one worker only. Do not expose either service to a public or shared network.

## CI and verification

[Latest full PR CI run #273](https://github.com/MMIR-DS/ecomopti/actions/runs/48726211735) passed all five jobs on PR head `41abe6096e4a7a4ca4a8e26e4cd67268f53430d2`:
- Python 3.9 and Python 3.11 unit-test suites.
- Phase 1 → Phase 2 artifact integration and Phase 4 known-synthetic-truth workflow/output-boundary assertions.
- Phase 5 API safety/lifecycle tests, including the regression test for the local API launcher's `src/` import path.
- Phase 6 dashboard contract tests.

The CI-generated Phase 4 fixture is test-only. CI success demonstrates code-contract and integration behavior on the synthetic fixture; it is not scientific validation or live runtime/security testing.

## Not supported

- Production or public-network deployment.
- Authentication, multi-user access, durable job storage, multi-worker coordination, or cancellation.
- Real-campaign targeting, CRM export, or campaign execution.
- Real ROI/profit claims or measured contribution-margin assumptions.
- Docker deployment: the repository's root Dockerfile is legacy and has not been validated against the current local-only API/dashboard contract.

## Repository layout

- `src/ecomopti/phase1` … `phase6`: phase implementations.
- `docs/phase4_input_contract.md`: required synthetic Phase 4 input schema.
- `tests/`: unit, integration, API, dashboard, and test-only fixture coverage.
- `reports/` and `data/`: generated local artifacts; do not treat synthetic outputs as real campaign records.
