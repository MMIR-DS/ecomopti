# Phase 6 — Local Synthetic Simulation Dashboard

The dashboard is a local-only user interface for the Phase 4 synthetic engineering simulation. It is not a live campaign decision tool.

## Install and launch

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -r src/ecomopti/phase5/requirements.txt
python -m pip install -r src/ecomopti/phase6/requirements.txt
```

Configure a valid Phase 4 synthetic-truth artifact using `ECOMOPTI_PHASE4_ARTIFACT_VAL` as described in the [Phase 5 API guide](../phase5/README.md), then start:

```bash
python run_api.py
python run_dashboard.py
```

Open `http://127.0.0.1:8050`.

Both API and dashboard bind to loopback. Do not expose either service to a public or shared network. The API has no authentication and is a single-process, single-user demonstration.

## What the dashboard does

- Displays API liveness and artifact readiness separately.
- Accepts a synthetic budget cap and an explicit synthetic contribution-margin assumption.
- Starts a validation-split Phase 4 simulation and polls the in-memory job.
- Displays aggregate risk-only, greedy, random, and oracle upper-bound diagnostics.

## What it intentionally does not do

- No Phase 3 execution or uplift model selection (Phase 3 remains NO-GO).
- No customer-level target lists, CRM export, or campaign launch.
- No fabricated campaign history.
- No currency formatting, real profit, ROI, or realized campaign impact.
- No use of row-position joins, missing-data zero fallbacks, or legacy Phase 3 artifacts.
- No durable campaign database, multi-user authentication, or production deployment.

All amounts are labeled synthetic value/cost units. The oracle is calculated using known synthetic truth and is an upper-bound diagnostic, not a deployable strategy.
