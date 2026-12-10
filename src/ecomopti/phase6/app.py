"""Phase 6: local dashboard for the synthetic Phase 4 engineering simulation.

No customer-level data, CRM exports, uplift policy recommendations, ROI, or
real-profit claims are displayed. Phase 3 remains scientifically NO-GO.
"""
from __future__ import annotations

import ipaddress
import math
import os
from urllib.parse import urlparse

import requests
import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, dcc, html, no_update

API_BASE_URL = os.getenv("ECOMOPTI_API_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_INTERVAL_MS = 10_000
JOB_POLL_INTERVAL_MS = 2_000


def validate_local_api_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError("The dashboard API URL must be an HTTP loopback URL.")
    try:
        loopback = ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        loopback = parsed.hostname.lower() == "localhost"
    if not loopback:
        raise ValueError("The dashboard only supports a loopback API URL.")
    return value.rstrip("/")


API_BASE_URL = validate_local_api_url(API_BASE_URL)


def build_simulation_payload(budget: float, margin_rate: float) -> dict:
    budget_value = float(budget)
    margin_value = float(margin_rate)
    if not math.isfinite(budget_value) or budget_value <= 0:
        raise ValueError("Budget must be a finite positive number.")
    if not math.isfinite(margin_value) or not 0 <= margin_value <= 1:
        raise ValueError("Margin assumption must be between 0 and 1.")
    return {
        "split": "val",
        "budget": budget_value,
        "margin_rate": margin_value,
    }


def _metric_card(label: str, value: str, note: str = ""):
    return dbc.Card(
        dbc.CardBody([
            html.Div(label, className="text-muted small"),
            html.H4(value, className="my-2"),
            html.Small(note, className="text-muted"),
        ]),
        className="h-100 shadow-sm",
    )


def render_results(result):
    if not result:
        return dbc.Alert(
            "No simulation result yet. Run a validation-split synthetic simulation.",
            color="secondary",
        )
    if result.get("error"):
        return dbc.Alert(result["error"], color="danger")

    methods = [
        ("Risk-only baseline", result.get("risk_only_baseline", {})),
        ("Greedy approximation", result.get("greedy_approximation", {})),
        ("Oracle upper-bound diagnostic", result.get("oracle_upper_bound", {})),
        ("Random feasible baseline", result.get("random_baseline", {})),
    ]
    cards = []
    for label, metrics in methods:
        value = metrics.get("expected_net_value", metrics.get("mean_expected_net_value"))
        value_text = "Unavailable" if value is None else f"{float(value):,.2f}"
        count = metrics.get("selected_count")
        cost = metrics.get("total_cost")
        details = []
        if count is not None:
            details.append(f"Selected: {int(count)}")
        if cost is not None:
            details.append(f"Cost: {float(cost):,.2f} synthetic units")
        if metrics.get("optimality_proven"):
            details.append("Optimality proven for this synthetic candidate set")
        elif label == "Greedy approximation":
            details.append("Approximate method")
        cards.append(
            dbc.Col(
                _metric_card(label, value_text, " · ".join(details)),
                xs=12, md=6, className="mb-3",
            )
        )

    return html.Div([
        dbc.Alert(
            "ENGINEERING SIMULATION ONLY — not decision-grade. Phase 3 policy status: NO-GO. "
            "All amounts are synthetic value units, not currency, realized profit, or ROI.",
            color="warning",
        ),
        dbc.Row(cards),
    ])


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.LUX],
    title="EcomOpti — Synthetic Simulation",
    suppress_callback_exceptions=False,
)
server = app.server

app.layout = dbc.Container([
    dcc.Interval(id="health-interval", interval=HEALTH_INTERVAL_MS, n_intervals=0),
    dcc.Interval(id="job-poll", interval=JOB_POLL_INTERVAL_MS, n_intervals=0, disabled=True),
    dcc.Store(id="job-store"),
    dcc.Store(id="result-store"),
    dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand("EcomOpti | Engineering Simulation", className="fw-bold"),
            html.Span("Phase 3: NO-GO", className="badge bg-warning text-dark"),
            html.Span(id="health-indicator", className="ms-3"),
        ]),
        color="dark", dark=True, className="mb-4",
    ),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Synthetic economic simulation"),
                dbc.CardBody([
                    html.P(
                        "This interface runs only the approved six-month validation-split "
                        "simulation using a preconfigured, ID-keyed synthetic-truth artifact.",
                        className="text-muted",
                    ),
                    dbc.Label("Budget cap (synthetic cost units)"),
                    dcc.Slider(
                        id="budget-input", min=100, max=10000, step=100,
                        value=2500, marks={100: "100", 5000: "5k", 10000: "10k"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                    html.Div(className="my-3"),
                    dbc.Label("Contribution margin assumption (synthetic)"),
                    dcc.Slider(
                        id="margin-input", min=0, max=1, step=0.05,
                        value=0.25,
                        marks={0: "0%", 0.25: "25%", 0.5: "50%", 0.75: "75%", 1: "100%"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                    html.Div(className="my-3"),
                    dbc.Button(
                        "Run synthetic simulation", id="run-simulation",
                        color="primary", className="w-100",
                    ),
                    html.Div(id="budget-display", className="small text-muted mt-2"),
                ]),
            ], className="shadow-sm mb-4"),
            dbc.Alert([
                html.Strong("Important boundary: "),
                "No causal/uplift model is approved for targeting. The oracle uses known synthetic "
                "truth and is an upper-bound diagnostic only. Do not use these outputs for real campaigns.",
            ], color="warning"),
        ], lg=4),
        dbc.Col([
            html.Div(id="status-message"),
            html.Div(id="simulation-results"),
        ], lg=8),
    ]),
    dbc.Card([
        dbc.CardHeader("Scope and limitations"),
        dbc.CardBody([
            html.Ul([
                html.Li("Validation split only; no test-set policy selection."),
                html.Li("No Phase 3 execution or model/uplift selection."),
                html.Li("No customer-level target list, CRM export, or campaign launch."),
                html.Li("Synthetic value units only; no real revenue, margin, profit, or ROI."),
                html.Li("The API and dashboard are local-only, single-user demonstrations."),
            ])
        ]),
    ], className="mt-3 mb-4"),
], fluid=True)


@app.callback(
    Output("health-indicator", "children"),
    Input("health-interval", "n_intervals"),
)
def check_health(_n):
    try:
        live = requests.get(f"{API_BASE_URL}/health/live", timeout=3)
        ready = requests.get(f"{API_BASE_URL}/health/ready", timeout=3)
        if live.ok and ready.ok:
            if ready.json().get("status") == "ready":
                return html.Span("API ready", className="text-success")
            return html.Span("API online · artifact not ready", className="text-warning")
    except requests.RequestException:
        pass
    return html.Span("API offline", className="text-danger")


@app.callback(
    Output("budget-display", "children"),
    Input("budget-input", "value"),
    Input("margin-input", "value"),
)
def show_assumptions(budget, margin):
    if budget is None or margin is None:
        return ""
    return f"Budget: {budget:,.0f} synthetic cost units · Margin assumption: {margin:.0%}"


@app.callback(
    Output("job-store", "data"),
    Output("result-store", "data"),
    Output("job-poll", "disabled"),
    Output("status-message", "children"),
    Input("run-simulation", "n_clicks"),
    State("budget-input", "value"),
    State("margin-input", "value"),
    prevent_initial_call=True,
)
def start_simulation(n_clicks, budget, margin_rate):
    if not n_clicks:
        return no_update, no_update, no_update, no_update
    try:
        payload = build_simulation_payload(budget, margin_rate)
        response = requests.post(
            f"{API_BASE_URL}/phase4/simulations",
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        job = response.json()
        return (
            job,
            None,
            False,
            dbc.Alert(
                f"Simulation queued. Job ID: {job['job_id']}",
                color="info",
            ),
        )
    except (ValueError, requests.RequestException, KeyError) as exc:
        return None, {"error": f"Could not start simulation: {exc}"}, True, dbc.Alert(
            f"Could not start simulation: {exc}", color="danger"
        )


@app.callback(
    Output("result-store", "data", allow_duplicate=True),
    Output("job-poll", "disabled", allow_duplicate=True),
    Output("status-message", "children", allow_duplicate=True),
    Input("job-poll", "n_intervals"),
    State("job-store", "data"),
    prevent_initial_call=True,
)
def poll_simulation(_n_intervals, job):
    if not job or not job.get("job_id"):
        return no_update, True, no_update
    try:
        response = requests.get(
            f"{API_BASE_URL}/jobs/{job['job_id']}",
            timeout=5,
        )
        response.raise_for_status()
        current = response.json()
        status = current.get("status")
        if status in {"queued", "running"}:
            return no_update, False, dbc.Alert(f"Simulation {status}…", color="info")
        if status == "completed":
            return (
                current.get("result"),
                True,
                dbc.Alert("Synthetic simulation completed.", color="success"),
            )
        return (
            {"error": current.get("error", "Simulation failed.")},
            True,
            dbc.Alert(current.get("error", "Simulation failed."), color="danger"),
        )
    except requests.RequestException as exc:
        return (
            {"error": f"Could not retrieve job status: {exc}"},
            True,
            dbc.Alert(f"Could not retrieve job status: {exc}", color="danger"),
        )


@app.callback(
    Output("simulation-results", "children"),
    Input("result-store", "data"),
)
def update_results(result):
    return render_results(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("ECOMOPTI_DASHBOARD_PORT", "8050")),
            debug=False, dev_tools_hot_reload=False)
