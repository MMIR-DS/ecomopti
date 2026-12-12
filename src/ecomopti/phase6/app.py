"""Phase 6: local dashboard consuming the versioned Phase 5 API.

The dashboard separates observed snapshot analytics, score-only prioritization,
and the explicitly synthetic treatment-benefit scenario. It is local-only.
"""
from __future__ import annotations

import csv
import io
import math
import os

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import requests
from dash import Input, Output, State, dcc, html, no_update

from .url_validation import validate_local_api_url

API_BASE_URL = validate_local_api_url(
    os.getenv("ECOMOPTI_API_URL", "http://127.0.0.1:8000").rstrip("/")
)
HEALTH_INTERVAL_MS = 10_000
JOB_POLL_INTERVAL_MS = 2_000

# Explicitly hypothetical preset chosen to make the synthetic optimizer demo
# non-degenerate. These are not measured company economics.
DEMO_PRESET = {
    "budget": 100.0,
    "default_intervention_cost": 0.50,
    "margin_rate": 0.50,
    "sensitivity_budget_min": 25.0,
    "sensitivity_budget_max": 250.0,
    "sensitivity_budget_points": 7,
}


def parse_cost_overrides(csv_text: str, candidate_ids=None) -> dict:
    """Parse the approved customerID,treatment_cost override format."""
    if not csv_text or not csv_text.strip():
        return {}
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames != ["customerID", "treatment_cost"]:
        raise ValueError("CSV headers must be exactly: customerID,treatment_cost")
    allowed = None if candidate_ids is None else set(candidate_ids)
    overrides = {}
    for row in reader:
        if not row or all(value is None or not str(value).strip() for value in row.values()):
            continue
        customer_id = str(row.get("customerID") or "").strip()
        raw_cost = row.get("treatment_cost")
        if not customer_id:
            raise ValueError("Every override row must contain a customerID.")
        if customer_id in overrides:
            raise ValueError("Duplicate customerID in cost overrides: {}".format(customer_id))
        if allowed is not None and customer_id not in allowed:
            raise ValueError("Unknown customerID in cost overrides: {}".format(customer_id))
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError):
            raise ValueError("Every treatment_cost must be a finite nonnegative number.")
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Every treatment_cost must be a finite nonnegative number.")
        overrides[customer_id] = cost
    return overrides


def build_simulation_payload(
    mode: str,
    budget: float,
    default_intervention_cost: float,
    max_customers=None,
    margin_rate=None,
    cost_csv: str = "",
    candidate_ids=None,
):
    """Validate UI values and return the v1 endpoint plus typed request body."""
    if mode not in {"risk_priority", "synthetic_benefit"}:
        raise ValueError("Choose a supported simulation mode.")
    try:
        budget_value = float(budget)
        default_cost = float(default_intervention_cost)
    except (TypeError, ValueError):
        raise ValueError("Budget and default intervention cost must be numeric.")
    if not math.isfinite(budget_value) or budget_value <= 0:
        raise ValueError("Budget must be a finite positive number.")
    if not math.isfinite(default_cost) or default_cost < 0:
        raise ValueError("Default intervention cost must be finite and nonnegative.")

    payload = {
        "split": "val",
        "budget": budget_value,
        "default_intervention_cost": default_cost,
        "cost_overrides": parse_cost_overrides(cost_csv, candidate_ids),
    }
    if max_customers not in (None, ""):
        try:
            capacity = int(max_customers)
        except (TypeError, ValueError):
            raise ValueError("Maximum customer count must be a nonnegative integer.")
        if capacity < 0 or float(max_customers) != capacity:
            raise ValueError("Maximum customer count must be a nonnegative integer.")
        payload["max_customers"] = capacity

    if mode == "synthetic_benefit":
        try:
            margin = float(margin_rate)
        except (TypeError, ValueError):
            raise ValueError("Synthetic benefit mode requires an explicit margin-rate assumption.")
        if not math.isfinite(margin) or not 0 <= margin <= 1:
            raise ValueError("Margin-rate assumption must be finite and between 0 and 1.")
        payload["margin_rate"] = margin
        endpoint = "/v1/simulations/synthetic-benefit"
    else:
        endpoint = "/v1/simulations/risk-priority"
    return endpoint, payload


def build_budget_sensitivity_payload(
    mode: str,
    budget_min: float,
    budget_max: float,
    budget_points: int,
    default_intervention_cost: float,
    max_customers=None,
    margin_rate=None,
    cost_csv: str = "",
    candidate_ids=None,
):
    """Build a bounded budget-grid request while holding other assumptions fixed."""
    try:
        minimum = float(budget_min)
        maximum = float(budget_max)
        points = int(budget_points)
    except (TypeError, ValueError):
        raise ValueError("Budget range and point count must be numeric.")
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("Minimum budget must be finite and positive.")
    if not math.isfinite(maximum) or maximum <= minimum:
        raise ValueError("Maximum budget must be finite and greater than minimum budget.")
    if points < 3 or points > 11 or float(budget_points) != points:
        raise ValueError("Budget sensitivity must use between 3 and 11 integer points.")

    _endpoint, base_payload = build_simulation_payload(
        mode, maximum, default_intervention_cost, max_customers,
        margin_rate, cost_csv, candidate_ids,
    )
    payload = {
        "mode": mode,
        "budget_min": minimum,
        "budget_max": maximum,
        "budget_points": points,
        "default_intervention_cost": base_payload["default_intervention_cost"],
        "cost_overrides": base_payload["cost_overrides"],
    }
    if "max_customers" in base_payload:
        payload["max_customers"] = base_payload["max_customers"]
    if mode == "synthetic_benefit":
        payload["margin_rate"] = base_payload["margin_rate"]
    return "/v1/simulations/budget-sensitivity", payload


def _metric_card(label: str, value: str, note: str = ""):
    return dbc.Card(
        dbc.CardBody([
            html.Div(label, className="text-muted small"),
            html.H4(value, className="my-2"),
            html.Small(note, className="text-muted"),
        ]),
        className="h-100 shadow-sm",
    )


def _bar_figure(labels, values, title, y_title):
    figure = go.Figure(data=[go.Bar(x=labels, y=values)])
    figure.update_layout(
        title=title,
        yaxis_title=y_title,
        template="plotly_white",
        height=330,
        margin={"l": 35, "r": 20, "t": 55, "b": 70},
    )
    return figure


def render_analytics(data):
    if not data:
        return dbc.Alert("Waiting for Phase 5 analytics artifacts.", color="secondary")
    if data.get("error"):
        return dbc.Alert(data["error"], color="warning")

    churn = data.get("churn", {})
    metrics = churn.get("test_metrics", {})
    survival = data.get("survival", {})
    cox = survival.get("cox_ph", {})
    rsf = survival.get("random_survival_forest", {})
    cards = [
        _metric_card("Snapshot classifier PR-AUC", "{:.3f}".format(metrics.get("pr_auc", 0.0)),
                     "Held-out snapshot-label discrimination"),
        _metric_card("Snapshot classifier ROC-AUC", "{:.3f}".format(metrics.get("roc_auc", 0.0)),
                     "Not a prospective churn forecast"),
        _metric_card("Brier score", "{:.3f}".format(metrics.get("brier_score", 0.0)),
                     "Lower is better; calibration also matters"),
        _metric_card("Cox validation C-index", "{:.3f}".format(cox.get("c_index", 0.0)),
                     "Exploratory survival analysis"),
        _metric_card("RSF validation C-index", "{:.3f}".format(rsf.get("c_index", 0.0)),
                     "Exploratory survival analysis"),
    ]
    candidate_rows = data.get("candidates", {}).get("candidates", [])
    scores = [row["snapshot_churn_probability"] for row in candidate_rows]
    histogram = go.Figure(data=[go.Histogram(x=scores, nbinsx=20)])
    histogram.update_layout(
        title="Validation cohort — snapshot churn-classification scores",
        xaxis_title="Snapshot churn-classification score",
        yaxis_title="Customer count",
        template="plotly_white",
        height=330,
    )
    return html.Div([
        dbc.Alert(
            "Observed-data analytics: scores classify the current Telco snapshot. "
            "They are not validated future-churn forecasts and do not estimate treatment effects.",
            color="info",
        ),
        dbc.Row([dbc.Col(card, xs=12, md=6, xl=4, className="mb-3") for card in cards]),
        dcc.Graph(figure=histogram, config={"displayModeBar": False}),
        html.Small(
            "Survival metrics are exploratory because event dates, account-start dates, "
            "extraction cutoff, and cohort design are unavailable.",
            className="text-muted",
        ),
    ])


def render_results(result):
    if not result:
        return dbc.Alert("No simulation result yet. Configure the inputs and click Simulate.", color="secondary")
    if result.get("error"):
        return dbc.Alert(result["error"], color="danger")

    mode = result.get("mode")
    if mode == "risk_priority":
        selected = result.get("selected_count", 0)
        candidates = result.get("candidate_count", 0)
        cards = [
            _metric_card("Selected", "{:,} / {:,}".format(selected, candidates),
                         "Feasible under budget and capacity"),
            _metric_card("Budget used", "{:,.2f}".format(result.get("budget_used", 0.0)),
                         "Synthetic cost units"),
            _metric_card("Budget remaining", "{:,.2f}".format(result.get("budget_remaining", 0.0)),
                         "Unspent budget"),
            _metric_card("Snapshot score-mass coverage", "{:.1%}".format(
                result.get("snapshot_score_mass_coverage", 0.0)),
                "Share of validation score mass selected"),
        ]
        figure = _bar_figure(
            ["No action", "Random feasible average", "Risk-priority"],
            [
                0.0,
                result.get("mean_random_feasible_score_mass", 0.0),
                result.get("selected_snapshot_score_mass", 0.0),
            ],
            "Score-mass comparison — not treatment benefit",
            "Snapshot score mass",
        )
        warning = (
            "RISK-PRIORITY ONLY — maximizes snapshot churn-classification score mass. "
            "It does not estimate saved churn, treatment benefit, incremental value, or ROI."
        )
    elif mode == "synthetic_benefit":
        comparators = [
            ("Synthetic-truth risk-only", result.get("synthetic_truth_risk_only_baseline", {})),
            ("Greedy approximation", result.get("greedy_approximation", {})),
            ("Synthetic oracle upper bound", result.get("oracle_upper_bound", {})),
        ]
        labels = [label for label, _ in comparators] + ["Random feasible average"]
        values = [
            metrics.get("expected_net_value", 0.0)
            for _, metrics in comparators
        ] + [result.get("random_baseline", {}).get("mean_expected_net_value", 0.0)]
        cards = [
            _metric_card("Candidates", "{:,}".format(result.get("candidate_count", 0)),
                         "Validation cohort"),
            _metric_card("Budget", "{:,.2f}".format(result.get("budget", 0.0)),
                         "Synthetic cost units"),
            _metric_card("Margin-rate assumption", "{:.1%}".format(
                result.get("margin_rate_assumption", 0.0)),
                "User-supplied assumption"),
            _metric_card("Oracle optimality", "Proven" if result.get(
                "oracle_upper_bound", {}).get("optimality_proven") else "Not proven",
                "Only for this known synthetic-truth candidate set"),
            _metric_card("Positive-net-value eligible", "{:,} / {:,}".format(
                result.get("eligibility_summary", {}).get("positive_net_value_eligible_count", 0),
                result.get("candidate_count", 0)),
                "Under the current synthetic assumptions"),
            _metric_card("Median break-even reduction", (
                "{:.1%}".format(result["eligibility_summary"]["break_even_churn_reduction_median"])
                if result.get("eligibility_summary", {}).get("break_even_churn_reduction_median") is not None
                else "n/a"
            ), "Required absolute churn reduction per customer"),
        ]
        figure = _bar_figure(labels, values, "Synthetic scenario strategy comparison",
                             "Synthetic net value units")
        warning = (
            "SYNTHETIC SCENARIO ONLY — p0/p1 are known generated truth and costs/margin "
            "are assumptions. The oracle is an upper-bound diagnostic, not a deployable policy or evidence of real campaign ROI."
        )
    else:
        return dbc.Alert("The API returned an unknown simulation mode.", color="danger")

    report_path = result.get("report_path")
    footer = "Reproducible report: {}".format(report_path) if report_path else ""
    return html.Div([
        dbc.Alert(warning, color="warning"),
        dbc.Row([dbc.Col(card, xs=12, md=6, className="mb-3") for card in cards]),
        dcc.Graph(figure=figure, config={"displayModeBar": False}),
        html.Small(footer, className="text-muted"),
        html.Div("Decision grade: NO · Phase 3 policy: NO-GO", className="small text-muted mt-2"),
    ])


def render_budget_sensitivity(result):
    if not result:
        return dbc.Alert("Choose a budget range and run the sensitivity analysis.", color="secondary")
    if result.get("error"):
        return dbc.Alert(result["error"], color="danger")
    points = result.get("points", [])
    if not points:
        return dbc.Alert("The API returned no budget-sensitivity points.", color="warning")
    mode = result.get("mode")
    if mode == "risk_priority":
        metric = "selected_snapshot_score_mass"
        y_title = "Selected snapshot score mass"
        title = "Risk-priority budget sensitivity"
        warning = (
            "SNAPSHOT SCORE MASS ONLY — this curve is not saved churn, treatment benefit, "
            "incremental value, or ROI."
        )
    elif mode == "synthetic_benefit":
        metric = "expected_net_value"
        y_title = "Synthetic net value units"
        title = "Synthetic scenario budget sensitivity"
        warning = (
            "SYNTHETIC SCENARIO ONLY — p0/p1 are generated truth and margin/costs are assumptions. "
            "These values are not observed profit or campaign ROI."
        )
    else:
        return dbc.Alert("The API returned an unknown sensitivity mode.", color="danger")
    figure = go.Figure(data=[go.Scatter(
        x=[point["budget"] for point in points],
        y=[point[metric] for point in points],
        mode="lines+markers",
        name=y_title,
    )])
    figure.update_layout(
        title=title,
        xaxis_title="Total budget (synthetic cost units)",
        yaxis_title=y_title,
        template="plotly_white",
        height=360,
        margin={"l": 45, "r": 20, "t": 55, "b": 55},
    )
    return html.Div([
        dbc.Alert(warning, color="warning"),
        dcc.Graph(figure=figure, config={"displayModeBar": False}),
        html.Small(
            "Each point is an independently optimized allocation. Costs, cohort, capacity, "
            "and other scenario assumptions are held fixed; only budget changes. "
            "Every solver point must be proven optimal.",
            className="text-muted",
        ),
    ])


def fetch_analytics():
    """Load only the aggregate analytics and local-demo score cohort."""
    churn = requests.get(API_BASE_URL + "/v1/analytics/churn/summary", timeout=5)
    churn.raise_for_status()
    candidates = requests.get(API_BASE_URL + "/v1/analytics/churn/candidates", timeout=5)
    candidates.raise_for_status()
    survival = requests.get(API_BASE_URL + "/v1/analytics/survival/summary", timeout=5)
    survival.raise_for_status()
    return {
        "churn": churn.json(),
        "candidates": candidates.json(),
        "survival": survival.json(),
    }


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.LUX],
    title="EcomOpti — Customer Retention Analytics",
    suppress_callback_exceptions=False,
)
server = app.server

app.layout = dbc.Container([
    dcc.Interval(id="health-interval", interval=HEALTH_INTERVAL_MS, n_intervals=0),
    dcc.Interval(id="job-poll", interval=JOB_POLL_INTERVAL_MS, n_intervals=0, disabled=True),
    dcc.Interval(id="sensitivity-job-poll", interval=JOB_POLL_INTERVAL_MS, n_intervals=0, disabled=True),
    dcc.Store(id="analytics-store"),
    dcc.Store(id="job-store"),
    dcc.Store(id="result-store"),
    dcc.Store(id="sensitivity-job-store"),
    dcc.Store(id="sensitivity-result-store"),
    dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand("EcomOpti | Customer Retention Analytics", className="fw-bold"),
            html.Span("Phase 3: NO-GO", className="badge bg-warning text-dark"),
            html.Span(id="health-indicator", className="ms-3"),
        ]),
        color="dark", dark=True, className="mb-4",
    ),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Budget simulator"),
                dbc.CardBody([
                    dbc.Label("Simulation mode"),
                    dbc.RadioItems(
                        id="simulation-mode",
                        options=[
                            {"label": "Risk-priority", "value": "risk_priority"},
                            {"label": "Synthetic treatment-benefit", "value": "synthetic_benefit"},
                        ],
                        value="risk_priority",
                        inline=False,
                    ),
                    html.Hr(),
                    dbc.Label("Total budget (synthetic cost units)"),
                    dbc.Input(id="budget-input", type="number", min=0.01, value=DEMO_PRESET["budget"], step="any"),
                    html.Div(className="my-2"),
                    dbc.Label("Default intervention cost"),
                    dbc.Input(id="default-cost-input", type="number", min=0, value=DEMO_PRESET["default_intervention_cost"], step="any"),
                    html.Div(className="my-2"),
                    dbc.Label("Maximum customers (optional)"),
                    dbc.Input(id="capacity-input", type="number", min=0, step=1, placeholder="No capacity limit"),
                    html.Div(className="my-2"),
                    dbc.Label("Per-customer cost overrides (optional CSV)"),
                    dbc.Textarea(
                        id="cost-overrides-input",
                        rows=5,
                        placeholder="customerID,treatment_cost\nID-001,12.5\nID-002,8.0",
                    ),
                    html.Div(className="my-2"),
                    html.Div(id="margin-control", children=[
                        dbc.Label("Synthetic margin-rate assumption"),
                        dcc.Slider(
                            id="margin-input", min=0, max=1, step=0.05, value=DEMO_PRESET["margin_rate"],
                            marks={0: "0%", 0.25: "25%", 0.5: "50%", 0.75: "75%", 1: "100%"},
                            tooltip={"placement": "bottom", "always_visible": True},
                        ),
                    ]),
                    html.Div(className="my-3"),
                    dbc.Button("Simulate", id="run-simulation", color="primary", className="w-100"),
                    html.Small(
                        "Demo preset: 50% margin, 0.50 intervention cost, and 100 budget. "
                        "These are hypothetical assumptions, not measured economics.",
                        className="text-muted d-block mt-2",
                    ),
                    html.Div(id="input-summary", className="small text-muted mt-2"),
                    html.Hr(),
                    html.H6("Budget sensitivity"),
                    dbc.Label("Minimum budget"),
                    dbc.Input(id="sensitivity-min-budget", type="number", min=0.01, value=DEMO_PRESET["sensitivity_budget_min"], step="any"),
                    html.Div(className="my-2"),
                    dbc.Label("Maximum budget"),
                    dbc.Input(id="sensitivity-max-budget", type="number", min=0.02, value=DEMO_PRESET["sensitivity_budget_max"], step="any"),
                    html.Div(className="my-2"),
                    dbc.Label("Number of budget points (3–11)"),
                    dbc.Input(id="sensitivity-points", type="number", min=3, max=11, step=1, value=DEMO_PRESET["sensitivity_budget_points"]),
                    dbc.Button(
                        "Run budget sensitivity",
                        id="run-budget-sensitivity",
                        color="secondary",
                        outline=True,
                        className="w-100 mt-3",
                    ),
                    html.Div(id="sensitivity-input-summary", className="small text-muted mt-2"),
                ]),
            ], className="shadow-sm mb-3"),
            dbc.Alert([
                html.Strong("Evidence boundary: "),
                "Snapshot scores are not future forecasts or treatment effects. Synthetic p0/p1 "
                "results are hypothetical. Neither mode is approved for real campaign decisions.",
            ], color="warning"),
        ], lg=4),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Observed-data analytics"),
                dbc.CardBody(html.Div(id="analytics-content")),
            ], className="shadow-sm mb-3"),
            dbc.Card([
                dbc.CardHeader("Simulation result"),
                dbc.CardBody([
                    html.Div(id="status-message"),
                    html.Div(id="simulation-results"),
                ]),
            ], className="shadow-sm mb-3"),
            dbc.Card([
                dbc.CardHeader("Budget sensitivity"),
                dbc.CardBody([
                    html.Div(id="sensitivity-status-message"),
                    html.Div(id="budget-sensitivity-results"),
                ]),
            ], className="shadow-sm mb-3"),
        ], lg=8),
    ]),
    dbc.Card([
        dbc.CardHeader("Scope and limitations"),
        dbc.CardBody(html.Ul([
            html.Li("The Telco classifier predicts the current snapshot Churn label, not future churn."),
            html.Li("Telco survival analysis remains exploratory because the source lacks longitudinal event timing and cohort design."),
            html.Li("Risk-priority optimizes score mass only; it does not estimate intervention effectiveness."),
            html.Li("Synthetic-benefit mode uses known generated p0/p1 truth and user-supplied costs/margin assumptions."),
            html.Li("The synthetic oracle is an upper-bound diagnostic, not a deployable strategy."),
            html.Li("No CRM export or campaign launch; local-only, single-user demo with no public deployment."),
        ])),
    ], className="mb-4"),
], fluid=True)


@app.callback(
    Output("health-indicator", "children"),
    Input("health-interval", "n_intervals"),
)
def check_health(_n):
    try:
        live = requests.get(API_BASE_URL + "/v1/health/live", timeout=3)
        ready = requests.get(API_BASE_URL + "/v1/health/ready", timeout=3)
        if live.ok and ready.ok:
            state = ready.json()
            if state.get("status") == "ready":
                return html.Span("API and artifacts ready", className="text-success")
            return html.Span("API online · readiness: {}".format(state.get("status")),
                             className="text-warning")
    except requests.RequestException:
        pass
    return html.Span("API offline", className="text-danger")


@app.callback(
    Output("analytics-store", "data"),
    Output("analytics-content", "children"),
    Input("health-interval", "n_intervals"),
)
def refresh_analytics(_n):
    try:
        data = fetch_analytics()
        return data, render_analytics(data)
    except (requests.RequestException, ValueError, KeyError) as exc:
        data = {"error": "Analytics unavailable: {}".format(exc)}
        return data, render_analytics(data)


@app.callback(
    Output("margin-control", "style"),
    Input("simulation-mode", "value"),
)
def toggle_margin_control(mode):
    return {} if mode == "synthetic_benefit" else {"display": "none"}


@app.callback(
    Output("input-summary", "children"),
    Input("simulation-mode", "value"),
    Input("budget-input", "value"),
    Input("default-cost-input", "value"),
    Input("capacity-input", "value"),
)
def show_assumptions(mode, budget, default_cost, capacity):
    if budget is None or default_cost is None:
        return ""
    mode_label = "Risk-priority" if mode == "risk_priority" else "Synthetic treatment-benefit"
    capacity_text = "No capacity limit" if capacity in (None, "") else "Capacity: {}".format(capacity)
    return "{} · Budget: {:,.2f} · Default cost: {:,.2f} · {}".format(
        mode_label, float(budget), float(default_cost), capacity_text
    )


@app.callback(
    Output("job-store", "data"),
    Output("result-store", "data"),
    Output("job-poll", "disabled"),
    Output("status-message", "children"),
    Input("run-simulation", "n_clicks"),
    State("simulation-mode", "value"),
    State("budget-input", "value"),
    State("default-cost-input", "value"),
    State("capacity-input", "value"),
    State("margin-input", "value"),
    State("cost-overrides-input", "value"),
    State("analytics-store", "data"),
    prevent_initial_call=True,
)
def start_simulation(n_clicks, mode, budget, default_cost, capacity, margin, cost_csv, analytics):
    if not n_clicks:
        return no_update, no_update, no_update, no_update
    try:
        candidate_ids = [
            row["customer_id"]
            for row in (analytics or {}).get("candidates", {}).get("candidates", [])
        ]
        endpoint, payload = build_simulation_payload(
            mode, budget, default_cost, capacity, margin, cost_csv or "", candidate_ids
        )
        response = requests.post(API_BASE_URL + endpoint, json=payload, timeout=10)
        response.raise_for_status()
        job = response.json()
        job["status_url"] = API_BASE_URL + job["status_url"]
        return job, None, False, dbc.Alert(
            "Simulation queued. Job ID: {}".format(job["job_id"]), color="info"
        )
    except (ValueError, requests.RequestException, KeyError) as exc:
        message = "Could not start simulation: {}".format(exc)
        return None, {"error": message}, True, dbc.Alert(message, color="danger")


@app.callback(
    Output("result-store", "data", allow_duplicate=True),
    Output("job-poll", "disabled", allow_duplicate=True),
    Output("status-message", "children", allow_duplicate=True),
    Input("job-poll", "n_intervals"),
    State("job-store", "data"),
    prevent_initial_call=True,
)
def poll_simulation(_n_intervals, job):
    if not job or not job.get("status_url"):
        return no_update, True, no_update
    try:
        response = requests.get(job["status_url"], timeout=5)
        response.raise_for_status()
        current = response.json()
        status = current.get("status")
        if status in {"queued", "running"}:
            return no_update, False, dbc.Alert("Simulation {}…".format(status), color="info")
        if status == "completed":
            return current.get("result"), True, dbc.Alert("Simulation completed.", color="success")
        error = current.get("error", "Simulation failed.")
        return {"error": error}, True, dbc.Alert(error, color="danger")
    except requests.RequestException as exc:
        message = "Could not retrieve job status: {}".format(exc)
        return {"error": message}, True, dbc.Alert(message, color="danger")


@app.callback(
    Output("simulation-results", "children"),
    Input("result-store", "data"),
)
def update_results(result):
    return render_results(result)


@app.callback(
    Output("sensitivity-input-summary", "children"),
    Input("sensitivity-min-budget", "value"),
    Input("sensitivity-max-budget", "value"),
    Input("sensitivity-points", "value"),
)
def show_sensitivity_assumptions(minimum, maximum, points):
    if minimum is None or maximum is None or points is None:
        return ""
    return "Budget range: {:,.2f}–{:,.2f} · {} optimization points".format(
        float(minimum), float(maximum), points
    )


@app.callback(
    Output("sensitivity-job-store", "data"),
    Output("sensitivity-result-store", "data"),
    Output("sensitivity-job-poll", "disabled"),
    Output("sensitivity-status-message", "children"),
    Input("run-budget-sensitivity", "n_clicks"),
    State("simulation-mode", "value"),
    State("sensitivity-min-budget", "value"),
    State("sensitivity-max-budget", "value"),
    State("sensitivity-points", "value"),
    State("default-cost-input", "value"),
    State("capacity-input", "value"),
    State("margin-input", "value"),
    State("cost-overrides-input", "value"),
    State("analytics-store", "data"),
    prevent_initial_call=True,
)
def start_budget_sensitivity(
    n_clicks, mode, minimum, maximum, points, default_cost,
    capacity, margin, cost_csv, analytics,
):
    if not n_clicks:
        return no_update, no_update, no_update, no_update
    try:
        candidate_ids = [
            row["customer_id"]
            for row in (analytics or {}).get("candidates", {}).get("candidates", [])
        ]
        endpoint, payload = build_budget_sensitivity_payload(
            mode, minimum, maximum, points, default_cost, capacity,
            margin, cost_csv or "", candidate_ids,
        )
        response = requests.post(API_BASE_URL + endpoint, json=payload, timeout=10)
        response.raise_for_status()
        job = response.json()
        job["status_url"] = API_BASE_URL + job["status_url"]
        return job, None, False, dbc.Alert(
            "Budget-sensitivity job queued. Job ID: {}".format(job["job_id"]),
            color="info",
        )
    except (ValueError, requests.RequestException, KeyError) as exc:
        message = "Could not start budget sensitivity: {}".format(exc)
        return None, {"error": message}, True, dbc.Alert(message, color="danger")


@app.callback(
    Output("sensitivity-result-store", "data", allow_duplicate=True),
    Output("sensitivity-job-poll", "disabled", allow_duplicate=True),
    Output("sensitivity-status-message", "children", allow_duplicate=True),
    Input("sensitivity-job-poll", "n_intervals"),
    State("sensitivity-job-store", "data"),
    prevent_initial_call=True,
)
def poll_budget_sensitivity(_n_intervals, job):
    if not job or not job.get("status_url"):
        return no_update, True, no_update
    try:
        response = requests.get(job["status_url"], timeout=5)
        response.raise_for_status()
        current = response.json()
        status = current.get("status")
        if status in {"queued", "running"}:
            return no_update, False, dbc.Alert(
                "Budget sensitivity {}…".format(status), color="info"
            )
        if status == "completed":
            return current.get("result"), True, dbc.Alert(
                "Budget sensitivity completed.", color="success"
            )
        error = current.get("error", "Budget-sensitivity analysis failed.")
        return {"error": error}, True, dbc.Alert(error, color="danger")
    except requests.RequestException as exc:
        message = "Could not retrieve budget-sensitivity status: {}".format(exc)
        return {"error": message}, True, dbc.Alert(message, color="danger")


@app.callback(
    Output("budget-sensitivity-results", "children"),
    Input("sensitivity-result-store", "data"),
)
def update_budget_sensitivity(result):
    return render_budget_sensitivity(result)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("ECOMOPTI_DASHBOARD_PORT", "8050")),
        debug=False,
        dev_tools_hot_reload=False,
    )
