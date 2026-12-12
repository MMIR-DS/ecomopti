import pytest
from types import SimpleNamespace

import run_dashboard as dashboard_launcher
from ecomopti.phase6 import app as dashboard


def test_dashboard_serves_layout_and_has_no_customer_export_surface():
    client = dashboard.server.test_client()
    assert client.get("/").status_code == 200
    response = client.get("/_dash-layout")
    assert response.status_code == 200
    layout = response.get_data(as_text=True).lower()
    assert "customer retention analytics" in layout
    assert "risk-priority" in layout
    assert "synthetic treatment-benefit" in layout
    assert "customerid,treatment_cost" in layout
    assert "download full csv" not in layout
    assert "crm export" in layout


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
    ],
)
def test_loopback_api_urls_are_accepted(url):
    assert dashboard.validate_local_api_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost:8000",
        "http://example.com:8000",
        "http://192.0.2.5:8000",
    ],
)
def test_non_loopback_api_urls_are_rejected(url):
    with pytest.raises(ValueError):
        dashboard.validate_local_api_url(url)


def test_cost_override_parser_accepts_sparse_valid_rows():
    parsed = dashboard.parse_cost_overrides(
        "customerID,treatment_cost\nC1,12.5\nC2,7",
        candidate_ids=["C1", "C2", "C3"],
    )
    assert parsed == {"C1": 12.5, "C2": 7.0}


@pytest.mark.parametrize(
    "csv_text",
    [
        "id,cost\nC1,2",
        "customerID,treatment_cost\nC1,-1",
        "customerID,treatment_cost\nC1,nan",
        "customerID,treatment_cost\nC1,2\nC1,3",
        "customerID,treatment_cost\nUNKNOWN,2",
    ],
)
def test_cost_override_parser_rejects_invalid_or_unknown_rows(csv_text):
    with pytest.raises(ValueError):
        dashboard.parse_cost_overrides(csv_text, candidate_ids=["C1", "C2"])


def test_risk_priority_payload_has_no_margin_assumption():
    endpoint, payload = dashboard.build_simulation_payload(
        "risk_priority", 2500, 10, 100, None,
        "customerID,treatment_cost\nC1,12.5", ["C1", "C2"],
    )
    assert endpoint == "/v1/simulations/risk-priority"
    assert payload == {
        "split": "val",
        "budget": 2500.0,
        "default_intervention_cost": 10.0,
        "cost_overrides": {"C1": 12.5},
        "max_customers": 100,
    }
    assert "margin_rate" not in payload


def test_synthetic_benefit_payload_requires_explicit_margin_assumption():
    endpoint, payload = dashboard.build_simulation_payload(
        "synthetic_benefit", 3000, 8, None, 0.25, "", []
    )
    assert endpoint == "/v1/simulations/synthetic-benefit"
    assert payload["margin_rate"] == 0.25
    assert payload["cost_overrides"] == {}


def test_payload_rejects_invalid_numeric_inputs():
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload("risk_priority", float("inf"), 10)
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload("risk_priority", 100, -1)
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload("synthetic_benefit", 100, 2, margin_rate=1.2)
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload("risk_priority", 100, 2, max_customers=1.5)


def test_start_callback_posts_v1_request_and_queues_job(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, payload=json, timeout=timeout)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "job_id": "a" * 32,
                "status": "queued",
                "status_url": "/v1/jobs/" + "a" * 32,
            },
        )

    monkeypatch.setattr(dashboard.requests, "post", fake_post)
    analytics = {"candidates": {"candidates": [
        {"customer_id": "C1", "snapshot_churn_probability": 0.8}
    ]}}
    job, result, poll_disabled, message = dashboard.start_simulation(
        1, "synthetic_benefit", 3000, 10, 20, 0.3,
        "customerID,treatment_cost\nC1,12.5", analytics,
    )
    assert captured["url"].endswith("/v1/simulations/synthetic-benefit")
    assert captured["payload"]["cost_overrides"] == {"C1": 12.5}
    assert captured["payload"]["margin_rate"] == 0.3
    assert job["job_id"] == "a" * 32
    assert job["status_url"].endswith("/v1/jobs/" + "a" * 32)
    assert result is None
    assert poll_disabled is False


def test_poll_callback_returns_completed_aggregate_result(monkeypatch):
    aggregate = {
        "mode": "risk_priority",
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "selected_count": 4,
        "selected_snapshot_score_mass": 1.4,
        "snapshot_score_mass_coverage": 0.3,
    }

    def fake_get(url, timeout):
        assert url.endswith("/v1/jobs/" + "b" * 32)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"status": "completed", "result": aggregate},
        )

    monkeypatch.setattr(dashboard.requests, "get", fake_get)
    result, poll_disabled, message = dashboard.poll_simulation(
        1, {"status_url": "http://127.0.0.1:8000/v1/jobs/" + "b" * 32}
    )
    assert result == aggregate
    assert poll_disabled is True


def test_render_risk_priority_labels_score_mass_not_treatment_benefit():
    rendered = str(dashboard.render_results({
        "mode": "risk_priority",
        "candidate_count": 100,
        "selected_count": 20,
        "budget_used": 200,
        "budget_remaining": 50,
        "snapshot_score_mass_coverage": 0.35,
        "selected_snapshot_score_mass": 12.5,
        "mean_random_feasible_score_mass": 8.2,
    })).lower()
    assert "risk-priority only" in rendered
    assert "does not estimate saved churn" in rendered
    assert "snapshot score mass" in rendered


def test_render_synthetic_benefit_labels_all_values_synthetic():
    rendered = str(dashboard.render_results({
        "mode": "synthetic_benefit",
        "candidate_count": 100,
        "budget": 500,
        "margin_rate_assumption": 0.25,
        "synthetic_truth_risk_only_baseline": {"expected_net_value": 2.0},
        "greedy_approximation": {"expected_net_value": 4.0},
        "oracle_upper_bound": {"expected_net_value": 5.0, "optimality_proven": True},
        "random_baseline": {"mean_expected_net_value": 1.0},
    })).lower()
    assert "synthetic scenario only" in rendered
    assert "known generated truth" in rendered
    assert "upper-bound diagnostic" in rendered
    assert "roi" in rendered


def test_dashboard_launcher_accepts_loopback_origins():
    assert dashboard_launcher.validate_local_api_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000"


def test_dashboard_launcher_rejects_remote_url_before_network_request(monkeypatch):
    monkeypatch.setenv("ECOMOPTI_API_URL", "http://example.com:8000")

    def unexpected_request(*args, **kwargs):
        pytest.fail("launcher attempted a network request before URL validation")

    monkeypatch.setattr(dashboard_launcher.requests, "get", unexpected_request)
    with pytest.raises(SystemExit, match="loopback"):
        dashboard_launcher.main()


def test_budget_sensitivity_payload_keeps_scenario_assumptions_fixed():
    endpoint, payload = dashboard.build_budget_sensitivity_payload(
        "risk_priority", 500, 2500, 5, 10, 100, None,
        "customerID,treatment_cost\nC1,12.5", ["C1", "C2"],
    )
    assert endpoint == "/v1/simulations/budget-sensitivity"
    assert payload == {
        "mode": "risk_priority",
        "budget_min": 500.0,
        "budget_max": 2500.0,
        "budget_points": 5,
        "default_intervention_cost": 10.0,
        "cost_overrides": {"C1": 12.5},
        "max_customers": 100,
    }


def test_synthetic_budget_sensitivity_payload_includes_margin_assumption():
    endpoint, payload = dashboard.build_budget_sensitivity_payload(
        "synthetic_benefit", 500, 2500, 7, 10, None, 0.25, "", [],
    )
    assert endpoint == "/v1/simulations/budget-sensitivity"
    assert payload["margin_rate"] == 0.25
    assert payload["mode"] == "synthetic_benefit"


@pytest.mark.parametrize(
    "minimum,maximum,points",
    [(0, 100, 5), (200, 100, 5), (100, 200, 2), (100, 200, 12), (100, 200, 3.5)],
)
def test_budget_sensitivity_payload_rejects_invalid_ranges(minimum, maximum, points):
    with pytest.raises(ValueError):
        dashboard.build_budget_sensitivity_payload(
            "risk_priority", minimum, maximum, points, 10,
        )


def test_render_budget_sensitivity_uses_correct_evidence_labels():
    risk = str(dashboard.render_budget_sensitivity({
        "mode": "risk_priority",
        "points": [
            {"budget": 100, "selected_snapshot_score_mass": 2.0},
            {"budget": 200, "selected_snapshot_score_mass": 3.0},
        ],
    })).lower()
    assert "snapshot score mass only" in risk
    assert "not saved churn" in risk

    synthetic = str(dashboard.render_budget_sensitivity({
        "mode": "synthetic_benefit",
        "points": [
            {"budget": 100, "expected_net_value": 2.0},
            {"budget": 200, "expected_net_value": 3.0},
        ],
    })).lower()
    assert "synthetic scenario only" in synthetic
    assert "not observed profit" in synthetic


def test_dashboard_layout_exposes_budget_sensitivity_controls():
    response = dashboard.server.test_client().get("/_dash-layout")
    layout = response.get_data(as_text=True).lower()
    assert "budget sensitivity" in layout
    assert "run budget sensitivity" in layout


def test_start_budget_sensitivity_posts_bounded_grid(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, payload=json, timeout=timeout)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "job_id": "c" * 32,
                "status": "queued",
                "status_url": "/v1/jobs/" + "c" * 32,
            },
        )

    monkeypatch.setattr(dashboard.requests, "post", fake_post)
    analytics = {"candidates": {"candidates": [
        {"customer_id": "C1", "snapshot_churn_probability": 0.8}
    ]}}
    job, result, poll_disabled, message = dashboard.start_budget_sensitivity(
        1, "risk_priority", 500, 2500, 5, 10, 20, 0.25,
        "customerID,treatment_cost\nC1,12.5", analytics,
    )
    assert captured["url"].endswith("/v1/simulations/budget-sensitivity")
    assert captured["payload"]["budget_points"] == 5
    assert captured["payload"]["cost_overrides"] == {"C1": 12.5}
    assert captured["payload"]["mode"] == "risk_priority"
    assert job["job_id"] == "c" * 32
    assert result is None
    assert poll_disabled is False


def _find_component_props(node, component_id):
    if isinstance(node, dict):
        props = node.get("props", {})
        if isinstance(props, dict) and props.get("id") == component_id:
            return props
        for value in node.values():
            found = _find_component_props(value, component_id)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_component_props(value, component_id)
            if found is not None:
                return found
    return None


def test_currency_inputs_accept_ordinary_decimal_values():
    layout = dashboard.server.test_client().get("/_dash-layout").get_json()
    for component_id in (
        "budget-input",
        "default-cost-input",
        "sensitivity-min-budget",
        "sensitivity-max-budget",
    ):
        props = _find_component_props(layout, component_id)
        assert props is not None
        assert props["step"] == "any"


def test_dashboard_launcher_runs_app_as_package_module(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        dashboard_launcher.requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(raise_for_status=lambda: None),
    )

    def fake_run(command, check, env, cwd):
        captured.update(command=command, env=env, cwd=cwd)

    monkeypatch.setattr(dashboard_launcher.subprocess, "run", fake_run)
    dashboard_launcher.main()

    assert captured["command"][1:3] == ["-m", "ecomopti.phase6.app"]
    assert str(dashboard_launcher.ROOT / "src") in captured["env"]["PYTHONPATH"].split(
        dashboard_launcher.os.pathsep
    )
    assert captured["cwd"] == dashboard_launcher.ROOT



def test_demo_preset_is_explicitly_nontrivial_and_synthetic():
    assert dashboard.DEMO_PRESET == {
        "budget": 100.0,
        "default_intervention_cost": 0.50,
        "margin_rate": 0.50,
        "sensitivity_budget_min": 25.0,
        "sensitivity_budget_max": 250.0,
        "sensitivity_budget_points": 7,
    }


def test_synthetic_benefit_results_render_break_even_and_eligible_count():
    rendered = str(dashboard.render_results({
        "mode": "synthetic_benefit",
        "candidate_count": 1056,
        "budget": 100.0,
        "margin_rate_assumption": 0.5,
        "eligibility_summary": {
            "positive_net_value_eligible_count": 120,
            "positive_net_value_eligible_share": 120 / 1056,
            "break_even_churn_reduction_median": 0.025,
        },
        "synthetic_truth_risk_only_baseline": {"expected_net_value": 2.0},
        "greedy_approximation": {"expected_net_value": 4.0},
        "oracle_upper_bound": {"expected_net_value": 5.0, "optimality_proven": True},
        "random_baseline": {"mean_expected_net_value": 1.0},
    })).lower()
    assert "positive-net-value eligible" in rendered
    assert "median break-even reduction" in rendered
    assert "2.5%" in rendered
