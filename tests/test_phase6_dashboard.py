from types import SimpleNamespace

import pytest

import run_dashboard as dashboard_launcher
from ecomopti.phase6 import app as dashboard


def test_dashboard_serves_layout_and_has_no_customer_export_surface():
    client = dashboard.server.test_client()
    assert client.get("/").status_code == 200
    response = client.get("/_dash-layout")
    assert response.status_code == 200
    layout = response.get_data(as_text=True).lower()
    assert "download full csv" not in layout
    assert '"id":"btn-dl"' not in layout
    assert '"id":"opt-model"' not in layout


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


def test_payload_requires_finite_positive_budget_and_explicit_margin():
    assert dashboard.build_simulation_payload(2500, 0.25) == {
        "split": "val",
        "budget": 2500.0,
        "margin_rate": 0.25,
    }
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload(float("inf"), 0.25)
    with pytest.raises(ValueError):
        dashboard.build_simulation_payload(100, 1.2)


def test_start_callback_posts_only_synthetic_phase4_request(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, payload=json, timeout=timeout)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"job_id": "a" * 32, "status": "queued"},
        )

    monkeypatch.setattr(dashboard.requests, "post", fake_post)
    job, result, poll_disabled, message = dashboard.start_simulation(1, 3000, 0.3)
    assert captured["url"].endswith("/phase4/simulations")
    assert captured["payload"] == {
        "split": "val", "budget": 3000.0, "margin_rate": 0.3
    }
    assert job["job_id"] == "a" * 32
    assert result is None
    assert poll_disabled is False


def test_poll_callback_returns_only_aggregate_result(monkeypatch):
    aggregate = {
        "status": "ENGINEERING_SIMULATION_COMPLETE",
        "decision_grade": False,
        "phase3_policy_status": "NO_GO",
        "value_unit": "synthetic_value_unit",
        "risk_only_baseline": {"selected_count": 4, "expected_net_value": 12.0},
        "greedy_approximation": {"selected_count": 3, "expected_net_value": 14.0},
        "oracle_upper_bound": {"selected_count": 5, "expected_net_value": 20.0},
        "random_baseline": {"mean_expected_net_value": 2.0},
    }

    def fake_get(url, timeout):
        assert url.endswith("/jobs/" + "b" * 32)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"status": "completed", "result": aggregate},
        )

    monkeypatch.setattr(dashboard.requests, "get", fake_get)
    result, poll_disabled, message = dashboard.poll_simulation(
        1, {"job_id": "b" * 32}
    )
    assert result == aggregate
    assert poll_disabled is True


def test_results_are_labeled_as_synthetic_not_roi_or_profit():
    result = {
        "risk_only_baseline": {"selected_count": 1, "expected_net_value": 3.0, "total_cost": 2.0},
        "greedy_approximation": {"selected_count": 1, "expected_net_value": 4.0, "total_cost": 2.0},
        "oracle_upper_bound": {"selected_count": 1, "expected_net_value": 5.0, "total_cost": 2.0, "optimality_proven": True},
        "random_baseline": {"mean_expected_net_value": 1.0},
    }
    rendered = str(dashboard.render_results(result)).lower()
    assert "engineering simulation only" in rendered
    assert "synthetic value units" in rendered
    assert "$" not in rendered
    assert "simulated roi" not in rendered
    assert "net profit" not in rendered


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
    ],
)
def test_dashboard_launcher_accepts_loopback_origins(url):
    assert dashboard_launcher.validate_local_api_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8000",
        "https://localhost:8000",
        "http://localhost:8000/api",
        "http://user:pass@localhost:8000",
    ],
)
def test_dashboard_launcher_rejects_nonlocal_or_nonorigin_urls(url):
    with pytest.raises(ValueError):
        dashboard_launcher.validate_local_api_url(url)


def test_dashboard_launcher_rejects_remote_url_before_network_request(monkeypatch):
    monkeypatch.setenv("ECOMOPTI_API_URL", "http://example.com:8000")

    def unexpected_request(*args, **kwargs):
        pytest.fail("launcher attempted a network request before URL validation")

    monkeypatch.setattr(dashboard_launcher.requests, "get", unexpected_request)
    with pytest.raises(SystemExit, match="loopback"):
        dashboard_launcher.main()
