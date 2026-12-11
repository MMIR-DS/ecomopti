"""HTTP smoke test for the local-only Dash interface (no browser driver)."""


def test_dashboard_serves_expected_layout():
    from ecomopti.phase6 import app as dashboard

    client = dashboard.app.server.test_client()
    response = client.get("/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "run-simulation" in html
    assert "EcomOpti | Engineering Simulation" in html
    assert "Phase 3: NO-GO" in html
    assert "Scope and limitations" in html
    assert "No customer-level target list" in html
