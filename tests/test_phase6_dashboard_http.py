"""HTTP smoke test for the local-only Dash interface (no browser driver)."""

import json


def test_dashboard_serves_expected_layout():
    from ecomopti.phase6 import app as dashboard

    client = dashboard.app.server.test_client()
    page = client.get("/")
    layout_response = client.get("/_dash-layout")

    assert page.status_code == 200
    assert layout_response.status_code == 200
    layout = json.dumps(layout_response.get_json())
    assert "run-simulation" in layout
    assert "EcomOpti | Engineering Simulation" in layout
    assert "Phase 3: NO-GO" in layout
    assert "Scope and limitations" in layout
    assert "No customer-level target list" in layout
