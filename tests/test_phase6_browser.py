"""Real-browser smoke test for the local-only Dash interface."""


def test_dashboard_renders_in_a_real_browser(dash_duo):
    from ecomopti.phase6 import app as dashboard

    dash_duo.start_server(dashboard.app)
    dash_duo.wait_for_element("#run-simulation", timeout=15)

    body_text = dash_duo.find_element("body").text
    assert "EcomOpti | Engineering Simulation" in body_text
    assert "Phase 3: NO-GO" in body_text
    assert "Scope and limitations" in body_text
    assert "No customer-level target list" in body_text
