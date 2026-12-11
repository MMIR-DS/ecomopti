#!/usr/bin/env python3
"""Launch the Phase 6 dashboard after validating its local API endpoint."""
import ipaddress
import os
import subprocess
import sys
from urllib.parse import urlparse

import requests


def validate_local_api_url(value: str) -> str:
    """Accept only an HTTP loopback origin; reject paths and URL credentials."""
    parsed = urlparse(value)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("ECOMOPTI_API_URL must be a plain HTTP loopback origin.")
    try:
        loopback = ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        loopback = parsed.hostname.lower() == "localhost"
    if not loopback:
        raise ValueError("ECOMOPTI_API_URL must resolve to a loopback host.")
    return value.rstrip("/")


def main() -> None:
    try:
        api_url = validate_local_api_url(
            os.getenv("ECOMOPTI_API_URL", "http://127.0.0.1:8000")
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    try:
        live = requests.get(api_url + "/health/live", timeout=3)
        live.raise_for_status()
    except requests.RequestException as exc:
        raise SystemExit(
            "Phase 5 API is not reachable on its local endpoint. Start it with python run_api.py. "
            f"Details: {exc}"
        )

    env = os.environ.copy()
    env["ECOMOPTI_API_URL"] = api_url
    command = [sys.executable, "src/ecomopti/phase6/app.py"]
    try:
        subprocess.run(command, check=True, env=env)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
