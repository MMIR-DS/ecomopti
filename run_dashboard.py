#!/usr/bin/env python3
"""Launch the Phase 6 dashboard on loopback after checking API liveness."""
import os
import subprocess
import sys

import requests


def main() -> None:
    api_url = os.getenv("ECOMOPTI_API_URL", "http://127.0.0.1:8000").rstrip("/")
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
