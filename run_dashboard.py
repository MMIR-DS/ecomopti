#!/usr/bin/env python3
"""Launch the Phase 6 dashboard after validating its local API endpoint."""
import os
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ecomopti.phase6.url_validation import validate_local_api_url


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
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(ROOT / "src"), env.get("PYTHONPATH", "")) if value
    )
    command = [sys.executable, "-m", "ecomopti.phase6.app"]
    try:
        subprocess.run(command, check=True, env=env, cwd=ROOT)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
