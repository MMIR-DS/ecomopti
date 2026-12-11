#!/usr/bin/env python3
"""Start the Phase 5 API on loopback for local demonstration only."""
import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    # The project uses a src/ layout. Add it before Uvicorn imports the app so
    # lazy imports such as ecomopti.phase4.engine resolve outside CI as well.
    source_root = str(Path(__file__).resolve().parent / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)

    host = os.getenv("ECOMOPTI_API_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise SystemExit("Phase 5 is a local-only demo; ECOMOPTI_API_HOST must be loopback.")
    port = int(os.getenv("ECOMOPTI_API_PORT", "8000"))
    uvicorn.run(
        "ecomopti.phase5.main:app",
        host=host,
        port=port,
        workers=1,
        reload=False,
        proxy_headers=False,
        log_level=os.getenv("LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
