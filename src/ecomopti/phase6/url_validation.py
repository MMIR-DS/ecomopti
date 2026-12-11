"""Shared validation for the local-only Phase 6 API origin."""

import ipaddress
from urllib.parse import urlparse


def validate_local_api_url(value: str) -> str:
    """Accept only an HTTP loopback origin with no credentials or URL suffix."""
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
