"""Shared loopback-safe HTTP client helpers (bypasses HTTP_PROXY for local engines)."""

from __future__ import annotations

import urllib.parse
import urllib.request
from typing import Any

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))


def is_loopback_host(host: str | None) -> bool:
    """Return True if `host` refers to the local loopback interface."""
    return (host or "").strip().lower() in _LOOPBACK_HOSTS


def urlopen_direct_if_local(
    req: str | urllib.request.Request,
    timeout: float = 2.0,
) -> Any:
    """Open an http/https URL, bypassing ambient HTTP_PROXY env vars for localhost targets."""
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if is_loopback_host(parsed.hostname):
        return DIRECT_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)
