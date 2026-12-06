"""Timeouts for the small status probes LocalMesh sends to the services around it.

A service on this machine that is switched off (the alternate chat model, an Ollama that was removed, a paused
image worker) refuses the connection. On Windows a refused connection to localhost is retried by the system for
about two seconds before it fails, so every probe of a stopped local service waited out its whole timeout, and
`/health` (polled by peers before each step, and by the web app) took about three seconds when not cached.
A local service that is running accepts within a millisecond: a short connect timeout costs nothing there.
"""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

_LOOPBACK = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
LOOPBACK_CONNECT_S = 0.25


def probe_timeout(url: str, total_s: float) -> httpx.Timeout:
    """`total_s` for the answer; a short connect timeout when the service is on this machine."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        host = ""
    return httpx.Timeout(total_s, connect=min(total_s, LOOPBACK_CONNECT_S)) if host in _LOOPBACK else httpx.Timeout(total_s)
