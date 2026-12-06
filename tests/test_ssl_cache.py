"""The default SSL context is built once (on Windows each one cost ~0.3 s, paid by every HTTP client)."""

from __future__ import annotations

import ssl

import httpx

import localmesh  # noqa: F401  (installs the cache)
from localmesh import _ssl_cache


def test_clients_share_one_default_context_and_other_settings_pass_through(monkeypatch) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    assert _ssl_cache.install() is True  # idempotent
    a, b = httpx.Client(), httpx.Client()
    ctx_a = a._transport._pool._ssl_context
    ctx_b = b._transport._pool._ssl_context
    assert ctx_a is ctx_b and isinstance(ctx_a, ssl.SSLContext) and ctx_a.verify_mode == ssl.CERT_REQUIRED
    insecure = httpx.Client(verify=False)._transport._pool._ssl_context
    assert insecure is not ctx_a and insecure.verify_mode == ssl.CERT_NONE
