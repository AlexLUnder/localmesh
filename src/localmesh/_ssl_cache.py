"""Load the trusted certificates once, not on every HTTP client.

httpx builds a new SSL context (and reads certifi's CA bundle) for every `httpx.Client`, and every module-level
`httpx.get/post/stream` call creates a client. On Windows reading the bundle takes about 0.3 s (4 ms on Linux),
so each status probe, each request to the chat model and each mesh call paid it: on gpu-node LocalMesh added about
0.3-0.6 s to every chat and its /health took 1-3 s. The default context (verify=True, no client certificate,
no SSL_CERT_FILE/SSL_CERT_DIR override) is built once and shared; anything else goes to httpx unchanged.
An SSLContext is safe to share between threads once configured.
"""

from __future__ import annotations

import os
import threading

_lock = threading.Lock()
_shared = None


def install() -> bool:
    """Patch httpx's context factory with a cached default. Returns False when httpx's layout is unknown."""
    try:
        import httpx._config as cfg
        import httpx._transports.default as transports
    except ImportError:
        return False
    original = getattr(cfg, "create_ssl_context", None)
    if original is None or getattr(original, "_localmesh_cached", False):
        return original is not None

    def create_ssl_context(verify=True, cert=None, trust_env=True, *args, **kwargs):
        global _shared
        default = verify is True and cert is None and not args and not kwargs and not (
            trust_env and (os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR")))
        if not default:
            return original(verify, cert, trust_env, *args, **kwargs)
        if _shared is None:
            with _lock:
                if _shared is None:
                    _shared = original(verify, cert, trust_env)
        return _shared

    create_ssl_context._localmesh_cached = True  # type: ignore[attr-defined]
    cfg.create_ssl_context = create_ssl_context
    if getattr(transports, "create_ssl_context", None) is original:
        transports.create_ssl_context = create_ssl_context
    return True


install()
