"""Access-token helpers shared by the CLI entry points (serve / app / tray)."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import secrets
from pathlib import Path
from typing import Optional


def default_token_path() -> Path:
    return Path.home() / ".localmesh" / "token"


def is_loopback_host(host: str) -> bool:
    """True when `host` only accepts connections from this machine."""
    h = (host or "").strip().strip("[]").lower()
    if h in {"localhost", ""}:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def load_or_create_token(path: Optional[Path] = None) -> str:
    """Return the persistent access token, generating a random one (mode 0600) on first use."""
    p = path or default_token_path()
    try:
        existing = p.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    token = secrets.token_urlsafe(24)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token + "\n")
    return token


def resolve_access_token(host: str, token: Optional[str], *, allow_no_token: bool = False) -> Optional[str]:
    """Explicit token wins; a non-loopback bind without one gets the persistent auto-generated token.

    Loopback binds stay token-free (only this machine can connect). `allow_no_token` restores the old,
    unauthenticated LAN behaviour for users who explicitly opt out.
    """
    if token:
        return token.strip() or None
    if is_loopback_host(host) or allow_no_token:
        return None
    return load_or_create_token()


def browse_host_for(host: str) -> str:
    return "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host


_TOKEN_IN_URL = re.compile(r"([?&](?:token|api_key|key)=)[^&\s\"]+", re.IGNORECASE)


class _RedactTokens(logging.Filter):
    """Access-log lines never carry a token (the one-tap login link is /?token=...)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(_TOKEN_IN_URL.sub(r"\1***", a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.msg, str):
            record.msg = _TOKEN_IN_URL.sub(r"\1***", record.msg)
        return True


def install_access_log_redaction() -> None:
    logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactTokens) for f in logger.filters):
        logger.addFilter(_RedactTokens())
