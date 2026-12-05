"""One access token per device, each revocable on its own.

The server keeps its main token (~/.localmesh/token) for the owner and for mesh peers. Each phone, laptop or
app can get its own token instead: a lost phone is then revoked alone, without changing the token of every
other device. Only a SHA-256 of each token is stored (~/.localmesh/devices.json); the token itself is shown
once, when the device is added.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from localmesh.runtime.downloader import default_localmesh_dir

#: last_used is written at most this often per device (a request per token use would rewrite the file constantly)
_TOUCH_EVERY_S = 60.0
_NAME_RE = re.compile(r"^[\w .,'()+-]{1,60}$", re.UNICODE)
TOKEN_PREFIX = "lmd_"
#: what a device token may do. full: everything but the owner's actions (devices, pairing, peers, updates);
#: api: only the model APIs (/v1, /flux), for apps such as a game; peer: what another LocalMesh node needs
SCOPES = ("full", "api", "peer")


def default_devices_path() -> Path:
    return default_localmesh_dir() / "devices.json"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DeviceTokens:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or default_devices_path()
        self._lock = threading.Lock()
        self._mtime: Optional[tuple[int, int]] = None
        self._devices: list[dict] = []
        self._touched: dict[str, float] = {}

    # -- storage -------------------------------------------------------------------------------
    def _load(self) -> list[dict]:
        try:
            st = self.path.stat()
            # nanoseconds and size: on Windows two writes in the same tick kept the same mtime, so another process
            # (`localmesh devices revoke` while the server runs) left a revoked token working from the cache
            mtime = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._mtime, self._devices = None, []
            return self._devices
        if mtime != self._mtime:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._devices = [d for d in raw.get("devices", []) if isinstance(d, dict) and d.get("token_sha256")]
            except (OSError, ValueError):
                self._devices = []
            self._mtime = mtime
        return self._devices

    def _save(self, devices: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "devices": devices}, fh, indent=1)
        tmp.replace(self.path)
        self._devices = devices
        try:
            st = self.path.stat()
            self._mtime = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._mtime = None

    # -- API -----------------------------------------------------------------------------------
    def list(self) -> list[dict]:
        """Devices without their token hash, newest first."""
        with self._lock:
            devices = list(self._load())
        out = [{"scope": "full", **{k: v for k, v in d.items() if k != "token_sha256"}} for d in devices]
        return sorted(out, key=lambda d: d.get("created", ""), reverse=True)

    def add(self, name: str, scope: str = "full") -> tuple[dict, str]:
        """Create a device; returns (device, token). The token is not stored and cannot be shown again."""
        name = " ".join((name or "").split())
        if not _NAME_RE.match(name):
            raise ValueError("Give the device a name of 1 to 60 letters, digits or spaces.")
        if scope not in SCOPES:
            raise ValueError(f"Unknown scope '{scope}': use one of {', '.join(SCOPES)}.")
        token = TOKEN_PREFIX + secrets.token_urlsafe(24)
        device = {"id": secrets.token_hex(4), "name": name, "scope": scope, "created": _now(), "last_used": None,
                  "token_sha256": _hash(token)}
        with self._lock:
            devices = list(self._load())
            if any(d["name"].lower() == name.lower() for d in devices):
                raise ValueError(f"A device named '{name}' already exists: revoke it first or pick another name.")
            devices.append(device)
            self._save(devices)
        return {k: v for k, v in device.items() if k != "token_sha256"}, token

    def set_scope(self, device_id: str, scope: str) -> bool:
        if scope not in SCOPES:
            raise ValueError(f"Unknown scope '{scope}': use one of {', '.join(SCOPES)}.")
        with self._lock:
            devices = list(self._load())
            found = next((d for d in devices if d.get("id") == device_id), None)
            if found is None:
                return False
            found["scope"] = scope
            self._save(devices)
        return True

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            devices = list(self._load())
            kept = [d for d in devices if d.get("id") != device_id]
            if len(kept) == len(devices):
                return False
            self._save(kept)
        self._touched.pop(device_id, None)
        return True

    def match(self, token: str) -> Optional[dict]:
        """The device this token belongs to, or None. Records when the device was last used."""
        if not token or not token.startswith(TOKEN_PREFIX):
            return None
        digest = _hash(token)
        with self._lock:
            devices = self._load()
            found = next((d for d in devices if hmac.compare_digest(d["token_sha256"], digest)), None)
            if found is None:
                return None
            now = time.monotonic()
            last = self._touched.get(found["id"])
            if last is None or now - last >= _TOUCH_EVERY_S:  # monotonic time can be < 60 s on a fresh machine
                self._touched[found["id"]] = now
                found["last_used"] = _now()
                try:
                    self._save(list(devices))
                except OSError:
                    pass
            return {"scope": "full", **{k: v for k, v in found.items() if k != "token_sha256"}}
