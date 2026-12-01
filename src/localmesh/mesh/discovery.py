"""Zero-config LAN peer discovery (UDP broadcast beacon) and 6-digit PIN pairing."""

from __future__ import annotations

import json
import platform
import secrets
import socket
import threading
import time
from typing import Optional

from pydantic import BaseModel


DISCOVERY_PORT = 53555
DISCOVERY_MAGIC = "LOCALMESH_DISCOVER_V1"


class DiscoveredPeer(BaseModel):
    """Peer discovered automatically on the local LAN."""

    name: str
    url: str
    host: str
    port: int
    tier: int = 1
    tier_label: str = ""
    requires_token: bool = False


class PairingSession(BaseModel):
    """Short-lived 6-digit PIN pairing session (inspired by NVIDIA PAIR)."""

    pin: str
    expires_at: float
    node_name: str


class PairingManager:
    """Issues and validates short-lived 6-digit PINs for secure peer onboarding."""

    def __init__(self, *, node_name: Optional[str] = None, auth_token: Optional[str] = None, ttl_s: float = 120.0) -> None:
        self.node_name = node_name or platform.node() or "localmesh-node"
        self.auth_token = auth_token
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._active: Optional[PairingSession] = None

    def start_pairing(self) -> PairingSession:
        pin = f"{secrets.randbelow(1_000_000):06d}"
        session = PairingSession(
            pin=pin,
            expires_at=time.time() + self.ttl_s,
            node_name=self.node_name,
        )
        with self._lock:
            self._active = session
        return session

    def confirm_pin(self, pin: str) -> Optional[dict]:
        """Validate a 6-digit PIN once and return node identity + optional Bearer token."""
        cleaned = pin.strip()
        with self._lock:
            if self._active is None or time.time() > self._active.expires_at:
                self._active = None
                return None
            if not secrets.compare_digest(self._active.pin, cleaned):
                return None
            node_name = self._active.node_name
            self._active = None
        return {
            "paired": True,
            "node_name": node_name,
            "token": self.auth_token,
        }


class LANDiscoveryResponder:
    """Lightweight stdlib UDP responder advertising this LocalMesh node on the local LAN."""

    def __init__(
        self,
        *,
        http_port: int,
        tier: int,
        tier_label: str,
        requires_token: bool = False,
        node_name: Optional[str] = None,
        discovery_port: int = DISCOVERY_PORT,
    ) -> None:
        self.http_port = http_port
        self.tier = tier
        self.tier_label = tier_label
        self.requires_token = requires_token
        self.node_name = node_name or platform.node() or "localmesh-node"
        self.discovery_port = discovery_port
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None

    def start(self) -> bool:
        """Bind UDP responder in a daemon thread; returns False gracefully if blocked."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", self.discovery_port))
            sock.settimeout(0.5)
            self._sock = sock
        except OSError:
            return False

        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return True

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            if data.decode("utf-8", errors="ignore").strip() != DISCOVERY_MAGIC:
                continue
            reply = json.dumps(
                {
                    "name": self.node_name,
                    "port": self.http_port,
                    "tier": self.tier,
                    "tier_label": self.tier_label,
                    "requires_token": self.requires_token,
                }
            ).encode("utf-8")
            try:
                self._sock.sendto(reply, addr)
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def discover_lan_peers(
    *,
    timeout_s: float = 1.0,
    discovery_port: int = DISCOVERY_PORT,
) -> list[DiscoveredPeer]:
    """Broadcast a lightweight UDP discovery probe and return responding LAN LocalMesh nodes."""
    found: dict[str, DiscoveredPeer] = {}
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.25)
    except OSError:
        return []

    try:
        sock.sendto(DISCOVERY_MAGIC.encode("utf-8"), ("255.255.255.255", discovery_port))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                data, (host, _) = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                payload = json.loads(data.decode("utf-8", errors="ignore"))
                port = int(payload.get("port", 8000))
                url = f"http://{host}:{port}"
                found[url] = DiscoveredPeer(
                    name=str(payload.get("name") or host),
                    url=url,
                    host=host,
                    port=port,
                    tier=int(payload.get("tier", 1)),
                    tier_label=str(payload.get("tier_label", "")),
                    requires_token=bool(payload.get("requires_token", False)),
                )
            except Exception:
                continue
    except OSError:
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass

    return list(found.values())
