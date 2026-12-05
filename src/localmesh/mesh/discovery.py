"""Zero-config LAN (UDP broadcast) + Tailscale peer discovery and 6-digit PIN pairing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import secrets
import shutil
import socket
import subprocess
import threading
import time
from typing import Optional

import httpx
from pydantic import BaseModel


DISCOVERY_PORT = 53555
DISCOVERY_MAGIC = "LOCALMESH_DISCOVER_V1"


class DiscoveredPeer(BaseModel):
    """Peer discovered automatically on the local LAN or Tailscale tailnet."""

    name: str
    url: str
    host: str
    port: int
    tier: int = 1
    tier_label: str = ""
    requires_token: bool = False
    source: str = "lan"


class PairingSession(BaseModel):
    """Short-lived 6-digit PIN pairing session (inspired by NVIDIA PAIR)."""

    pin: str
    expires_at: float
    node_name: str


class PairingManager:
    """Issues and validates short-lived 6-digit PINs for secure peer onboarding."""

    def __init__(self, *, node_name: Optional[str] = None, auth_token: Optional[str] = None, ttl_s: float = 120.0,
                 issue_token=None) -> None:
        self.node_name = node_name or platform.node() or "localmesh-node"
        self.auth_token = auth_token
        #: mints the joining node's own token (LocalMesh: a revocable peer-scoped device token); without it the
        #: main token is handed out, as before
        self.issue_token = issue_token
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._active: Optional[PairingSession] = None
        self._failed_attempts = 0

    max_attempts: int = 5

    def start_pairing(self) -> PairingSession:
        pin = f"{secrets.randbelow(1_000_000):06d}"
        session = PairingSession(
            pin=pin,
            expires_at=time.time() + self.ttl_s,
            node_name=self.node_name,
        )
        with self._lock:
            self._active = session
            self._failed_attempts = 0
        return session

    def confirm_pin(self, pin: str, joiner: Optional[str] = None) -> Optional[dict]:
        """Validate a 6-digit PIN once and return node identity + optional Bearer token."""
        cleaned = pin.strip()
        with self._lock:
            if self._active is None or time.time() > self._active.expires_at:
                self._active = None
                return None
            if not secrets.compare_digest(self._active.pin, cleaned):
                # Burn the PIN after a few wrong guesses so the 10^6 space cannot be brute-forced.
                self._failed_attempts += 1
                if self._failed_attempts >= self.max_attempts:
                    self._active = None
                return None
            node_name = self._active.node_name
            self._active = None
        token = self.issue_token(joiner) if self.issue_token is not None else self.auth_token
        return {
            "paired": True,
            "node_name": node_name,
            "token": token,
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


def _find_tailscale_bin() -> Optional[str]:
    """Locate the Tailscale CLI binary across macOS, Linux, and Windows."""
    direct = shutil.which("tailscale")
    if direct:
        return direct
    candidates = [
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        "/usr/local/bin/tailscale",
        "/opt/homebrew/bin/tailscale",
        r"C:\Program Files\Tailscale\tailscale.exe",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def _probe_localmesh_http(host: str, port: int, fallback_name: str, timeout_s: float) -> Optional[DiscoveredPeer]:
    """Probe a remote host:port for a running LocalMesh server (/api/system)."""
    url = f"http://{host}:{port}"
    try:
        resp = httpx.get(f"{url}/api/system", timeout=timeout_s)
    except Exception:
        return None

    if resp.status_code == 401:
        return DiscoveredPeer(
            name=fallback_name or host,
            url=url,
            host=host,
            port=port,
            tier=1,
            tier_label="Token-Protected LocalMesh",
            requires_token=True,
            source="tailscale",
        )
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except Exception:
        return None
    if not isinstance(data, dict) or "hardware" not in data:
        return None

    hw = data.get("hardware") or {}
    tier = int(hw.get("tier", 1))
    tier_label = str(hw.get("tier_label") or f"Tier {tier}")
    return DiscoveredPeer(
        name=fallback_name or host,
        url=url,
        host=host,
        port=port,
        tier=tier,
        tier_label=tier_label,
        requires_token=False,
        source="tailscale",
    )


def discover_tailscale_peers(
    *,
    timeout_s: float = 1.2,
    ports: tuple[int, ...] = (8000,),
) -> list[DiscoveredPeer]:
    """Discover online LocalMesh peers across the user's Tailscale tailnet."""
    ts_bin = _find_tailscale_bin()
    if not ts_bin:
        return []
    try:
        proc = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        status = json.loads(proc.stdout)
    except Exception:
        return []

    peers_map = status.get("Peer") or {}
    if not isinstance(peers_map, dict):
        return []

    targets: list[tuple[str, int, str]] = []
    for entry in peers_map.values():
        if not isinstance(entry, dict) or not entry.get("Online"):
            continue
        ips = entry.get("TailscaleIPs") or []
        ipv4 = next((str(ip) for ip in ips if "." in str(ip) and ":" not in str(ip)), None)
        if not ipv4:
            continue
        host_name = str(entry.get("HostName") or "").strip()
        if not host_name:
            dns = str(entry.get("DNSName") or "").rstrip(".")
            host_name = dns.split(".")[0] if dns else ipv4
        for port in ports:
            targets.append((ipv4, port, host_name))

    if not targets:
        return []

    discovered: list[DiscoveredPeer] = []
    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        futs = [
            pool.submit(_probe_localmesh_http, ip, port, name, timeout_s)
            for ip, port, name in targets
        ]
        for fut in futs:
            try:
                peer = fut.result(timeout=timeout_s + 0.5)
                if peer is not None:
                    discovered.append(peer)
            except Exception:
                continue
    return discovered


def discover_all_peers(*, timeout_s: float = 1.2) -> list[DiscoveredPeer]:
    """Discover LocalMesh nodes on both local LAN (UDP) and Tailscale (tailnet HTTP probe)."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        lan_fut = pool.submit(discover_lan_peers, timeout_s=min(0.8, timeout_s))
        ts_fut = pool.submit(discover_tailscale_peers, timeout_s=timeout_s)
        lan_peers = lan_fut.result()
        ts_peers = ts_fut.result()

    merged: dict[str, DiscoveredPeer] = {}
    for p in lan_peers:
        merged[p.url] = p
    for p in ts_peers:
        if p.url not in merged:
            merged[p.url] = p
    return list(merged.values())
