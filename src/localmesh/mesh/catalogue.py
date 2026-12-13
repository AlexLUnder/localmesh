"""What each mesh node can do: the capability catalogue an entry node keeps of its peers.

Every LocalMesh node publishes `GET /api/node/capabilities` (protocol version, app version, node name, functions
with their readiness, formats and limits; never a secret). The entry node fetches it from each peer in the
background, keeps it for a short TTL and answers from that cache only: a request never waits for a peer here.

Peer states:

* ``configured``   known (saved) but not reached yet
* ``reachable``    answers, but nothing is ready to run (no model, or every function missing)
* ``ready``        answers and can take work now
* ``busy``         answers, its GPU is working on another job (a new job waits)
* ``unauthorized`` refuses this node's token (401/403)
* ``offline``      does not answer
* ``incompatible`` speaks another protocol version
* ``limited``      an older LocalMesh without the endpoint: reachable, limited information
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

import httpx

if TYPE_CHECKING:
    from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer

#: bumped when the meaning of /api/node/capabilities (or of what peers send each other) changes incompatibly
PROTOCOL_VERSION = 1

PEER_STATES = ("configured", "reachable", "ready", "busy", "unauthorized", "offline", "incompatible", "limited")

FUNCTION_STATES = ("ready", "busy", "configured", "missing", "off")

FUNCTIONS = ("chat", "images", "video", "music", "parts", "speech", "embeddings")


def _short(text: object, limit: int = 160) -> str:
    return " ".join(str(text or "").split())[:limit]


def _peer_fingerprint(peer: MeshPeer) -> str:
    """Changes when the peer's address or token changes (a re-paired peer is fetched again); never the token."""
    raw = f"{peer.base_url}|{peer.engine}|{peer.api_key or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _clean_functions(raw: Any) -> dict[str, dict[str, Any]]:
    """Untrusted peer data reduced to the known functions and plain values."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(raw, dict):
        return out
    for name in FUNCTIONS:
        item = raw.get(name)
        if not isinstance(item, dict):
            continue
        state = str(item.get("state") or "off")
        clean: dict[str, Any] = {"state": state if state in FUNCTION_STATES else "off"}
        if item.get("missing"):
            clean["missing"] = _short(item.get("missing"), 120)
        if item.get("model"):
            clean["model"] = _short(item.get("model"), 80)
        if name == "chat":
            models = []
            for m in (item.get("models") or [])[:16]:
                if not isinstance(m, dict):
                    continue
                ctx = m.get("context")
                models.append({
                    "id": _short(m.get("id"), 80),
                    "name": _short(m.get("name"), 80),
                    "roles": [_short(r, 20) for r in (m.get("roles") or [])[:8]],
                    "context": int(ctx) if isinstance(ctx, int) else None,
                    "vision": bool(m.get("vision")),
                })
            clean["models"] = models
        for key in ("max_size", "max_seconds", "transcription", "voice", "dims"):
            val = item.get(key)
            if isinstance(val, (int, float, bool)) or (isinstance(val, str) and len(val) <= 40):
                clean[key] = val
        out[name] = clean
    return out


def peer_state_from_capabilities(data: dict[str, Any]) -> str:
    """ready / busy / reachable from a peer's own readiness (the protocol was already checked)."""
    status = str(data.get("status") or "")
    if status == "busy":
        return "busy"
    if status == "ready":
        return "ready"
    return "reachable"


class PeerCatalogue:
    """Cached capabilities of every configured peer, refreshed in the background."""

    def __init__(self, coordinator: MeshCoordinator, *, ttl_s: float = 30.0, timeout_s: float = 3.0,
                 offline_ttl_s: float = 20.0) -> None:
        self.coordinator = coordinator
        self.ttl_s = ttl_s
        self.offline_ttl_s = offline_ttl_s
        self.timeout_s = timeout_s
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._refreshing = False

    # -- reading (never blocks on the network) -------------------------------------------------------
    def _peers(self) -> list[MeshPeer]:
        with self.coordinator._lock:
            return list(self.coordinator.peers)

    def _cached(self, peer: MeshPeer) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(peer.name)
        if entry is None or entry.get("_fp") != _peer_fingerprint(peer):
            return None
        return entry

    def _stale(self, entry: Optional[dict[str, Any]]) -> bool:
        if entry is None:
            return True
        ttl = self.offline_ttl_s if entry.get("state") in ("offline", "unauthorized") else self.ttl_s
        return time.time() - float(entry.get("checked_at") or 0) >= ttl

    def snapshot(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        """Every configured peer as last seen ("configured" when not fetched yet). Starts a background refresh
        of stale entries; returns at once."""
        peers = self._peers()
        out: list[dict[str, Any]] = []
        stale = False
        for peer in peers:
            entry = self._cached(peer)
            stale = stale or self._stale(entry)
            if entry is None:
                entry = {"name": peer.name, "engine": peer.engine, "state": "configured", "checked_at": None}
            out.append({k: v for k, v in entry.items() if not k.startswith("_")})
        if refresh and stale:
            self.refresh_in_background()
        return out

    def state_of(self, name: str) -> Optional[str]:
        """The peer's last known state (None when unknown). Used by the scheduler, so it never fetches."""
        peer = next((p for p in self._peers() if p.name == name), None)
        if peer is None:
            return None
        entry = self._cached(peer)
        if self._stale(entry):
            self.refresh_in_background()
        return entry.get("state") if entry is not None else None

    def entry_of(self, name: str) -> Optional[dict[str, Any]]:
        peer = next((p for p in self._peers() if p.name == name), None)
        entry = self._cached(peer) if peer is not None else None
        return {k: v for k, v in entry.items() if not k.startswith("_")} if entry is not None else None

    # -- fetching (background thread, or tests) -------------------------------------------------------
    def refresh_in_background(self) -> None:
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True

        def run() -> None:
            try:
                self.refresh_now(only_stale=True)
            finally:
                with self._lock:
                    self._refreshing = False

        threading.Thread(target=run, name="peer-catalogue", daemon=True).start()

    def refresh_now(self, *, only_stale: bool = False) -> list[dict[str, Any]]:
        peers = self._peers()
        if only_stale:
            peers = [p for p in peers if self._stale(self._cached(p))]
        if peers:
            with ThreadPoolExecutor(max_workers=min(8, len(peers))) as pool:
                entries = list(pool.map(self.fetch_entry, peers))
            with self._lock:
                for peer, entry in zip(peers, entries):
                    self._entries[peer.name] = entry
        return self.snapshot(refresh=False)

    def fetch_entry(self, peer: MeshPeer) -> dict[str, Any]:
        """One peer's catalogue entry, fetched now."""
        from localmesh.mesh.coordinator import HOP_HEADER

        base: dict[str, Any] = {"name": peer.name, "engine": peer.engine, "_fp": _peer_fingerprint(peer)}
        headers = {**peer.auth_headers(), HOP_HEADER: "1"}
        t0 = time.perf_counter()

        def done(state: str, **extra: Any) -> dict[str, Any]:
            return {**base, "state": state, "checked_at": time.time(),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), **extra}

        try:
            with httpx.Client(timeout=self.timeout_s) as http:
                if peer.engine == "openai":
                    r = http.get(f"{peer.base_url}/v1/models", headers=headers)
                    if r.status_code in (401, 403):
                        return done("unauthorized", error=f"HTTP {r.status_code}")
                    r.raise_for_status()
                    ids = [str(m.get("id", ""))[:80] for m in (r.json().get("data") or []) if isinstance(m, dict)]
                    models = [{"id": i, "name": i, "roles": [k for k, v in peer.model_map.items() if v == i],
                               "context": None, "vision": False} for i in ids[:16]]
                    return done("ready" if ids else "reachable", protocol=None, app_version=None,
                                functions={"chat": {"state": "ready" if ids else "missing", "models": models}})

                r = http.get(f"{peer.base_url}/api/node/capabilities", headers=headers)
                if r.status_code == 200:
                    data = r.json()
                    if not isinstance(data, dict):
                        return done("reachable", error="unexpected answer")
                    proto = data.get("protocol")
                    common = {
                        "protocol": proto if isinstance(proto, int) else None,
                        "app_version": _short(data.get("app_version"), 40) or None,
                        "node_name": _short(data.get("node_name"), 40) or None,
                        "functions": _clean_functions(data.get("functions")),
                        "limits": {k: v for k, v in (data.get("limits") or {}).items()
                                   if isinstance(v, (int, float)) and isinstance(k, str)} if isinstance(
                                       data.get("limits"), dict) else {},
                    }
                    if not isinstance(proto, int) or proto != PROTOCOL_VERSION:
                        return done("incompatible", **common,
                                    error=f"protocol {proto} (this node speaks {PROTOCOL_VERSION})")
                    return done(peer_state_from_capabilities(data), **common)
                if r.status_code == 401:
                    return done("unauthorized", error="HTTP 401")
                if r.status_code in (403, 404, 405):
                    # 404/405: an older LocalMesh without the endpoint. 403: an older LocalMesh whose peer scope does
                    # not list it yet, or a token without the rights: a path every version allows tells them apart.
                    probe_path = "/api/system" if r.status_code == 403 else "/health"
                    old = http.get(f"{peer.base_url}{probe_path}", headers=headers)
                    if old.status_code in (401, 403):
                        return done("unauthorized", error=f"HTTP {old.status_code}")
                    if old.status_code == 200:
                        return done("limited", **self._limited_info(old.json() if probe_path == "/health" else {}))
                    return done("unauthorized" if r.status_code == 403 else "reachable", error=f"HTTP {r.status_code}")
                return done("reachable", error=f"HTTP {r.status_code}")
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return done("offline", error=_short(type(exc).__name__ + (f": {exc}" if str(exc) else ""), 120))

    @staticmethod
    def _limited_info(health: Any) -> dict[str, Any]:
        """What an older peer's public /health tells: its loaded models and which media it has."""
        if not isinstance(health, dict):
            return {"protocol": None, "app_version": None, "functions": {}}
        raw_media = health.get("media")
        media: dict[str, Any] = raw_media if isinstance(raw_media, dict) else {}
        functions: dict[str, dict[str, Any]] = {}
        loaded = [str(m)[:80] for m in (health.get("loaded_models") or [])[:16]]
        functions["chat"] = {"state": "ready" if loaded else "configured",
                             "models": [{"id": m, "name": m, "roles": [], "context": None, "vision": False}
                                        for m in loaded]}
        for key, name in (("images", "images"), ("video", "video"), ("music", "music"), ("speech", "speech")):
            if media.get(key):
                functions[name] = {"state": "configured"}
        return {"protocol": None, "app_version": None, "functions": functions}
