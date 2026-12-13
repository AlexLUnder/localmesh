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
* ``limited``      runs requests but does not publish its capabilities to this node: an older LocalMesh without
                   the endpoint, or a token whose scope does not include it (an ``api``-scope token)

A 401 is the only "unauthorized"; a 403 on the catalogue alone is a scope, not a refusal to run requests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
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
            raw_models = item.get("models")
            for m in (raw_models if isinstance(raw_models, list) else [])[:16]:
                if not isinstance(m, dict):
                    continue
                ctx = m.get("context")
                raw_roles = m.get("roles")
                models.append({
                    "id": _short(m.get("id"), 80),
                    "name": _short(m.get("name"), 80),
                    "roles": [_short(r, 20) for r in (raw_roles if isinstance(raw_roles, list) else [])[:8]
                              if isinstance(r, str)],
                    "context": int(ctx) if isinstance(ctx, int) and not isinstance(ctx, bool) else None,
                    "vision": bool(m.get("vision")),
                })
            clean["models"] = models
        for key in ("max_size", "max_seconds", "transcription", "voice", "dims"):
            val = item.get(key)
            if isinstance(val, (int, float, bool)) or (isinstance(val, str) and len(val) <= 40):
                clean[key] = val
        out[name] = clean
    return out


#: what a peer may send at most: limits keys, their length, and the whole body
MAX_LIMIT_KEYS = 24
MAX_LIMIT_KEY_LEN = 40
MAX_BODY_BYTES = 256 * 1024


def _clean_limits(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if len(out) >= MAX_LIMIT_KEYS:
            break
        if isinstance(k, str) and len(k) <= MAX_LIMIT_KEY_LEN and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    return out


#: what a node may do for another beyond the plain routes: "job_status" = GET /api/jobs/{kind}/{id} and images
#: started in the background (media forwarding, #151). A node without it is forwarded to as "limited".
KNOWN_FEATURES = ("job_status",)


def _clean_features(raw: Any) -> list[str]:
    return [f for f in KNOWN_FEATURES if isinstance(raw, list) and f in raw]


class _BodyTooSlowOrLarge(httpx.HTTPError):
    """A peer answer that drips past the deadline or grows past the byte cap."""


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

    @staticmethod
    def http_factory(timeout_s: float) -> httpx.Client:
        """The HTTP client of a fetch (tests route it to a second app)."""
        return httpx.Client(timeout=timeout_s)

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

    def fetch_one(self, name: str) -> Optional[dict[str, Any]]:
        """Fetch one peer now and keep its entry (a send that must not trust an old "offline")."""
        peer = next((p for p in self._peers() if p.name == name), None)
        if peer is None:
            return None
        entry = self._fetch_safe(peer)
        with self._lock:
            self._entries[peer.name] = entry
        return {k: v for k, v in entry.items() if not k.startswith("_")}

    def mark(self, name: str, state: str, error: str = "") -> None:
        """What a send just found (e.g. the peer did not answer): the route preview says the same from now on."""
        peer = next((p for p in self._peers() if p.name == name), None)
        if peer is None or state not in PEER_STATES:
            return
        with self._lock:
            old = self._entries.get(peer.name) or {}
            self._entries[peer.name] = {**old, "name": peer.name, "engine": peer.engine, "_fp": _peer_fingerprint(peer),
                                        "state": state, "checked_at": time.time(), "error": _short(error, 120)}

    # -- fetching (background thread, or tests) -------------------------------------------------------
    def forget(self, name: Optional[str] = None) -> None:
        """Drop a peer's entry (re-paired, token changed, removed), or every entry: it is fetched again."""
        with self._lock:
            if name is None:
                self._entries.clear()
            else:
                self._entries.pop(name, None)

    def _prune(self) -> None:
        names = {p.name for p in self._peers()}
        with self._lock:
            for gone in [n for n in self._entries if n not in names]:
                self._entries.pop(gone, None)

    def refresh_in_background(self) -> None:
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True

        def run() -> None:
            try:
                self.refresh_now(only_stale=True)
            except Exception:  # never leave the catalogue stuck "refreshing"
                pass
            finally:
                with self._lock:
                    self._refreshing = False

        try:
            threading.Thread(target=run, name="peer-catalogue", daemon=True).start()
        except Exception:
            with self._lock:
                self._refreshing = False
            raise

    def refresh_now(self, *, only_stale: bool = False) -> list[dict[str, Any]]:
        self._prune()
        peers = self._peers()
        if only_stale:
            peers = [p for p in peers if self._stale(self._cached(p))]
        if peers:
            # each entry is written as soon as its peer answers: a slow peer does not hold back the others
            with ThreadPoolExecutor(max_workers=min(8, len(peers))) as pool:
                futures = {pool.submit(self._fetch_safe, p): p for p in peers}
                for fut in as_completed(futures):
                    peer = futures[fut]
                    entry = fut.result()
                    with self._lock:
                        self._entries[peer.name] = entry
        return self.snapshot(refresh=False)

    def _fetch_safe(self, peer: MeshPeer) -> dict[str, Any]:
        """fetch_entry, and a peer whose answer breaks the parser is "reachable" (it answered), never a crash."""
        try:
            return self.fetch_entry(peer)
        except Exception as exc:
            return {"name": peer.name, "engine": peer.engine, "_fp": _peer_fingerprint(peer), "state": "reachable",
                    "checked_at": time.time(), "error": _short(f"unreadable answer: {type(exc).__name__}", 120)}

    def _get(self, http: httpx.Client, url: str, headers: dict[str, str], deadline: float) -> tuple[int, Any]:
        """(status, parsed JSON or None): the body is read in pieces, within `deadline` and MAX_BODY_BYTES."""
        with http.stream("GET", url, headers=headers) as r:
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > MAX_BODY_BYTES:
                    raise _BodyTooSlowOrLarge(f"answer larger than {MAX_BODY_BYTES // 1024} KB")
                if time.monotonic() > deadline:
                    raise _BodyTooSlowOrLarge("answer too slow")
            if time.monotonic() > deadline:
                raise _BodyTooSlowOrLarge("answer too slow")
            try:
                import json

                body = json.loads(bytes(buf)) if buf else None
            except ValueError:
                body = None
            return r.status_code, body

    def fetch_entry(self, peer: MeshPeer) -> dict[str, Any]:
        """One peer's catalogue entry, fetched now (each request within the timeout, the whole within twice it)."""
        from localmesh.mesh.coordinator import HOP_HEADER

        base: dict[str, Any] = {"name": peer.name, "engine": peer.engine, "_fp": _peer_fingerprint(peer)}
        headers = {**peer.auth_headers(), HOP_HEADER: "1"}
        t0 = time.perf_counter()
        deadline = time.monotonic() + 2 * self.timeout_s

        def done(state: str, **extra: Any) -> dict[str, Any]:
            return {**base, "state": state, "checked_at": time.time(),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), **extra}

        def models_from(body: Any) -> list[dict[str, Any]]:
            data = body.get("data") if isinstance(body, dict) else None
            ids = [str(m.get("id", ""))[:80] for m in (data if isinstance(data, list) else []) if isinstance(m, dict)]
            return [{"id": i, "name": i, "roles": [k for k, v in peer.model_map.items() if v == i],
                     "context": None, "vision": False} for i in ids[:16]]

        try:
            with type(self).http_factory(self.timeout_s) as http:
                if peer.engine == "openai":
                    status, body = self._get(http, f"{peer.base_url}/v1/models", headers, deadline)
                    if status in (401, 403):
                        return done("unauthorized", error=f"HTTP {status}")
                    if status != 200:
                        return done("reachable", error=f"HTTP {status}")
                    models = models_from(body)
                    return done("ready" if models else "reachable", protocol=None, app_version=None,
                                functions={"chat": {"state": "ready" if models else "missing", "models": models}})

                status, data = self._get(http, f"{peer.base_url}/api/node/capabilities", headers, deadline)
                if status == 200:
                    if not isinstance(data, dict):
                        return done("reachable", error="unexpected answer")
                    proto = data.get("protocol")
                    common = {
                        "protocol": proto if isinstance(proto, int) and not isinstance(proto, bool) else None,
                        "app_version": _short(data.get("app_version"), 40) or None,
                        "node_name": _short(data.get("node_name"), 40) or None,
                        "functions": _clean_functions(data.get("functions")),
                        "limits": _clean_limits(data.get("limits")),
                        "features": _clean_features(data.get("features")),
                    }
                    if common["protocol"] != PROTOCOL_VERSION:
                        return done("incompatible", **common,
                                    error=f"protocol {_short(proto, 20)} (this node speaks {PROTOCOL_VERSION})")
                    return done(peer_state_from_capabilities(data), **common)
                if status == 401:
                    return done("unauthorized", error="HTTP 401")
                if status == 403:
                    # a token without this path in its scope: an older LocalMesh's peer scope (/api/system), or an
                    # "api"-scope token (the model APIs only, as the README suggests for other machines). Both
                    # still run requests: limited information, never "unauthorized" (that is 401 only).
                    st_sys, _ = self._get(http, f"{peer.base_url}/api/system", headers, deadline)
                    if st_sys == 200:
                        return done("limited", protocol=None, app_version=None, functions={})
                    st_v1, body = self._get(http, f"{peer.base_url}/v1/models", headers, deadline)
                    if st_v1 == 200:
                        models = models_from(body)
                        return done("limited", protocol=None, app_version=None,
                                    functions={"chat": {"state": "ready" if models else "configured",
                                                        "models": models}})
                    if 401 in (st_sys, st_v1):
                        return done("unauthorized", error="HTTP 401")
                    return done("reachable", error="HTTP 403")
                if status in (404, 405):
                    # an older LocalMesh without the endpoint: its public /health still tells something
                    st_h, health = self._get(http, f"{peer.base_url}/health", headers, deadline)
                    if st_h == 200:
                        return done("limited", **self._limited_info(health))
                    return done("reachable", error=f"HTTP {status}")
                return done("reachable", error=f"HTTP {status}")
        except _BodyTooSlowOrLarge as exc:
            return done("reachable", error=_short(str(exc), 120))
        except (httpx.HTTPError, OSError) as exc:
            return done("offline", error=_short(type(exc).__name__ + (f": {exc}" if str(exc) else ""), 120))

    @staticmethod
    def _limited_info(health: Any) -> dict[str, Any]:
        """What an older peer's public /health tells: its loaded models and which media it has."""
        if not isinstance(health, dict):
            return {"protocol": None, "app_version": None, "functions": {}}
        raw_media = health.get("media")
        media: dict[str, Any] = raw_media if isinstance(raw_media, dict) else {}
        functions: dict[str, dict[str, Any]] = {}
        raw_loaded = health.get("loaded_models")
        loaded = [str(m)[:80] for m in (raw_loaded if isinstance(raw_loaded, list) else [])[:16]]
        functions["chat"] = {"state": "ready" if loaded else "configured",
                             "models": [{"id": m, "name": m, "roles": [], "context": None, "vision": False}
                                        for m in loaded]}
        for key, name in (("images", "images"), ("video", "video"), ("music", "music"), ("speech", "speech")):
            if media.get(key):
                functions[name] = {"state": "configured"}
        return {"protocol": None, "app_version": None, "functions": functions}
