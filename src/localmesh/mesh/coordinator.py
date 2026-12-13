"""Tailscale/LAN Multi-Node Mesh coordinator with warm-model affinity, load-aware scheduling, and heterogeneous peers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from typing import Callable, Literal, Optional

import httpx
import yaml
from pydantic import BaseModel, Field

from localmesh.orchestrator.handoff import HandoffPacket, StepResult
from localmesh.registry.catalog import SpecialistRole

# Marks a request that originates from another mesh node, so the receiver never fans out again
# (prevents A -> B -> A recursion on diagnostics / tool proxying).
HOP_HEADER = "X-LocalMesh-Hop"

#: media kinds a node may forward to another (#151) and how: "on" (there or refused), "prefer" (there, else here)
MEDIA_FORWARD_KINDS = ("images", "video", "music", "parts")
MEDIA_FORWARD_MODES = ("on", "prefer")


def _num(value: object) -> Optional[float]:
    """Coerce untrusted peer telemetry to a finite float (or None)."""
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def local_addresses() -> set[str]:
    """All IP addresses of this machine (LAN, Tailscale, loopback)."""
    addrs = {"127.0.0.1", "::1", "localhost"}
    try:
        import psutil

        for entries in psutil.net_if_addrs().values():
            for a in entries:
                if a.address:
                    addrs.add(a.address.split("%", 1)[0].lower())
    except Exception:
        pass
    return addrs


def is_self_url(url: str, local_port: int, *, addresses: Optional[set[str]] = None) -> bool:
    """True if `url` points at this LocalMesh node (same machine and same port).

    Prevents a node from adding itself as a peer (e.g. via LAN scan returning its own LAN IP), which
    made it call its own API without a token and delegate work to itself.
    """
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    mine = addresses if addresses is not None else local_addresses()
    candidates = {host}
    if host not in mine:
        try:
            candidates |= {info[4][0].lower() for info in socket.getaddrinfo(host, None)}
        except OSError:
            pass
    if not candidates & mine:
        return False
    # Same machine: it is "self" when it is our port, or HTTPS on 443 (tailscale serve in front of us).
    return port == local_port or (parsed.scheme == "https" and port == 443)


def is_same_machine(url: str, *, addresses: Optional[set[str]] = None) -> bool:
    """True if `url` points at this machine (any port): a worker next to this node, not another computer."""
    import socket
    from urllib.parse import urlparse

    host = (urlparse(url if "://" in url else f"http://{url}").hostname or "").lower()
    if not host:
        return False
    mine = addresses if addresses is not None else local_addresses()
    if host in mine:
        return True
    try:
        return bool({str(info[4][0]).lower() for info in socket.getaddrinfo(host, None)} & mine)
    except OSError:
        return False


class ForcedPeerUnavailable(RuntimeError):
    """The user pinned execution to a specific peer, but it is missing or offline."""


class PeerDecision:
    """Where one step runs: `peer` (None = this node), a short `reason` code and, for a forced peer that cannot be
    used, the `refusal` shown to the user (the send is refused with the same text)."""

    __slots__ = ("peer", "reason", "refusal")

    def __init__(self, peer: Optional["MeshPeer"], reason: str, refusal: Optional[str] = None) -> None:
        self.peer = peer
        self.reason = reason
        self.refusal = refusal

    def __repr__(self) -> str:
        return f"PeerDecision({self.peer.name if self.peer else None!r}, {self.reason!r}, refusal={self.refusal!r})"


class PeerStreamBroken(RuntimeError):
    """A peer stopped in the middle of its answer (network drop, crash, sleep). `partial` is what had arrived:
    the caller continues from there on another node instead of starting over (the user already saw it)."""

    def __init__(self, peer: str, partial: str, cause: BaseException) -> None:
        super().__init__(f"{peer} stopped mid-answer after {len(partial)} characters: {cause}")
        self.peer = peer
        self.partial = partial
        self.cause = cause


class MeshPeer(BaseModel):
    """Remote inference node reachable over Tailscale or LAN (LocalMesh or OpenAI-compatible engine)."""

    name: str
    url: str
    tier: int = Field(default=1, ge=0, le=3)
    roles: list[SpecialistRole] = Field(
        default_factory=lambda: [SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER]
    )
    engine: Literal["localmesh", "openai"] = "localmesh"
    model_map: dict[str, str] = Field(default_factory=dict)
    api_key: Optional[str] = None
    enabled: bool = True

    @property
    def base_url(self) -> str:
        return self.url.rstrip("/")

    def auth_headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}


class MeshConfigFile(BaseModel):
    version: str = "1.0"
    peers: list[MeshPeer] = Field(default_factory=list)


class PeerHealth(BaseModel):
    """Health and real-time workload snapshot for a remote peer."""

    name: str
    url: str
    online: bool
    engine: str = "localmesh"
    latency_ms: float = 0.0
    tier_label: str = ""
    tier_level: Optional[int] = None
    backend: str = ""
    loaded_models: list[str] = Field(default_factory=list)
    loaded_roles: list[str] = Field(default_factory=list)
    active_jobs: int = 0
    gpu_util_pct: Optional[float] = None
    vram_free_gb: Optional[float] = None
    #: the longest answer the peer writes (its context budget); None for peers that do not say
    max_output_tokens: Optional[int] = None
    #: the peer's chat memory budget (max_history_chars, max_doc_chars, max_turns, handoff_token_budget, ...)
    context: Optional[dict] = None
    checked_at: float = 0.0
    error: Optional[str] = None


class MeshCoordinator:
    """Routes specialist steps across LocalMesh and external OpenAI-compatible peers with local fallback.

    Scheduling policy (combining warm-model affinity with NVIDIA PAIR-inspired load balancing):
    1. Warm-model hit: prefer peers that already have the requested role loaded in VRAM (0s swap).
    2. Workload & burst mitigation: penalize peers with queued active jobs, high GPU utilization,
       or recently dispatched bursts within the last 10 seconds.
    3. Capability & latency: prefer higher-tier peers with lower network latency.
    """

    BURST_WINDOW_S = 10.0

    def __init__(
        self,
        peers: Optional[list[MeshPeer]] = None,
        *,
        preferred_node: str = "auto",
        health_timeout_s: float = 3.5,
        inference_timeout_s: float = 180.0,
    ) -> None:
        self.peers = [p for p in (peers or []) if p.enabled]
        self.preferred_node: str = (preferred_node or "auto").strip() or "auto"
        self.health_timeout_s = health_timeout_s
        self.inference_timeout_s = inference_timeout_s
        self._lock = threading.Lock()
        self._recent_dispatches: dict[str, list[float]] = {}
        #: media kinds forwarded to a GPU node (#151, D8): {"images": {"peer": "gpu-node", "mode": "on"|"prefer"}}.
        #: Off unless the owner allows it; at most one node per kind
        self.media_forward: dict[str, dict[str, str]] = {}

    #: Re-use a peer's health for this long when choosing where to run a step.
    health_ttl_online_s: float = 8.0
    #: An offline peer is not re-probed more often than this (avoids a 3.5s stall per pipeline step).
    health_ttl_offline_s: float = 30.0

    #: an online peer's last health is still used (and refreshed in the background) for this long: a chat step
    #: does not wait for a probe of a peer that answered a minute ago (on gpu-node a cold /health took 1-3 s)
    health_stale_online_s: float = 90.0

    def _refresh_in_background(self, peer: MeshPeer, key: str, cache: dict) -> None:
        busy: set[str] = self.__dict__.setdefault("_health_refreshing", set())
        with self._lock:
            if key in busy:
                return
            busy.add(key)

        def run() -> None:
            try:
                health = self.probe_peer(peer)
                if not health.checked_at:
                    health.checked_at = time.time()
                cache[key] = health
            finally:
                with self._lock:
                    busy.discard(key)

        threading.Thread(target=run, name="peer-health", daemon=True).start()

    def cached_health(self, peer: MeshPeer, *, client: Optional[httpx.Client] = None) -> PeerHealth:
        """Peer health with a short TTL cache, probing in parallel-safe fashion. An online peer past its TTL is
        returned as last seen while a background probe refreshes it; a step that then fails over handles a peer
        that went away in between."""
        cache: dict[str, PeerHealth] = self.__dict__.setdefault("_health_cache", {})
        key = f"{peer.name}|{peer.base_url}"
        cached = cache.get(key)
        if cached is not None:
            age = time.time() - cached.checked_at
            ttl = self.health_ttl_online_s if cached.online else self.health_ttl_offline_s
            if age < ttl:
                return cached
            if cached.online and age < self.health_stale_online_s:
                self._refresh_in_background(peer, key, cache)
                return cached
        health = self.probe_peer(peer, client=client)
        if not health.checked_at:
            health.checked_at = time.time()
        cache[key] = health
        return health

    def invalidate_health(self, peer_name: Optional[str] = None) -> None:
        cache: dict[str, PeerHealth] = self.__dict__.setdefault("_health_cache", {})
        if peer_name is None:
            cache.clear()
        else:
            for k in [k for k in cache if k.split("|", 1)[0] == peer_name]:
                cache.pop(k, None)

    @classmethod
    def from_file(cls, path: Path) -> MeshCoordinator:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = MeshConfigFile.model_validate(raw)
        return cls(peers=cfg.peers)

    @classmethod
    def from_peer_urls(cls, urls: list[str]) -> MeshCoordinator:
        peers = [
            MeshPeer(
                name=f"peer-{idx + 1}",
                url=url.strip(),
                tier=2,
            )
            for idx, url in enumerate(urls)
            if url.strip()
        ]
        return cls(peers=peers)

    def add_peer(self, peer: MeshPeer) -> None:
        """Dynamically register or replace a peer at runtime (e.g., from LAN discovery or UI)."""
        with self._lock:
            self.peers = [p for p in self.peers if p.base_url != peer.base_url and p.name != peer.name]
            if peer.enabled:
                self.peers.append(peer)
        self.invalidate_health(peer.name)

    def remove_peer(self, name_or_url: str) -> bool:
        target = name_or_url.rstrip("/")
        with self._lock:
            before = len(self.peers)
            removed = {p.name.lower() for p in self.peers if p.name == target or p.base_url == target} | {target.lower()}
            self.peers = [p for p in self.peers if p.name != target and p.base_url != target]
            if self.preferred_node.lower() == target.lower():
                self.preferred_node = "auto"
            # a removed node is no longer allowed to make anything (re-adding it does not bring the rules back)
            self.media_forward = {k: v for k, v in self.media_forward.items()
                                  if str(v.get("peer", "")).lower() not in removed}
            return len(self.peers) < before

    def set_preferred_node(self, node: str) -> str:
        """Set execution preference: 'auto' (best in mesh), 'local' (this device only), or a peer name."""
        cleaned = (node or "auto").strip() or "auto"
        with self._lock:
            self.preferred_node = cleaned
            return self.preferred_node

    def save_state(self, path: Path) -> None:
        """Persist configured mesh peers and preferred execution node to disk."""
        with self._lock:
            payload = {
                "preferred_node": self.preferred_node,
                "peers": [p.model_dump(mode="json") for p in self.peers],
                "media_forward": {k: dict(v) for k, v in self.media_forward.items()},
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        # Peer api_keys (tokens obtained via PIN pairing) live in this file: owner-only permissions.
        import os

        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2))
        try:
            os.chmod(tmp, 0o600)  # O_CREAT mode is ignored if the .tmp already existed
        except OSError:
            pass
        tmp.replace(path)

    def load_state(self, path: Path) -> bool:
        """Restore persisted mesh peers and execution preference if state file exists."""
        if not path.exists():
            return False
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(raw, dict):
            return False
        restored: list[MeshPeer] = []
        for item in raw.get("peers") or []:
            try:
                peer = MeshPeer.model_validate(item)
                if peer.enabled:
                    restored.append(peer)
            except Exception:
                continue
        pref = str(raw.get("preferred_node") or "auto").strip() or "auto"
        with self._lock:
            existing_urls = {p.base_url for p in self.peers}
            for peer in restored:
                if peer.base_url not in existing_urls:
                    self.peers.append(peer)
                    existing_urls.add(peer.base_url)
            if self.preferred_node == "auto" and pref:
                self.preferred_node = pref
            raw_fwd = raw.get("media_forward")
            if isinstance(raw_fwd, dict) and not self.media_forward:
                for kind, rule in raw_fwd.items():
                    if (kind in MEDIA_FORWARD_KINDS and isinstance(rule, dict) and isinstance(rule.get("peer"), str)
                            and rule.get("mode") in MEDIA_FORWARD_MODES):
                        self.media_forward[kind] = {"peer": rule["peer"][:80], "mode": rule["mode"]}
        return True

    def _record_dispatch(self, peer_name: str) -> None:
        now = time.monotonic()
        with self._lock:
            hist = [t for t in self._recent_dispatches.get(peer_name, []) if (now - t) <= self.BURST_WINDOW_S]
            hist.append(now)
            self._recent_dispatches[peer_name] = hist

    def recent_dispatch_count(self, peer_name: str) -> int:
        now = time.monotonic()
        with self._lock:
            hist = [t for t in self._recent_dispatches.get(peer_name, []) if (now - t) <= self.BURST_WINDOW_S]
            self._recent_dispatches[peer_name] = hist
            return len(hist)

    def probe_peer(self, peer: MeshPeer, *, client: Optional[httpx.Client] = None) -> PeerHealth:
        owns = client is None
        http = client or httpx.Client(timeout=self.health_timeout_s)
        t0 = time.perf_counter()
        headers = peer.auth_headers()
        try:
            if peer.engine == "openai":
                resp = http.get(f"{peer.base_url}/v1/models", headers=headers)
                resp.raise_for_status()
                data = resp.json()
                latency = round((time.perf_counter() - t0) * 1000.0, 1)
                model_ids = [str(m.get("id", "")) for m in (data.get("data") or []) if isinstance(m, dict)]
                warm_roles = [
                    r.value
                    for r in peer.roles
                    if peer.model_map.get(r.value) in model_ids
                ]
                return PeerHealth(
                    name=peer.name,
                    url=peer.base_url,
                    online=True,
                    engine="openai",
                    latency_ms=latency,
                    tier_label=f"Tier {peer.tier} (OpenAI Peer)",
                    tier_level=peer.tier,
                    backend="OpenAICompatible",
                    loaded_models=model_ids[:12],
                    loaded_roles=warm_roles,
                    active_jobs=0,
                    checked_at=time.time(),
                )

            resp = http.get(f"{peer.base_url}/health", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            return PeerHealth(
                name=peer.name,
                url=peer.base_url,
                online=True,
                engine="localmesh",
                latency_ms=latency,
                tier_label=str(data.get("tier", "")),
                tier_level=data.get("tier_level"),
                backend=str(data.get("backend", "")),
                loaded_models=list(data.get("loaded_models") or []),
                loaded_roles=list(data.get("loaded_roles") or []),
                active_jobs=int(data.get("active_jobs", 0) or 0),
                gpu_util_pct=data.get("gpu_util_pct"),
                vram_free_gb=data.get("vram_free_gb"),
                max_output_tokens=data.get("max_output_tokens") if isinstance(data.get("max_output_tokens"), int) else None,
                context=data.get("context") if isinstance(data.get("context"), dict) else None,
                checked_at=time.time(),
            )
        except Exception as exc:
            return PeerHealth(
                name=peer.name,
                url=peer.base_url,
                online=False,
                engine=peer.engine,
                error=str(exc),
                checked_at=time.time(),
            )
        finally:
            if owns:
                http.close()

    def probe_all(self, *, client: Optional[httpx.Client] = None) -> list[PeerHealth]:
        with self._lock:
            snapshot = list(self.peers)
        return [self.probe_peer(p, client=client) for p in snapshot]

    def _score_candidate(self, peer: MeshPeer, health: PeerHealth, role: SpecialistRole) -> float:
        """Compute scheduling score (higher is better): warm-model affinity > low load > tier > latency."""
        effective_tier = health.tier_level if health.tier_level is not None else peer.tier
        warm_bonus = 100.0 if role.value in health.loaded_roles else 0.0
        burst_count = self.recent_dispatch_count(peer.name)
        queue_penalty = (health.active_jobs * 40.0) + (burst_count * 15.0)
        # Conservative medium load (50%) when utilization telemetry is missing
        util = float(health.gpu_util_pct) if health.gpu_util_pct is not None else 50.0
        util_penalty = util * 0.25
        tier_bonus = effective_tier * 12.0
        latency_penalty = min(20.0, health.latency_ms / 50.0)
        return warm_bonus + tier_bonus - queue_penalty - util_penalty - latency_penalty

    #: a forced peer last seen offline is probed again before a refusal when that reading is older than this
    #: (a peer that just came back is used; a refusal in a burst of previews/sends does not cost a probe each)
    forced_recheck_after_s: float = 5.0

    #: optional `name -> catalogue state` (mesh.catalogue.PeerCatalogue.state_of): a peer that refuses this node's
    #: token or speaks another protocol version is never picked, and a forced one is refused with the reason
    peer_states: Optional[Callable[[str], Optional[str]]] = None

    def _catalogue_state(self, name: str) -> Optional[str]:
        hook = self.peer_states
        if hook is None:
            return None
        try:
            return hook(name)
        except Exception:
            return None

    def decide_peer(
        self,
        role: SpecialistRole,
        local_tier: int,
        *,
        client: Optional[httpx.Client] = None,
        exclude: Optional[set[str]] = None,
        preferred: Optional[str] = None,
    ) -> PeerDecision:
        """Where a step for `role` runs: the one decision behind both the scheduler (`select_remote_peer`, used by
        the pipeline) and the route preview, so the two cannot disagree.

        `preferred` overrides the saved execution target ("auto", "local" or a peer name) for this decision only.
        A forced peer that is missing, offline, refuses the token or speaks another protocol gives a refusal: the
        step is never run somewhere else without saying so (D4)."""
        if role == SpecialistRole.VISION:
            # Images are not forwarded to peers yet: never answer a vision step blind on a remote node.
            return PeerDecision(None, "vision_local")
        with self._lock:
            pref = (preferred or self.preferred_node or "auto").strip() or "auto"
            if pref.lower() == "local":
                return PeerDecision(None, "local_only")
            target_peer: Optional[MeshPeer] = None
            if pref.lower() != "auto":
                if exclude and pref.lower() in {e.lower() for e in exclude}:
                    return PeerDecision(None, "forced_failed")  # the pinned peer already failed this step
                forced = [p for p in self.peers if p.name.lower() == pref.lower() and p.enabled]
                if not forced:
                    return PeerDecision(None, "forced_missing", refusal=(
                        f"Execution is pinned to mesh peer '{pref}', but it is no longer configured. "
                        "Nothing was sent: pick another target (or Auto/Local) in the Execution Target selector."))
                target_peer = forced[0]
            eligible = [
                p
                for p in self.peers
                if role in p.roles
                and p.name not in (exclude or set())
                and (p.tier >= local_tier or (p.engine == "openai" and role.value in p.model_map))
            ]

        if target_peer is not None:
            health = self.cached_health(target_peer, client=client)
            if not health.online and time.time() - health.checked_at >= self.forced_recheck_after_s:
                # The user explicitly chose this peer: re-check now rather than trusting an older "offline".
                self.invalidate_health(target_peer.name)
                health = self.cached_health(target_peer, client=client)
            if not health.online:
                return PeerDecision(None, "forced_offline", refusal=(
                    f"Execution is pinned to mesh peer '{target_peer.name}', which is offline "
                    f"(no response from {target_peer.base_url}). Nothing was sent: switch the Execution Target "
                    "to Auto or Local to run here."))
            cat_state = self._catalogue_state(target_peer.name)
            if cat_state == "unauthorized":
                return PeerDecision(None, "forced_unauthorized", refusal=(
                    f"Execution is pinned to mesh peer '{target_peer.name}', which refuses this node's access token. "
                    "Nothing was sent: pair the two nodes again (Pair PIN), or switch the Execution Target to Auto "
                    "or Local."))
            if cat_state == "incompatible":
                return PeerDecision(None, "forced_incompatible", refusal=(
                    f"Execution is pinned to mesh peer '{target_peer.name}', which runs an incompatible LocalMesh "
                    "version. Nothing was sent: update both nodes, or switch the Execution Target to Auto or Local."))
            return PeerDecision(target_peer, "forced_peer")

        # a peer that refuses our token or speaks another protocol would only fail the step: not a candidate
        eligible = [p for p in eligible if self._catalogue_state(p.name) not in ("unauthorized", "incompatible")]
        if not eligible:
            return PeerDecision(None, "no_peer" if not self.peers else "no_better_peer")
        scored: list[tuple[float, MeshPeer]] = []
        # Probe the (uncached) eligible peers concurrently, so N offline peers cost one timeout, not N.
        if len(eligible) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(eligible))) as pool:
                healths = list(pool.map(lambda pr: self.cached_health(pr, client=client), eligible))
        else:
            healths = [self.cached_health(pr, client=client) for pr in eligible]
        for peer, health in zip(eligible, healths):
            if not health.online:
                continue
            # Outrank check: allow higher-tier peers, OR equal-tier peers that have a warm model / GPU VRAM headroom
            if peer.engine == "localmesh":
                effective_tier = health.tier_level if health.tier_level is not None else peer.tier
                has_warm = role.value in health.loaded_roles
                has_gpu_vram = (health.vram_free_gb or 0.0) >= 8.0
                if effective_tier < local_tier:
                    continue
                if effective_tier == local_tier and not (has_warm or has_gpu_vram):
                    continue
            score = self._score_candidate(peer, health, role)
            scored.append((score, peer))

        if not scored:
            return PeerDecision(None, "no_better_peer")
        scored.sort(key=lambda item: item[0], reverse=True)
        return PeerDecision(scored[0][1], "auto_peer")

    def select_remote_peer(
        self,
        role: SpecialistRole,
        local_tier: int,
        *,
        client: Optional[httpx.Client] = None,
        exclude: Optional[set[str]] = None,
    ) -> Optional[MeshPeer]:
        """Select the best online peer for `role` using warm-model affinity and workload-aware ranking.

        Raises ForcedPeerUnavailable when execution is pinned to a peer that is missing, offline or refusing,
        instead of silently running locally. Same decision as the route preview (`decide_peer`)."""
        decision = self.decide_peer(role, local_tier, client=client, exclude=exclude)
        if decision.refusal:
            raise ForcedPeerUnavailable(decision.refusal)
        return decision.peer

    def invoke_remote(
        self,
        peer: MeshPeer,
        role: SpecialistRole,
        prompt: str,
        *,
        max_tokens: int = 1024,
        client: Optional[httpx.Client] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> StepResult:
        """Delegate a single specialist role to a remote LocalMesh or OpenAI-compatible peer.

        Streams from the peer (tokens forwarded to `on_token`, real time-to-first-token); setting
        `cancel_event` closes the connection, which stops generation on the remote node. Peers that
        answer with plain JSON (older LocalMesh versions) are still supported.
        """
        self._record_dispatch(peer.name)
        owns = client is None
        http = client or httpx.Client(timeout=self.inference_timeout_s)
        t0 = time.perf_counter()
        target_model = (
            peer.model_map.get(role.value, "localmesh-auto")
            if peer.engine == "openai"
            else f"role:{role.value}"
        )
        first_token_ms: Optional[float] = None
        parts: list[str] = []
        try:
            with http.stream(
                "POST",
                f"{peer.base_url}/v1/chat/completions",
                headers=peer.auth_headers(),
                json={
                    "model": target_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as resp:
                resp.raise_for_status()
                if "text/event-stream" in resp.headers.get("content-type", ""):
                    usage: dict = {}
                    telemetry: dict = {}
                    done = False
                    for line in resp.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            done = True
                            break  # leaving the block closes the socket -> the peer cancels its run
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            done = True
                            break
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            err = chunk["error"]
                            raise RuntimeError(err.get("message") if isinstance(err, dict) else str(err))
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]
                        if isinstance(chunk.get("localmesh_telemetry"), dict):
                            telemetry = chunk["localmesh_telemetry"]
                        for choice in chunk.get("choices") or []:
                            delta = (choice.get("delta") or {}).get("content")
                            if delta:
                                if first_token_ms is None:
                                    first_token_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                parts.append(delta)
                                if on_token is not None:
                                    on_token(delta)
                            if choice.get("finish_reason"):
                                done = True
                    if not done and parts:
                        # the stream ended without [DONE] or a finish_reason: the peer went away mid-answer
                        raise httpx.RemoteProtocolError("stream ended before the answer was complete")
                    data = {
                        "choices": [{"message": {"content": "".join(parts)}}],
                        "usage": usage,
                        "localmesh_telemetry": telemetry,
                        "model": target_model,
                    }
                else:
                    resp.read()
                    data = resp.json()
                    if on_token is not None and data["choices"][0]["message"].get("content"):
                        on_token(data["choices"][0]["message"]["content"])
        except (httpx.HTTPError, RuntimeError, OSError) as exc:
            if parts and not (cancel_event is not None and cancel_event.is_set()):
                raise PeerStreamBroken(peer.name, "".join(parts), exc) from exc
            raise
        finally:
            if owns:
                http.close()

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {}) or {}
        telemetry = data.get("localmesh_telemetry", {}) or {}
        remote_steps = telemetry.get("steps") or []
        remote_tps = float(remote_steps[0].get("tokens_per_second", 0.0)) if remote_steps else 0.0
        remote_swap = float(telemetry.get("total_swap_time_ms", 0.0))
        remote_model = (
            str(remote_steps[0].get("model_id") or "")
            if remote_steps and isinstance(remote_steps[0], dict)
            else ""
        ) or str(data.get("model") or role.value)
        if remote_model.startswith("role:"):
            remote_model = role.value

        completion_tokens = int(usage.get("completion_tokens", 0))
        if remote_tps == 0.0 and completion_tokens > 0 and total_ms > 0:
            remote_tps = round(completion_tokens / (total_ms / 1000.0), 2)

        return StepResult(
            role=role,
            model_id=f"{peer.name}/{remote_model}",
            output=content,
            compressed_summary=HandoffPacket.compress_text(content),
            ttft_ms=first_token_ms if first_token_ms is not None else total_ms,
            generation_time_ms=total_ms,
            swap_time_ms=remote_swap,
            tokens_per_second=remote_tps,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=completion_tokens,
        )

    def probe_peer_diagnostics(self, peer: MeshPeer, *, timeout_s: float = 2.0) -> dict:
        """Fetch live CPU/RAM/VRAM/loaded-models diagnostics from a remote mesh peer."""
        t0 = time.perf_counter()
        headers = {**peer.auth_headers(), HOP_HEADER: "1"}
        if peer.engine == "localmesh":
            try:
                resp = httpx.get(f"{peer.base_url}/api/diagnostics", headers=headers, timeout=timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    node = data.get("node") or {}
                    return {
                        "name": peer.name,
                        "url": peer.base_url,
                        "is_local": False,
                        "online": True,
                        "engine": "localmesh",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "hostname": str(node.get("hostname") or peer.name)[:80],
                        "cpu_pct": _num(node.get("cpu_pct")),
                        "ram_used_gb": _num(node.get("ram_used_gb")),
                        "ram_total_gb": _num(node.get("ram_total_gb")),
                        "disk_free_gb": _num(node.get("disk_free_gb")),
                        "gpus": [
                            {
                                "name": str(g.get("name") or "GPU")[:80],
                                "vendor": str(g.get("vendor") or "")[:20],
                                "vram_total_gb": _num(g.get("vram_total_gb")) or 0.0,
                                "vram_used_gb": _num(g.get("vram_used_gb")) or 0.0,
                                "temp_c": _num(g.get("temp_c")),
                                "util_pct": _num(g.get("util_pct")),
                            }
                            for g in (node.get("gpus") or [])
                            if isinstance(g, dict)
                        ],
                        "loaded_models": [str(m)[:120] for m in (data.get("loaded_models") or []) if m is not None],
                    }
            except Exception:
                pass
        health = self.probe_peer(peer)
        return {
            "name": peer.name,
            "url": peer.base_url,
            "is_local": False,
            "online": health.online,
            "engine": peer.engine,
            "latency_ms": health.latency_ms,
            "hostname": peer.name,
            "cpu_pct": None,
            "ram_used_gb": None,
            "ram_total_gb": None,
            "disk_free_gb": None,
            "gpus": [],
            "loaded_models": health.loaded_models,
            "error": health.error,
        }

    def probe_all_diagnostics(self, *, timeout_s: float = 2.0) -> list[dict]:
        """Fetch live diagnostics across all configured mesh peers in parallel."""
        with self._lock:
            peers_copy = list(self.peers)
        if not peers_copy:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(peers_copy))) as pool:
            return list(pool.map(lambda p: self.probe_peer_diagnostics(p, timeout_s=timeout_s), peers_copy))

    def invoke_parallel(
        self,
        tasks: list[tuple[SpecialistRole, str]],
        local_tier: int,
        *,
        max_tokens: int = 1024,
        client: Optional[httpx.Client] = None,
    ) -> list[Optional[StepResult]]:
        """Fan out independent specialist tasks concurrently across distinct idle Mesh peers."""
        if not tasks:
            return []

        assignments: list[Optional[tuple[MeshPeer, SpecialistRole, str]]] = []
        for role, prompt in tasks:
            peer = self.select_remote_peer(role, local_tier, client=client)
            if peer is not None:
                # Pre-record dispatch so the next task in this burst spreads onto another idle peer
                self._record_dispatch(peer.name)
                assignments.append((peer, role, prompt))
            else:
                assignments.append(None)

        results: list[Optional[StepResult]] = [None] * len(tasks)

        def _run_one(idx: int, item: Optional[tuple[MeshPeer, SpecialistRole, str]]) -> None:
            if item is None:
                return
            peer, role, prompt = item
            try:
                results[idx] = self.invoke_remote(peer, role, prompt, max_tokens=max_tokens, client=client)
            except Exception:
                results[idx] = None

        with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
            futures = [ex.submit(_run_one, i, item) for i, item in enumerate(assignments)]
            for fut in futures:
                fut.result()

        return results
