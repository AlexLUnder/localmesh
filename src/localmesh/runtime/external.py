"""External llama-server endpoints: use a model another service already keeps in VRAM.

Example: the user's own "Qwen4 llama-server" service on :11450 holds Qwen4 35B-A3B. Loading a second copy
would not fit next to it on a 24 GB card, so LocalMesh sends those roles to the running server instead:
    localmesh serve --real --external qwen4-35b-a3b=http://127.0.0.1:11450
While the endpoint answers /health, the catalog models built on that GGUF cost no local memory and are
never started or stopped by LocalMesh; when it is down, LocalMesh falls back to its own llama-server.

Pauses: another job may stop the service on purpose for a while (on gpu-node, FLUX image turns stop Qwen4 and
leave a marker file). With --external-pause FILE, while that file exists (or the server answers 503 because
it is still loading) the server counts as *paused*: LocalMesh waits for it instead of falling back to the
small models that fit next to the GPU job.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import httpx

from localmesh.registry.catalog import ModelRegistry, ModelSpec
from localmesh.runtime.probe import probe_timeout

_ROLE_SUFFIX = re.compile(r"-(coder|reasoner|writer|vision|router|summarizer)$")
_HEALTH_TTL_S = 5.0
#: a server that is down (the alternate model, started only on demand) is asked again less often: every probe of
#: a closed port costs a connect timeout, and /health (polled by peers before each step) probes every server.
#: Waits that need to know at once (wait_until_ready, the governor) ask with fresh=True.
_DOWN_TTL_S = 30.0
#: once waiting, how long a server may be down with no pause marker (start-up gap) before LocalMesh gives up
_DOWN_GRACE_S = 60.0


class ExternalServer:
    """One OpenAI-compatible llama-server endpoint that LocalMesh does not own."""

    def __init__(self, base_url: str, *, label: str = "", pause_file: Optional[Path] = None) -> None:
        parsed = urlparse(base_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"External server URL must be http(s)://host:port, got '{base_url}'")
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[: -len("/v1")]
        self.base_url = f"{parsed.scheme}://{parsed.netloc}{path}"
        self.label = label or self.base_url
        self._lock = threading.Lock()
        self.pause_file = Path(pause_file) if pause_file else None
        self._health: tuple[float, bool] = (0.0, False)
        self._loading = False
        self._ctx: Optional[int] = None
        self._vision: Optional[bool] = None
        self._build: Optional[str] = None

    def healthy(self, *, fresh: bool = False) -> bool:
        """GET /health, cached a few seconds (selection asks on every request)."""
        now = time.monotonic()
        with self._lock:
            checked_at, ok = self._health
            ttl = _HEALTH_TTL_S if (ok or self._loading) else _DOWN_TTL_S
            if not fresh and checked_at and now - checked_at < ttl:
                return ok
        loading = False
        try:
            code = httpx.get(f"{self.base_url}/health", timeout=probe_timeout(self.base_url, 1.5)).status_code
            ok, loading = code == 200, code == 503  # llama-server answers 503 while it loads the model
        except httpx.HTTPError:
            ok = False
        with self._lock:
            was_ok = self._health[1]
            self._health = (time.monotonic(), ok)
            self._loading = loading
            if ok and not was_ok:
                # restarted: re-read its context and modalities (the last ones are kept while it is paused)
                self._ctx = None
                self._vision = None
                self._build = None  # the user may have updated the engine while it was down
        return ok

    def paused(self) -> bool:
        """Down on purpose for a while: the pause marker exists, or the server is still loading its model."""
        if self.healthy():
            return False
        if self._loading:
            return True
        try:
            return bool(self.pause_file and self.pause_file.exists())
        except OSError:
            return False

    def paused_for_s(self) -> Optional[int]:
        """Seconds since the pause marker was written (the start of the other job's GPU turn), if known."""
        try:
            if self.pause_file and self.pause_file.exists():
                return max(0, int(time.time() - self.pause_file.stat().st_mtime))
        except OSError:
            pass
        return None

    def wait_until_ready(self, max_wait_s: float, cancel_event: Optional[threading.Event] = None,
                         poll_s: float = 3.0) -> bool:
        """Block while the server is paused. True once it is healthy; False on timeout, cancel, or when it stays
        down without a pause marker (a crash, not a pause): the caller then falls back to local models."""
        deadline = time.monotonic() + max_wait_s
        down_since: Optional[float] = None
        while time.monotonic() < deadline:
            if self.healthy(fresh=True):
                return True
            if self.paused():
                down_since = None
            else:
                down_since = down_since or time.monotonic()
                if time.monotonic() - down_since > _DOWN_GRACE_S:  # marker removed but nothing came up
                    return False
            if cancel_event is not None:
                if cancel_event.wait(poll_s):
                    return False
            else:
                time.sleep(poll_s)
        return False

    def ctx_size(self, default: int = 8192) -> int:
        """Context window of the running server (/props), so prompts are fitted to it."""
        if self._ctx is not None:
            return self._ctx
        try:
            props = httpx.get(f"{self.base_url}/props", timeout=probe_timeout(self.base_url, 3.0)).json()
            n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
            self._ctx = int(n_ctx) if n_ctx else default
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return default
        return self._ctx


    def vision(self, *, cached_only: bool = False) -> bool:
        """True when the server accepts images (started with --mmproj: /props reports modalities.vision).
        With cached_only, the last known answer is used without asking (the server may be paused)."""
        if self._vision is not None or cached_only:
            return bool(self._vision)
        try:
            props = httpx.get(f"{self.base_url}/props", timeout=probe_timeout(self.base_url, 3.0)).json()
            self._vision = bool((props.get("modalities") or {}).get("vision"))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return False
        return self._vision


    def build_info(self) -> str:
        """The server's engine build (/props build_info, e.g. "b6870-3f9e2a1"); "" when unknown."""
        if self._build is not None:
            return self._build
        try:
            props = httpx.get(f"{self.base_url}/props", timeout=probe_timeout(self.base_url, 3.0)).json()
            self._build = str(props.get("build_info") or "")
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return ""
        return self._build


class _ExternalProcess:
    """Stands in for a Popen: 'alive' while the endpoint is healthy; LocalMesh never kills it."""

    pid = -1

    def __init__(self, server: ExternalServer) -> None:
        self.server = server

    def poll(self) -> Optional[int]:
        return None if self.server.healthy() else 1

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def wait(self, timeout: Optional[float] = None) -> int:
        return 0


def _base_id(model_id: str) -> str:
    return _ROLE_SUFFIX.sub("", model_id.lower())


def parse_external_specs(values: Iterable[str], registry: ModelRegistry, *,
                         pause_file: Optional[Path] = None) -> dict[str, ExternalServer]:
    """'MODEL=URL' entries -> {GGUF filename: server}. MODEL is a catalog id (with or without the
    role suffix, e.g. 'qwen4-35b-a3b') or a GGUF filename; every role built on that file is served."""
    out: dict[str, ExternalServer] = {}
    for raw in values:
        for item in (p.strip() for p in raw.split(",")):
            if not item:
                continue
            key, sep, url = item.partition("=")
            if not sep:
                raise ValueError(f"--external expects MODEL=URL, got '{item}'")
            key = key.strip()
            filenames = {
                m.filename
                for m in registry.models
                if key.lower() in {m.id.lower(), _base_id(m.id), m.filename.lower()}
            }
            if not filenames:
                raise ValueError(f"--external: '{key}' is not a model id or GGUF filename in the catalog")
            server = ExternalServer(url, label=key, pause_file=pause_file)
            for fname in filenames:
                out[fname] = server
    return out


def external_for(model: ModelSpec, servers: dict[str, ExternalServer]) -> Optional[ExternalServer]:
    """The healthy external server for this model's GGUF. A vision model (one with a projector) is served
    externally only when that server was started with its projector and accepts images."""
    srv = servers.get(model.filename)
    if srv is None or not srv.healthy():
        return None
    if model.mmproj_filename and not srv.vision():
        return None
    return srv


def paused_server_for_role(role, registry: ModelRegistry, servers: dict[str, ExternalServer]) -> Optional[tuple[ExternalServer, ModelSpec]]:
    """The paused external server that would serve this role, with the model it serves for it."""
    for model in registry.models:
        if model.role != role:
            continue
        srv = servers.get(model.filename)
        if srv is None or (model.mmproj_filename and not srv.vision(cached_only=True)):
            continue
        if srv.paused():
            return srv, model
    return None


def local_reservation_gb(servers: dict[str, ExternalServer], registry: ModelRegistry, local_hosts: set[str]) -> float:
    """GPU memory to leave to external servers that run on THIS machine and are up or paused.

    A snapshot of the free VRAM is not enough: a llama-server with lazy/mmap loading holds little right after
    a restart and grows to its full size as it is used. Seen on gpu-node: after a restart of the external Qwen4,
    LocalMesh measured 22 GB "free", then loaded a 26B model beside it and both slowed down."""
    total = 0.0
    seen: set[int] = set()
    for srv in servers.values():
        if id(srv) in seen:
            continue
        seen.add(id(srv))
        host = (urlparse(srv.base_url).hostname or "").lower()
        if host not in local_hosts or not (srv.healthy() or srv.paused()):
            continue
        names = {f for f, s in servers.items() if s is srv}
        vision = srv.vision(cached_only=True)  # the projector's memory only when the server loaded one
        total += max((m.est_vram_gb for m in registry.models
                      if m.filename in names and (vision or not m.mmproj_filename)), default=0.0)
    return round(total, 2)
