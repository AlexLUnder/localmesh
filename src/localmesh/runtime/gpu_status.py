"""Who is using the GPU: read-only status of other services that share the card.

LocalMesh does not arbitrate the GPU. On the reference setup the image worker (FLUX) already does: it
waits for the LLM server to finish its current request, stops it, renders, and starts it again, with a
guaranteed share for each side. A second controller would only fight that one. What LocalMesh adds is
the view: which service holds the card now and for how long, so a waiting request says why it waits.

A neighbour is any service with a JSON health endpoint; these optional fields are understood:
    turn   "idle" | "preparing" | "flux" | "restoring"   (the image worker's turn state)
    warm   true while its model is loaded on the GPU
    busy   true while a job holds the shared GPU lock
    serve --gpu-neighbor flux=http://100.96.72.125:11436/health
"""

from __future__ import annotations

import threading
import time
from typing import Iterable, Optional
from urllib.parse import urlparse

import httpx

_TTL_S = 3.0
#: neighbour states in which it owns (or is taking) the GPU
HOLDING_STATES = {"active", "preparing"}


class GpuNeighbor:
    def __init__(self, name: str, url: str) -> None:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"GPU neighbour URL must be http(s)://host:port/path, got '{url}'")
        self.name = name.strip()
        self.url = url.strip()
        self._lock = threading.Lock()
        self._cached: tuple[float, dict] = (0.0, {})

    def status(self) -> dict:
        """{"name", "reachable", "state": idle|preparing|active|restoring|unknown, "rendering", "warm"}."""
        now = time.monotonic()
        with self._lock:
            at, cached = self._cached
            if cached and now - at < _TTL_S:
                return cached
        out = {"name": self.name, "reachable": False, "state": "unknown", "rendering": False, "warm": False}
        try:
            resp = httpx.get(self.url, timeout=2.0)
            body = resp.json() if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            body = None
        if isinstance(body, dict):
            turn = str(body.get("turn") or "").lower()
            warm, busy = bool(body.get("warm")), bool(body.get("busy"))
            if turn == "flux":
                state = "active"
            elif turn in {"preparing", "restoring", "idle"}:
                state = turn
            else:
                state = "active" if (warm or busy) else "idle"
            out.update(reachable=True, state=state, rendering=busy, warm=warm)
        with self._lock:
            self._cached = (time.monotonic(), out)
        return out


def parse_gpu_neighbors(values: Optional[Iterable[str]]) -> list[GpuNeighbor]:
    """'NAME=URL' entries (comma-separated or repeated)."""
    out: list[GpuNeighbor] = []
    for raw in values or []:
        for item in (p.strip() for p in raw.split(",")):
            if not item:
                continue
            name, sep, url = item.partition("=")
            if not sep or not name.strip():
                raise ValueError(f"--gpu-neighbor expects NAME=URL, got '{item}'")
            out.append(GpuNeighbor(name, url))
    return out


def gpu_status(external_servers: Iterable, neighbors: Iterable[GpuNeighbor]) -> Optional[dict]:
    """Holder of the GPU as far as LocalMesh can tell, or None when nothing is configured.

    external_servers: runtime.external.ExternalServer objects (the LLM services LocalMesh uses but does not own).
    """
    servers = list({id(s): s for s in external_servers}.values())
    neigh = [n.status() for n in neighbors]
    if not servers and not neigh:
        return None
    llm = []
    for srv in servers:
        if srv.healthy():
            state = "ready"
        elif srv.paused():
            state = "paused"
        else:
            state = "down"
        llm.append({"name": srv.label, "state": state, "paused_for_s": srv.paused_for_s() if state == "paused" else None})
    holder: Optional[str] = None
    kind: Optional[str] = None
    since_s: Optional[int] = None
    holding = next((n for n in neigh if n["state"] in HOLDING_STATES), None)
    ready = next((s for s in llm if s["state"] == "ready"), None)
    paused = next((s for s in llm if s["state"] == "paused"), None)
    if ready is not None and holding is None:
        holder, kind = ready["name"], "llm"
    elif holding is not None:
        holder, kind = holding["name"], "neighbor"
        since_s = paused["paused_for_s"] if paused else None
    elif paused is not None:
        holder, kind, since_s = None, "other", paused["paused_for_s"]
    return {"holder": holder, "holder_kind": kind, "since_s": since_s, "llm": llm, "neighbors": neigh}
