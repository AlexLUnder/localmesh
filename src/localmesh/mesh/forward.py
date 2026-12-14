"""Media jobs forwarded to an explicitly allowed GPU node, with the result kept on the entry node (#151, D8).

The owner allows it per peer and per media kind (images, video, music, parts) in Settings -> Network and devices;
nothing is forwarded otherwise. A kind is either "on" (made on that node, or refused with the route preview's
words when it cannot be used) or "prefer" (made there, else here, and the answer says so).

The entry node owns the record. One id links the request, the chat, Activity and the file:

* its job log row has the entry job id, the kind's own words, and a ``forward`` field (peer, the id on the peer,
  limited, the copy state);
* the request goes to the peer's own media route with the peer's token and an Idempotency-Key derived from the
  entry id, so a retry, a reconnect or a restart of the entry node never renders twice on the GPU node;
* the entry node polls the peer, mirrors its phases and its Stop states, and forwards Stop;
* once done, it downloads the files (bounded size, timeout, content type checked, names sanitized) into its own
  library under the entry id, and records the result in the chat. A failed download is "done on <peer>, not
  copied" with Retry copy, never a success.

State machine of a forwarded job (job log states; ``copy`` is separate)::

    queued --submit ok--> queued/running (mirrored from the peer)
       |                     |-- peer: completed --> running (phase transfer, save) --copy ok--> completed, copy=copied
       |                     |                                                    \\-copy failed-> completed, copy=failed
       |                     |                                                         (Retry copy: copy=copying -> ...)
       |                     |-- peer: failed / cancelled --> failed / cancelled (Stop: stopped)
       |                     |-- peer forgot the job (404) --> interrupted (Retry sends the request again)
       |                     \\-- entry restarted --> the next start resumes polling (reconcile hands it over)
       \\-- peer offline / refuses / cannot --> refused before anything is recorded (or made here with "prefer")

A peer without job status support (an older LocalMesh) is "limited": only its existing media routes are used
(videos, songs and parts are polled on their own routes; an image waits for the peer's answer and cannot be
stopped), and the route line says so.

Never sent to the peer: this node's own token, other peers' tokens, the chat id, anything the media route does not
take.
"""

from __future__ import annotations

from dataclasses import dataclass
import base64
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional
import uuid

import httpx

from localmesh import media_chat
from localmesh.mesh.coordinator import HOP_HEADER, MEDIA_FORWARD_KINDS, MEDIA_FORWARD_MODES
from localmesh.storage.jobs import (ACTIVE_STATES, FINISHED_STATES, STALE_COPY, STOP_REQUESTED, PhaseClock,
                                    StopMixin, forward_view, stop_confirm_s)

if TYPE_CHECKING:
    from localmesh.mesh.catalogue import PeerCatalogue
    from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer
    from localmesh.storage.jobs import JobLog
    from localmesh.storage.library import MediaLibrary

_log = logging.getLogger("localmesh.forward")

#: job kind -> the catalogue function and the forwarding rule's key
KIND_FN = {"image": "images", "video": "video", "music": "music", "part": "parts"}
FN_KIND = {v: k for k, v in KIND_FN.items()}
_NOUN = {"image": "image", "video": "video", "music": "song", "part": "printable part"}

SUBMIT_PATH = {"image": "/v1/images/generations", "video": "/v1/videos", "music": "/api/music", "part": "/api/cad/jobs"}
#: the only request fields sent to the peer (never the chat id, never a token)
BODY_FIELDS = {
    "image": ("prompt", "n", "size", "quality", "seed", "steps", "guidance_scale", "reference_images_base64"),
    "video": ("prompt", "seconds", "size", "quality", "seed", "negative_prompt", "input_reference_base64"),
    "music": ("prompt", "caption", "lyrics", "instrumental", "language", "duration", "bpm", "seed", "steps", "title",
              "group_id", "variant"),
    "part": ("prompt", "code", "check_size", "max_rounds"),
}
#: the files a result may have, by kind, and their content types (the library's own)
FILE_TYPES = {
    "image": {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"},
    "video": {".mp4": "video/mp4"},
    "music": {".mp3": "audio/mpeg", ".flac": "audio/flac"},
    "part": {".stl": "model/stl", ".3mf": "model/3mf", ".scad": "text/plain"},
}
MAX_FILE_BYTES = {"image": 50 * 1024**2, "video": 1024**3, "music": 200 * 1024**2, "part": 100 * 1024**2}
MAX_JOB_BYTES = 2 * 1024**3
MAX_FILES = 8
#: a peer's JSON answer (a job id, a status) is small; a limited peer's image answer carries the images in base64
MAX_ANSWER_BYTES = 1024**2
MAX_IMAGE_ANSWER_BYTES = MAX_FILES * (MAX_FILE_BYTES["image"] * 4 // 3 + 1024)
#: a copy's temporary folder in the library root older than this is a crash's leftover (removed at start)
STALE_TMP_S = 3600.0
#: what the peer's result metadata may carry into the entry library
EXTRA_KEYS = {"image": ("width", "height", "steps"), "video": ("seconds", "size"),
              # music: what a song was made with travels with it (#156), so "Same settings again" works on the copy
              "music": ("title", "caption", "lyrics", "language", "duration", "notice", "instrumental", "bpm", "seed",
                        "steps", "model", "model_version", "lm", "group_id", "variant"),
              "part": ("report", "summary")}

_REMOTE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_LIB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

FEATURE = "job_status"


def safe_name(name: Any, kind: str) -> Optional[str]:
    """A file name from a peer, made safe: no directory part, only [A-Za-z0-9_.-], no leading dot, at most 64
    characters, and an extension the kind's results have. None when nothing safe is left."""
    if not isinstance(name, str):
        return None
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", base).lstrip(".")
    if len(base) > 64:
        stem, ext = os.path.splitext(base)
        base = stem[: 64 - len(ext)] + ext
    if not base or set(base) <= {".", "_"}:
        return None
    if os.path.splitext(base)[1].lower() not in FILE_TYPES.get(kind, {}):
        return None
    return base


#: the longest a peer's estimate may say (a week): anything above is not an estimate but a broken or hostile peer
_ESTIMATE_MAX_S = 7 * 86400


def _estimate(raw: Any) -> Optional[dict[str, Any]]:
    """A peer's estimate (D12) in its known shape, or None: {low_s, high_s, samples, covers}. A peer's JSON can hold
    Infinity or NaN (Python reads them as floats): such a bound, a negative or an absurd one gives None, never an
    error that would end the forwarded job while the peer still renders it."""
    if not isinstance(raw, dict):
        return None

    def num(v: Any) -> Optional[float]:
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return f if math.isfinite(f) else None

    lo, hi = num(raw.get("low_s")), num(raw.get("high_s"))
    if lo is None or hi is None or lo < 0 or hi < lo or hi > _ESTIMATE_MAX_S:
        return None
    n = num(raw.get("samples") or 0)
    samples = int(min(max(n or 0.0, 0.0), 1_000_000))
    return {"low_s": int(lo), "high_s": int(hi), "samples": samples,
            "covers": "queue" if raw.get("covers") == "queue" else "render"}


def _short(text: Any, limit: int = 300) -> str:
    return " ".join(str(text or "").split())[:limit]


@dataclass
class Decision:
    """Where a media job of one kind goes: "local", "forward" or "refuse" (with the preview's words)."""

    action: str
    reason: str
    peer: Optional["MeshPeer"] = None
    peer_name: str = ""
    refusal: Optional[str] = None
    notice: Optional[str] = None
    limited: bool = False
    mode: str = ""
    entry: Optional[dict[str, Any]] = None


def refusal_text(kind: str, peer: str, reason: str, detail: str = "") -> str:
    """The words of a refusal: the route preview and the send say exactly the same."""
    head = f"This {_NOUN.get(kind, 'job')} is set to be made on {peer}"
    tail = {
        "forward_missing": ", which is no longer configured. Nothing was sent: change it in Settings → Network and "
                           "devices.",
        "forward_offline": ", which is offline (no response). Nothing was sent: try again when it is on, or allow "
                           "\"there, else here\" in Settings → Network and devices.",
        "forward_unauthorized": ", which refuses this node's access token. Nothing was sent: pair the two nodes "
                                "again (Pair PIN).",
        "forward_incompatible": ", which runs an incompatible LocalMesh version. Nothing was sent: update both "
                                "nodes.",
        "forward_unable": f", which cannot make it{f' ({detail})' if detail else ''}. Nothing was sent: set it up "
                          "there, or change the setting in Settings → Network and devices.",
    }.get(reason, ", which cannot be used now. Nothing was sent.")
    return head + tail


def fallback_notice(peer: str, reason: str) -> str:
    why = {"forward_offline": "is offline", "forward_unauthorized": "refuses this node's access",
           "forward_incompatible": "runs an incompatible version", "forward_missing": "is no longer configured",
           }.get(reason, "cannot make it now")
    return f"{peer} {why}: made on this node instead."


class _Unreachable(Exception):
    """The peer did not answer (connection refused, timeout)."""


class _Ambiguous(_Unreachable):
    """The request may have reached the peer but its answer was lost (a read timeout, a dropped connection): a
    submit is sent again with the same key, never treated as "nothing was sent"."""


class _PeerAnswer(Exception):
    """The peer answered with an error status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class _CopyError(Exception):
    pass


def _peer_message(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return f"HTTP {r.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        msg = (err.get("message") if isinstance(err, dict) else None) or body.get("detail")
        if msg:
            return _short(msg, 300)
    return f"HTTP {r.status_code}"


class ForwardedJob(StopMixin):
    """A job the entry node sent to a peer: its record here (state, phases, Stop, copy)."""

    def __init__(self, fw: "MediaForwarder", job_id: str, kind: str, peer: str, *, session_id: Optional[str],
                 prompt: str, body: dict[str, Any], limited: bool, created_at: Optional[float] = None) -> None:
        self._fw = fw
        self._kind = kind
        self.id = job_id
        self.kind = kind
        self.peer = peer
        self.session_id = session_id
        self.prompt = prompt
        self.body = body
        self.limited = limited
        self.created_at = float(created_at or time.time())
        self.status = "queued"  # job log state
        self.remote_id: Optional[str] = None
        self.remote_state = ""
        self.progress: Optional[int] = None
        self.stop: Optional[dict[str, Any]] = None
        self.stop_sent = False
        self.copy = ""  # "", "copying", "copied", "failed"
        self.copy_error = ""
        self.error = ""
        self.library_ids: list[str] = []
        self.extra: dict[str, Any] = {}
        self.estimate: Optional[dict[str, Any]] = None  # the peer's estimate of its render (D12)
        self.files: list[str] = []
        self.inline: list[bytes] = []  # a limited peer's image answer (the bytes came with it)
        self.phases = PhaseClock(fw.job_log, job_id)
        self.done = threading.Event()
        self.lock = threading.RLock()
        self.logged = False

    # -- StopMixin --------------------------------------------------------------------------------
    def _stop_status_value(self) -> Any:
        return self.status

    def _stop_value(self) -> Optional[dict]:
        return self.stop

    def _set_stop(self, rec: dict) -> None:
        self.stop = rec
        self.persist()

    def _store_stop(self, rec: dict) -> None:
        self.stop = rec

    # -- state ------------------------------------------------------------------------------------
    def meta(self) -> dict[str, Any]:
        out: dict[str, Any] = {"peer": self.peer, "remote_id": self.remote_id, "limited": self.limited,
                               "copy": self.copy, "copy_error": self.copy_error}
        # what a restart needs to submit again with the same key (the request as sent; never reference images)
        if not self.remote_id and not any(k.endswith("base64") for k in self.body):
            out["body"] = self.body
        return out

    def persist(self) -> None:
        if not self.logged:
            return
        stop = self.stop or {}
        self._fw.job_log.update(self.id, state=self.status, error=self.error,
                                result={"library_ids": self.library_ids} if self.library_ids else {},
                                stop_state=str(stop.get("state") or ""), stop_reason=str(stop.get("reason") or ""),
                                forward=self.meta(), title=self.title())

    def set_status(self, status: str, **fields: Any) -> None:
        with self.lock:
            for k, v in fields.items():
                setattr(self, k, v)
            changed = status != self.status
            self.status = status
            if changed:
                self._stop_resolved(status)
                if status == "failed":
                    self._fw.job_log.drop_keys(self.id)  # a failed job does not hold its resubmit key
                if status in FINISHED_STATES:
                    self.phases.end()
            self.persist()

    def title(self) -> str:
        return _short(self.extra.get("title") or self.prompt or _NOUN.get(self.kind, "job"), 120)

    def public_status(self) -> str:
        """completed only once the files are here; not_copied when the copy failed; copying during Retry copy."""
        if self.status == "completed":
            return {"copied": "completed", "failed": "not_copied", "copying": "copying"}.get(self.copy, "running")
        return self.status

    def view(self) -> dict[str, Any]:
        return forward_view(self.meta())


class MediaForwarder:
    """The entry node's side of forwarding: the rules, the decision, the forwarded jobs."""

    poll_s = 2.0
    submit_timeout_s = 20.0
    image_timeout_s = 1800.0  # a limited peer answers an image only when it is drawn
    give_up_s = 6 * 3600.0  # a peer that stopped answering for this long: the job failed
    download_deadline_s = 900.0
    offline_recheck_s = 5.0

    def __init__(self, *, coord: "MeshCoordinator", catalogue: "PeerCatalogue", job_log: "JobLog",
                 library: "MediaLibrary", store_getter: Callable[[], Any], save_rules: Callable[[], None],
                 node_name: Callable[[], str]) -> None:
        self.coord = coord
        self.catalogue = catalogue
        self.job_log = job_log
        self.library = library
        self._store = store_getter
        self._save_rules = save_rules
        self.node_name = node_name
        self.jobs: dict[str, ForwardedJob] = {}
        self.lock = threading.RLock()
        self.closed = threading.Event()
        #: (peer, timeout) -> an HTTP client whose base URL is the peer (tests give a TestClient of a second app)
        self.client_factory: Callable[["MeshPeer", httpx.Timeout], httpx.Client] = (
            lambda peer, timeout: type(self).default_client_factory(peer, timeout))

    @staticmethod
    def default_client_factory(peer: "MeshPeer", timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(base_url=peer.base_url, timeout=timeout)

    # -- the rules (mesh config, owner only to change) -----------------------------------------------
    def rules(self) -> dict[str, dict[str, str]]:
        with self.coord._lock:
            return {k: dict(v) for k, v in self.coord.media_forward.items()}

    def set_rule(self, peer: str, fn: str, mode: str) -> dict[str, dict[str, str]]:
        """Allow (mode "on" / "prefer") or stop ("off") forwarding one kind to one peer. Allowing a kind on a peer
        moves it from any other peer: one node per kind."""
        if fn not in MEDIA_FORWARD_KINDS:
            raise ValueError(f"kind must be one of {', '.join(MEDIA_FORWARD_KINDS)}.")
        if mode not in ("off", *MEDIA_FORWARD_MODES):
            raise ValueError("mode must be off, on or prefer.")
        with self.coord._lock:
            target = next((p for p in self.coord.peers if p.name == peer), None)
            if mode != "off":
                if target is None:
                    raise LookupError(f"No mesh peer named '{peer}'.")
                if target.engine != "localmesh":
                    raise ValueError("Media jobs can only be forwarded to another LocalMesh node.")
                self.coord.media_forward[fn] = {"peer": target.name, "mode": mode}
            elif self.coord.media_forward.get(fn, {}).get("peer") == peer:
                self.coord.media_forward.pop(fn, None)
        self._save_rules()
        return self.rules()

    # -- the decision (route preview and send share it) ---------------------------------------------
    def decide(self, kind: str, *, hop: bool = False, fetch: bool = False) -> Decision:
        fn = KIND_FN.get(kind)
        rule = self.rules().get(fn or "")
        if not rule or hop:
            # a request that already came from another node is never forwarded again (no loops)
            return Decision("local", "media_local")
        name, mode = rule["peer"], rule.get("mode", "on")
        peer = next((p for p in self.coord.peers if p.name == name), None)
        problem, detail, entry, limited = "", "", None, False
        if peer is None:
            problem = "forward_missing"
        elif peer.engine != "localmesh":
            problem, detail = "forward_unable", "not a LocalMesh node"
        else:
            entry = self.catalogue.entry_of(name)
            if fetch and (entry is None or entry.get("state") == "configured" or (
                    entry.get("state") in ("offline", "unauthorized")
                    and time.time() - float(entry.get("checked_at") or 0) >= self.offline_recheck_s)):
                entry = self.catalogue.fetch_one(name)  # a send never trusts an old "offline"
            state = (entry or {}).get("state")
            if state == "offline":
                problem = "forward_offline"
            elif state == "unauthorized":
                problem = "forward_unauthorized"
            elif state == "incompatible":
                problem = "forward_incompatible"
            elif entry is not None and state not in (None, "configured"):
                limited = state == "limited" or FEATURE not in (entry.get("features") or [])
                f = (entry.get("functions") or {}).get(fn) or {}
                refused_before = None if fetch else self._route_refused(name, kind)  # a send asks again
                if refused_before is not None:  # the last send was refused there: the preview says so too
                    problem, detail = "forward_unable", refused_before
                elif limited and fn not in (entry.get("functions") or {}):
                    # an older node does not say what it makes: its media route must at least exist
                    if self._route_exists(peer, kind, fetch=fetch) is False:
                        problem, detail = "forward_unable", "an older LocalMesh without this media route for this node"
                elif f.get("state") not in ("ready", "busy", "configured"):
                    problem = "forward_unable"
                    detail = _short(f.get("missing") or "not set up there", 120)
        if problem:
            if mode == "prefer":
                return Decision("local", "media_forward_fallback", peer=peer, peer_name=name,
                                notice=fallback_notice(name, problem), mode=mode, entry=entry)
            return Decision("refuse", problem, peer=peer, peer_name=name, mode=mode, entry=entry,
                            refusal=refusal_text(kind, name, problem, detail))
        return Decision("forward", "media_forward_limited" if limited else "media_forward", peer=peer,
                        peer_name=name, limited=limited, mode=mode, entry=entry)

    #: an older node's media routes, as last probed: {(peer, kind): (exists, when)}
    route_ttl_s = 120.0

    def _route_refused(self, peer: str, kind: str) -> Optional[str]:
        hit = self.__dict__.get("_refused", {}).get((peer, kind))
        if hit is not None and time.time() - hit[1] < self.route_ttl_s:
            return hit[0]
        return None

    def _route_exists(self, peer: "MeshPeer", kind: str, *, fetch: bool) -> Optional[bool]:
        """Whether an older peer has the kind's media route for this node's token (None: not known yet; a probe
        runs in the background). GET on a POST-only route answers 405 when the route exists."""
        cache: dict[tuple[str, str], tuple[bool, float]] = self.__dict__.setdefault("_routes", {})
        key = (peer.name, kind)
        hit = cache.get(key)
        if hit is not None and time.time() - hit[1] < self.route_ttl_s:
            return hit[0]

        def probe() -> Optional[bool]:
            path = {"image": SUBMIT_PATH["image"], "video": "/v1/videos", "music": "/api/music",
                    "part": "/api/cad/jobs"}[kind]
            try:
                r = self._request(peer, "GET", path, timeout=5.0)
            except (_Unreachable, _PeerAnswer):
                return None
            ok = r.status_code in (200, 405)
            cache[key] = (ok, time.time())
            return ok

        if fetch:
            return probe()
        threading.Thread(target=probe, daemon=True, name="forward-route-probe").start()
        return hit[0] if hit is not None else None

    def preview(self, kind: str) -> Optional[dict[str, Any]]:
        """The route preview of a media kind with a rule (None without one: made here as before)."""
        d = self.decide(kind)
        if d.reason == "media_local":
            return None
        fn = ((d.entry or {}).get("functions") or {}).get(KIND_FN[kind]) or {}
        base = {"node_state": (d.entry or {}).get("state"), "limited": d.limited, "forward_mode": d.mode}
        if d.action == "refuse":
            return {**base, "where": "refused", "node": d.peer_name, "model": None, "reason": d.reason,
                    "refused": True, "refusal": d.refusal}
        if d.action == "local":
            return {**base, "fallback": True, "notice": d.notice, "forward_peer": d.peer_name}
        return {**base, "where": "peer", "node": d.peer_name, "model": fn.get("model"), "reason": d.reason,
                "function_state": fn.get("state")}

    @staticmethod
    def refusal_response(d: Decision, status: int = 503) -> Any:
        from fastapi.responses import JSONResponse

        msg = d.refusal or "Not sent."
        return JSONResponse(status_code=status, content={
            "detail": msg, "error": {"message": msg, "type": "forward_refused", "code": d.reason},
            "localmesh_route": {"where": "refused", "node": d.peer_name, "reason": d.reason}})

    # -- HTTP to the peer ---------------------------------------------------------------------------
    def _headers(self, peer: "MeshPeer", job: Optional[ForwardedJob] = None) -> dict[str, str]:
        """The peer's own token and the hop mark; never this node's token or another peer's."""
        h = {**peer.auth_headers(), HOP_HEADER: "1"}
        if job is not None:
            h["Idempotency-Key"] = f"forward:{job.id}"
        return h

    def _peer(self, name: str) -> "MeshPeer":
        peer = next((p for p in self.coord.peers if p.name == name), None)
        if peer is None:
            raise _PeerAnswer(404, f"{name} is no longer configured on this node.")
        return peer

    def _request(self, peer: "MeshPeer", method: str, path: str, *, timeout: float, job: Optional[ForwardedJob] = None,
                 json_body: Optional[dict] = None, extra_headers: Optional[dict] = None,
                 max_bytes: int = MAX_ANSWER_BYTES) -> httpx.Response:
        """One request to the peer; its answer is read up to `max_bytes` (more is a bad answer, never kept).
        _Unreachable when nothing reached the peer (no connection); _Ambiguous when it may have."""
        headers = {**self._headers(peer, job), **(extra_headers or {})}
        try:
            client = self.client_factory(peer, httpx.Timeout(timeout, connect=min(10.0, timeout)))
        except (httpx.TransportError, OSError) as exc:
            raise _Unreachable(_short(f"{type(exc).__name__}: {exc}", 160)) from exc
        try:
            with client.stream(method, path, json=json_body, headers=headers) as r:
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise _PeerAnswer(502, f"the answer is larger than {max_bytes // 1024} KB")
                kept = {k: v for k, v in r.headers.items() if k.lower() not in ("content-encoding", "content-length",
                                                                               "transfer-encoding")}
                return httpx.Response(r.status_code, headers=kept, content=bytes(buf), request=r.request)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.UnsupportedProtocol) as exc:
            raise _Unreachable(_short(f"{type(exc).__name__}: {exc}", 160)) from exc
        except (httpx.TransportError, OSError) as exc:
            raise _Ambiguous(_short(f"{type(exc).__name__}: {exc}", 160)) from exc
        finally:
            client.close()

    # -- starting a job -------------------------------------------------------------------------------
    @staticmethod
    def new_id(kind: str) -> str:
        return {"image": f"img_{uuid.uuid4().hex[:16]}", "video": f"video_{uuid.uuid4().hex[:20]}",
                "music": f"music_{uuid.uuid4().hex[:20]}"}.get(kind) or uuid.uuid4().hex[:12]

    def start(self, kind: str, d: Decision, fields: dict[str, Any], *, session_id: Optional[str], prompt: str,
              stored: Optional[dict] = None, retryable: bool = True, not_retryable_reason: str = "",
              in_retry: bool = False, project_id: Optional[str] = None) -> tuple[Optional[ForwardedJob], Any]:
        """(job, None) once the peer took it, or (None, response) when it refused (the route returns it), or
        (None, Decision) when "prefer" falls back here (the route runs it locally and says so)."""
        assert d.peer is not None
        body = {k: fields[k] for k in BODY_FIELDS[kind] if fields.get(k) is not None}
        job = ForwardedJob(self, self.new_id(kind), kind, d.peer.name, session_id=session_id, prompt=prompt,
                           body=body, limited=d.limited)
        if kind == "video":
            job.extra.update(seconds=str(body.get("seconds") or 5), size=body.get("size") or "")
        if kind == "music":  # an A/B take is one of its pair from the start (#156)
            job.extra.update({k: body[k] for k in ("group_id", "variant") if body.get(k)})
        sync_submit = not (kind == "image" and d.limited)  # a limited peer answers an image only once it is drawn
        if sync_submit:
            job.phases.log = None  # nothing is recorded before the peer took it
            job.phases.start("forward", f"to {d.peer.name}")
            try:
                self._submit(job)
            except _Ambiguous:
                # the peer may have it: recorded here and sent again with the same key in the background (the
                # peer answers with the job it already has), never "nothing was sent" nor made twice
                job.phases.start("forward", f"{d.peer.name} did not answer: asking again")
            except _Unreachable as exc:
                self.catalogue.mark(d.peer.name, "offline", str(exc))
                return None, self._after_failed_submit(kind, d, "forward_offline")
            except _PeerAnswer as exc:
                if exc.status == 401:
                    self.catalogue.mark(d.peer.name, "unauthorized", "HTTP 401")
                    return None, self._after_failed_submit(kind, d, "forward_unauthorized")
                if exc.status in (403, 404, 405):  # the route is not there for this node (older version, scope)
                    self.__dict__.setdefault("_refused", {})[(d.peer.name, kind)] = (exc.message, time.time())
                    return None, self._after_failed_submit(kind, d, "forward_unable", exc.message)
                from fastapi.responses import JSONResponse

                msg = f"{d.peer.name}: {exc.message}"
                return None, JSONResponse(status_code=exc.status if 400 <= exc.status < 500 else 502, content={
                    "detail": msg, "error": {"message": msg, "type": "forward_error"}})
        # recorded: the job log row (same id everywhere), the chat, Activity
        self.job_log.create(job.id, kind, state=job.status, title=job.title(), session_id=session_id,
                            request=stored, retryable=retryable and bool(stored),
                            not_retryable_reason=not_retryable_reason, created_at=job.created_at)
        job.logged = True
        job.phases.log = self.job_log
        for seq, item in enumerate(job.phases.items):  # the forward phase measured before the row existed
            self.job_log.phase_start(job.id, item["phase"], item.get("detail", ""), item["started_at"], seq)
            if "ended_at" in item:
                self.job_log.phase_end(job.id, seq, item["ended_at"], item.get("duration_s"))
        job.persist()
        if not in_retry:
            media_chat.start(self._store(), session_id, kind, prompt, project_id)
        with self.lock:
            self.jobs[job.id] = job
            self._evict()
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"forward-{job.id}").start()
        return job, None

    def _after_failed_submit(self, kind: str, d: Decision, problem: str, detail: str = "") -> Any:
        if d.mode == "prefer":
            return Decision("local", "media_forward_fallback", peer=d.peer, peer_name=d.peer_name,
                            notice=fallback_notice(d.peer_name, problem), mode=d.mode)
        return self.refusal_response(Decision("refuse", problem, peer=d.peer, peer_name=d.peer_name,
                                              refusal=refusal_text(kind, d.peer_name, problem, detail)))

    def _evict(self) -> None:
        done = [j for j in self.jobs.values() if j.done.is_set()]
        while len(self.jobs) > 200 and done:
            self.jobs.pop(done.pop(0).id, None)

    def _submit(self, job: ForwardedJob) -> None:
        """Send the request to the peer's media route (same key on every try: never two renders)."""
        peer = self._peer(job.peer)
        if job.kind == "image" and job.limited:
            r = self._request(peer, "POST", SUBMIT_PATH["image"], timeout=self.image_timeout_s, job=job,
                              json_body={**job.body, "response_format": "b64_json"},
                              max_bytes=MAX_IMAGE_ANSWER_BYTES)
            if r.status_code >= 400:
                raise _PeerAnswer(r.status_code, _peer_message(r))
            data = r.json() if r.content else {}
            items = data.get("data") if isinstance(data, dict) else None
            for item in (items if isinstance(items, list) else [])[:MAX_FILES]:
                raw = item.get("b64_json") if isinstance(item, dict) else None
                if isinstance(raw, str) and len(raw) <= MAX_FILE_BYTES["image"] * 4 // 3 + 8:
                    try:
                        job.inline.append(base64.b64decode(raw, validate=True))
                    except ValueError:
                        continue
            job.remote_state = "completed" if job.inline else "failed"
            if not job.inline:
                raise _PeerAnswer(502, "no image in the answer")
            return
        extra = {"X-LocalMesh-Async": "1"} if job.kind == "image" else None
        r = self._request(peer, "POST", SUBMIT_PATH[job.kind], timeout=self.submit_timeout_s, job=job,
                          json_body=job.body, extra_headers=extra)
        if r.status_code >= 400:
            raise _PeerAnswer(r.status_code, _peer_message(r))
        try:
            data = r.json()
        except ValueError:
            raise _PeerAnswer(502, "unreadable answer") from None
        rid = str((data or {}).get("id") or "") if isinstance(data, dict) else ""
        if not _REMOTE_ID_RE.match(rid):
            raise _PeerAnswer(502, "the answer has no job id")
        job.remote_id = rid
        job.persist()
        self.__dict__.get("_refused", {}).pop((peer.name, job.kind), None)

    # -- the job's life: poll, mirror, copy -----------------------------------------------------------
    def _run(self, job: ForwardedJob, *, resumed: bool = False) -> None:
        try:
            if job.remote_id is None and not job.inline:
                job.phases.start("forward", f"to {job.peer}")
                if not self._submit_until(job):
                    return
            if job.inline:
                job.remote_state = "completed"
            else:
                if job.stop and job.stop.get("state") == STOP_REQUESTED and not job.stop_sent:
                    self._send_stop(job)
                if not self._poll(job, resumed=resumed):
                    return
            if not self.closed.is_set():
                self._copy(job, final="cancelled" if job.remote_state == "cancelled" else "completed")
        except Exception as exc:  # never leave a forwarded job "running" with nobody watching it
            _log.exception("forwarded job %s failed", job.id)
            if job.status in ACTIVE_STATES:
                job.set_status("failed", error=_short(f"{type(exc).__name__}: {exc}", 300))
                media_chat.failed(self._store(), job.session_id, job.kind, job.error)
        finally:
            if not self.closed.is_set():
                job.done.set()

    def _submit_until(self, job: ForwardedJob) -> bool:
        """A submit in the background (a limited peer's image, a restart before the peer answered): retried with
        the same key while the peer does not answer."""
        first_miss: Optional[float] = None
        if job.kind == "image" and job.limited:
            job.set_status("running")  # the older node draws it while this request waits
        while not self.closed.is_set():
            try:
                self._submit(job)
                return True
            except _Unreachable as exc:
                first_miss = first_miss or time.monotonic()
                if time.monotonic() - first_miss > self.give_up_s:
                    return self._fail(job, f"{job.peer} stopped answering ({exc}).")
                job.phases.start("forward", f"{job.peer} does not answer: trying again")
                self.closed.wait(min(30.0, self.poll_s * 5))
            except _PeerAnswer as exc:
                return self._fail(job, f"{job.peer}: {exc.message}")
        return False

    def _fail(self, job: ForwardedJob, error: str, state: str = "failed") -> bool:
        job.set_status(state, error=_short(error, 500))
        media_chat.failed(self._store(), job.session_id, job.kind, job.error)
        return False

    def _remote_status(self, job: ForwardedJob) -> dict[str, Any]:
        """The peer's view of the job, in one shape: state (job log words), phase, detail, progress, stop, error,
        files [{library_id, name}] or names, extra."""
        peer = self._peer(job.peer)
        rid = job.remote_id or ""
        if not job.limited:
            r = self._request(peer, "GET", f"/api/jobs/{job.kind}/{rid}", timeout=15.0)
            if r.status_code >= 400:
                raise _PeerAnswer(r.status_code, _peer_message(r))
            raw = r.json()
            if not isinstance(raw, dict):
                raise _PeerAnswer(502, "unreadable answer")
            files = []
            raw_files = raw.get("files")
            for f in (raw_files if isinstance(raw_files, list) else [])[:MAX_FILES]:
                if isinstance(f, dict) and isinstance(f.get("library_id"), str) and isinstance(f.get("name"), str):
                    files.append({"library_id": f["library_id"], "name": f["name"]})
            return {"state": str(raw.get("state") or ""), "phase": _short(raw.get("phase"), 30),
                    "detail": _short(raw.get("phase_detail"), 120), "progress": raw.get("progress"),
                    "stop": raw.get("stop") if isinstance(raw.get("stop"), dict) else None,
                    "error": _short(raw.get("error"), 300), "files": files,
                    "extra": raw.get("extra") if isinstance(raw.get("extra"), dict) else {},
                    "estimate": _estimate(raw.get("estimate"))}
        if job.kind == "image":
            raise _CopyError(f"an older LocalMesh on {job.peer} cannot send the image again")
        path = {"video": f"/v1/videos/{rid}", "music": f"/api/music/{rid}", "part": f"/api/cad/jobs/{rid}"}[job.kind]
        r = self._request(peer, "GET", path, timeout=15.0)
        if r.status_code >= 400:
            raise _PeerAnswer(r.status_code, _peer_message(r))
        raw = r.json()
        if not isinstance(raw, dict):
            raise _PeerAnswer(502, "unreadable answer")
        st = str(raw.get("status") or "")
        state = {"in_progress": "running", "writing": "running", "pending": "queued", "done": "completed"}.get(st, st)
        err = raw.get("error")
        err_text = err.get("message") if isinstance(err, dict) else err
        raw_names = raw.get("files")
        names = [n for n in (raw_names if isinstance(raw_names, list) else []) if isinstance(n, str)]
        extra = {k: raw.get(k) for k in EXTRA_KEYS[job.kind] if raw.get(k) is not None}
        return {"state": state, "phase": _short(raw.get("phase"), 30), "detail": _short(raw.get("phase_detail"), 120),
                "progress": raw.get("progress"), "stop": raw.get("stop") if isinstance(raw.get("stop"), dict) else None,
                "error": _short(err_text, 300), "files": names, "extra": extra,
                "estimate": _estimate(raw.get("estimate"))}

    def _mirror(self, job: ForwardedJob, snap: dict[str, Any]) -> None:
        if snap["phase"]:
            detail = f"on {job.peer}" + (f": {snap['detail']}" if snap["detail"] else "")
            job.phases.start(snap["phase"], detail)
        if snap.get("estimate"):
            job.estimate = snap["estimate"]
        prog = snap.get("progress")
        if isinstance(prog, (int, float)) and not isinstance(prog, bool) and math.isfinite(prog):  # no Infinity, NaN
            job.progress = max(0, min(100, int(prog)))
        rstop = snap.get("stop") or {}
        if rstop.get("state") == "stop_failed" and (job.stop or {}).get("state") == STOP_REQUESTED:
            job.stop_failed(_short(f"{job.peer}: {rstop.get('reason') or 'the stop failed'}", 300))
        if isinstance(snap.get("extra"), dict):
            for k in EXTRA_KEYS[job.kind]:
                if snap["extra"].get(k) is not None:
                    job.extra[k] = snap["extra"][k]
        state = snap["state"]
        if state in ("queued", "running") and state != job.status:
            job.set_status(state)

    def _poll(self, job: ForwardedJob, *, resumed: bool = False) -> bool:
        """Until the peer's job is over: True when it completed there (the copy follows)."""
        first_miss: Optional[float] = None
        while not self.closed.is_set():
            try:
                snap = self._remote_status(job)
                first_miss = None
            except _Unreachable as exc:
                first_miss = first_miss or time.monotonic()
                if time.monotonic() - first_miss > self.give_up_s:
                    return self._fail(job, f"{job.peer} stopped answering ({exc}).")
                job.phases.start(job.phases.items[-1]["phase"] if job.phases.items else "queue",
                                 f"{job.peer} does not answer: asking again")
                self.closed.wait(min(30.0, self.poll_s * 5))
                continue
            except _PeerAnswer as exc:
                if exc.status == 404:
                    return self._fail(job, f"{job.peer} no longer knows this job (it may have restarted): use Retry.",
                                      state="interrupted")
                if exc.status == 401:
                    return self._fail(job, f"{job.peer} refuses this node's access now: pair the two nodes again.")
                first_miss = first_miss or time.monotonic()
                if time.monotonic() - first_miss > self.give_up_s:
                    return self._fail(job, f"{job.peer}: {exc.message}")
                self.closed.wait(self.poll_s)
                continue
            self._mirror(job, snap)
            state = snap["state"]
            if state == "completed":
                job.remote_state = "completed"
                job.files = snap["files"]
                return True
            if state == "cancelled":
                if snap["files"] and not job.limited:  # stopped after some images were made: they are kept here too
                    job.remote_state = "cancelled"
                    job.files = snap["files"]
                    return True
                job.set_status("cancelled", error="")
                media_chat.failed(self._store(), job.session_id, job.kind, None, cancelled=True)
                return False
            if state in ("failed", "interrupted"):
                why = snap["error"] or state
                return self._fail(job, f"{job.peer}: {why}", state="failed" if state == "failed" else "interrupted")
            self.closed.wait(self.poll_s)
        return False

    # -- Stop ----------------------------------------------------------------------------------------
    def stop(self, job_id: str) -> dict[str, Any]:
        """Stop: requested here, forwarded to the peer; "stopped" only when the peer's job ends cancelled."""
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        rec = job.request_stop(confirm_s=stop_confirm_s(job.kind) + 30.0)
        if job.remote_id and not job.stop_sent:
            self._send_stop(job)
        elif job.kind == "image" and job.limited:
            job.stop_failed(f"An older LocalMesh on {job.peer} cannot stop an image it is drawing.")
        rec = job.stop or rec
        return {"status": rec.get("state") or "stop_requested", "kind": job.kind, "id": job.id, "stop": rec,
                "forwarded": job.view()}

    def _send_stop(self, job: ForwardedJob) -> None:
        job.stop_sent = True
        try:
            peer = self._peer(job.peer)
            r = self._request(peer, "POST", f"/api/jobs/{job.kind}/{job.remote_id}/cancel", timeout=15.0)
        except _Unreachable:
            job.stop_sent = False
            job.stop_failed(f"{job.peer} could not be reached to stop it.")
            return
        except _PeerAnswer as exc:
            job.stop_failed(exc.message)
            return
        if r.status_code == 409:
            job.stop_failed("The job finished before it could stop.")
            return
        if r.status_code >= 400:
            job.stop_sent = False
            job.stop_failed(f"{job.peer} could not stop it ({_peer_message(r)}).")
            return
        try:
            out = r.json()
        except ValueError:
            out = {}
        st = (out.get("stop") or {}) if isinstance(out, dict) else {}
        if st.get("state") == "stop_failed":
            job.stop_failed(_short(f"{job.peer}: {st.get('reason') or 'the stop failed'}", 300))

    # -- the copy into this node's library -------------------------------------------------------------
    def _download(self, peer: "MeshPeer", path: str, kind: str, name: Optional[str], tmpdir: Path,
                  budget: list[int]) -> tuple[str, Path]:
        """One file from the peer into `tmpdir`: status, content type, size cap, deadline checked."""
        deadline = time.monotonic() + self.download_deadline_s
        cap = MAX_FILE_BYTES[kind]
        try:
            client = self.client_factory(peer, httpx.Timeout(60.0, connect=10.0))
        except (httpx.TransportError, OSError) as exc:
            raise _CopyError(f"{peer.name} did not answer ({type(exc).__name__})") from exc
        try:
            with client.stream("GET", path, headers=self._headers(peer)) as r:
                if r.status_code != 200:
                    raise _CopyError(f"{peer.name} answered HTTP {r.status_code} for a file")
                ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
                types = FILE_TYPES[kind]
                if name is None:  # the type names the file (a limited peer's song)
                    ext = next((e for e, t in types.items() if t == ctype), None)
                    if ext is None:
                        raise _CopyError(f"unexpected content type '{_short(ctype, 40)}'")
                    name = {"music": "song", "video": "video", "image": "image", "part": "part"}[kind] + ext
                expected = types.get(os.path.splitext(name)[1].lower())
                if expected is None or ctype != expected:
                    raise _CopyError(f"unexpected content type '{_short(ctype, 40)}' for {name}")
                length = r.headers.get("content-length")
                if length and length.isdigit() and (int(length) > cap or int(length) > budget[0]):
                    raise _CopyError(f"{name} is larger than {cap // 1024**2} MB")
                target = tmpdir / name
                size = 0
                with open(target, "wb") as fh:
                    for chunk in r.iter_bytes():
                        size += len(chunk)
                        if size > cap or size > budget[0]:
                            raise _CopyError(f"{name} is larger than {cap // 1024**2} MB")
                        if time.monotonic() > deadline:
                            raise _CopyError(f"{name} took longer than {int(self.download_deadline_s)} s")
                        fh.write(chunk)
                if size == 0:
                    raise _CopyError(f"{name} is empty")
                budget[0] -= size
                return name, target
        except (httpx.TransportError, OSError) as exc:
            raise _CopyError(f"{peer.name} stopped sending the file ({type(exc).__name__})") from exc
        finally:
            client.close()

    def _copy(self, job: ForwardedJob, final: str = "completed") -> None:
        """Download the result into this node's library under the job's id; never a success without the files.
        `final` "cancelled": the job was stopped on the peer after some files were made (kept, still cancelled)."""
        job.copy = "copying"
        job.phases.start("transfer", f"from {job.peer}")
        job.persist()
        tmpdir: Optional[Path] = None
        try:
            self.library.root.mkdir(parents=True, exist_ok=True)
            tmpdir = Path(tempfile.mkdtemp(prefix=".forward-", dir=self.library.root))
            groups = self._fetch_files(job, tmpdir)
            if not groups:
                raise _CopyError(f"{job.peer} sent no file")
            job.phases.start("save", "")
            ids: list[str] = []
            base = f"part_{job.id}" if job.kind == "part" else job.id
            for i, files in enumerate(groups):
                item_id = base if i == 0 else f"{base}-{i + 1}"
                extra = {k: job.extra[k] for k in EXTRA_KEYS[job.kind] if k in job.extra}
                extra["forwarded"] = {"peer": job.peer, "remote_id": job.remote_id, "job_id": job.id}
                meta = self.library.add(job.kind, job.prompt or job.title(), files, item_id=item_id,
                                        session_id=job.session_id, extra=extra)
                ids.append(meta["id"])
                job.files = list(meta.get("files") or [])
        except (_CopyError, _PeerAnswer, _Unreachable, ValueError, OSError) as exc:
            reason = _short(getattr(exc, "message", None) or str(exc), 240)
            if final == "cancelled":
                job.set_status("cancelled", copy="failed", copy_error=reason, error="")
                media_chat.failed(self._store(), job.session_id, job.kind, None, cancelled=True)
                return
            job.set_status("completed", copy="failed", copy_error=reason,
                           error=f"Done on {job.peer}, not copied here: {reason}. Use Retry copy in Activity.")
            media_chat.not_copied(self._store(), job.session_id, job.kind, job.peer, reason)
            return
        finally:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
        job.inline = []
        job.set_status(final, copy="copied", copy_error="", error="", library_ids=ids)
        media_chat.done(self._store(), job.session_id, job.kind, job.title(), ids, notice=job.extra.get("notice"))

    def _fetch_files(self, job: ForwardedJob, tmpdir: Path) -> list[dict[str, Path]]:
        """The result's files, one group per library item."""
        budget = [MAX_JOB_BYTES]
        if job.inline:
            out = []
            for i, data in enumerate(job.inline):
                if not data.startswith(b"\x89PNG"):
                    raise _CopyError("the image is not a PNG")
                if len(data) > MAX_FILE_BYTES["image"]:
                    raise _CopyError("the image is too large")
                p = tmpdir / f"image-{i}.png"
                p.write_bytes(data)
                out.append({"image.png": p})
            return out
        if job.kind == "image" and job.limited:
            raise _CopyError(f"an older LocalMesh on {job.peer} cannot send the image again")
        peer = self._peer(job.peer)
        rid = job.remote_id or ""
        if not job.limited:
            groups: dict[str, dict[str, Path]] = {}
            for f in job.files[:MAX_FILES]:
                lib = f.get("library_id") if isinstance(f, dict) else None
                name = safe_name(f.get("name") if isinstance(f, dict) else None, job.kind)
                if not isinstance(lib, str) or not _LIB_ID_RE.match(lib) or name is None:
                    continue  # never builds a path from an unsafe name
                sub = tmpdir / f"g{len(groups) if lib not in groups else list(groups).index(lib)}"
                sub.mkdir(exist_ok=True)
                got, path = self._download(peer, f"/api/library/{lib}/files/{name}", job.kind, name, sub, budget)
                groups.setdefault(lib, {})[got] = path
            return list(groups.values())
        if job.kind == "video":
            name, path = self._download(peer, f"/v1/videos/{rid}/content", "video", "video.mp4", tmpdir, budget)
            return [{name: path}]
        if job.kind == "music":
            name, path = self._download(peer, f"/api/music/{rid}/content", "music", None, tmpdir, budget)
            return [{name: path}]
        files: dict[str, Path] = {}
        for n in job.files[:MAX_FILES]:
            name = safe_name(n, "part")
            if name in ("part.stl", "part.3mf", "part.scad"):
                got, path = self._download(peer, f"/api/cad/jobs/{rid}/files/{name}", "part", name, tmpdir, budget)
                files[got] = path
        return [files] if files else []

    def retry_copy(self, job_id: str) -> dict[str, Any]:
        """Retry copy of a job done on the peer whose files did not arrive (also after a restart)."""
        with self.lock:
            job = self.jobs.get(job_id) or self._from_row(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status != "completed" or job.copy != "failed":
                raise ValueError("Only a job done on another node and not copied can be copied again.")
            job.copy = "copying"
            job.done.clear()
            self.jobs[job.id] = job

        def run() -> None:
            try:
                if not job.inline:
                    snap = self._remote_status(job)
                    if snap["state"] != "completed":
                        raise _CopyError(f"{job.peer} no longer has the result")
                    job.files = snap["files"]
                    self._mirror(job, {**snap, "phase": ""})
                self._copy(job)
            except (_CopyError, _PeerAnswer, _Unreachable) as exc:
                reason = _short(getattr(exc, "message", None) or str(exc), 240)
                job.set_status("completed", copy="failed", copy_error=reason,
                               error=f"Done on {job.peer}, not copied here: {reason}. Use Retry copy in Activity.")
            except Exception as exc:
                _log.exception("retry copy of %s failed", job.id)
                job.set_status("completed", copy="failed", copy_error=_short(exc, 240))
            finally:
                job.done.set()

        threading.Thread(target=run, daemon=True, name=f"forward-copy-{job.id}").start()
        return {"id": job.id, "kind": job.kind, "copy": "copying", "forwarded": job.view()}

    # -- after a restart --------------------------------------------------------------------------------
    def _from_row(self, job_id: str) -> Optional[ForwardedJob]:
        row = self.job_log.get(job_id)
        fwd = (row or {}).get("forward") or {}
        if not row or not fwd.get("peer"):
            return None
        req = row.get("request") or {}
        prompt = str(req.get("prompt") or row.get("title") or "")
        job = ForwardedJob(self, row["id"], row["kind"], str(fwd["peer"]), session_id=row.get("session_id"),
                           prompt=prompt, body=dict(fwd.get("body") or {}), limited=bool(fwd.get("limited")),
                           created_at=row.get("created_at"))
        job.logged = True
        job.status = row["state"]
        job.remote_id = fwd.get("remote_id") if _REMOTE_ID_RE.match(str(fwd.get("remote_id") or "")) else None
        job.copy = str(fwd.get("copy") or "")
        job.copy_error = str(fwd.get("copy_error") or "")
        job.error = row.get("error") or ""
        if job.status == "completed" and job.copy == "copying" and job_id not in self.jobs:
            # an earlier run stopped mid-copy (nobody copies it now): not copied, Retry copy offered
            job.copy, job.copy_error = "failed", STALE_COPY
            job.error = f"Done on {job.peer}, not copied here: {STALE_COPY} Use Retry copy in Activity."
        job.library_ids = list((row.get("result") or {}).get("library_ids") or [])
        if row.get("stop_state"):
            job.stop = {"state": row["stop_state"], "reason": row.get("stop_reason") or None}
        job.phases.items = [{"phase": p["phase"], "detail": p.get("detail") or "", "started_at": p["started_at"],
                             "_t0": time.monotonic() - max(0.0, time.time() - p["started_at"]),
                             **({"ended_at": p["ended_at"], "duration_s": p["duration_s"] or 0.0}
                                if p.get("ended_at") else {})}
                            for p in self.job_log.phases(job_id)]
        return job

    def resume(self, job_ids: list[str]) -> list[str]:
        """Forwarded jobs a stopped entry node left running: polled again (the peer did not restart)."""
        self.sweep_temp()
        resumed = []
        for jid in job_ids:
            job = self._from_row(jid)
            if job is None:
                continue
            if job.remote_id is None and not job.body:
                job.set_status("interrupted", error="LocalMesh stopped before the other node took this job.")
                continue
            with self.lock:
                self.jobs[job.id] = job
            threading.Thread(target=self._run, args=(job,), kwargs={"resumed": True}, daemon=True,
                             name=f"forward-{job.id}").start()
            resumed.append(jid)
        if resumed:
            _log.info("forwarded jobs resumed after a restart: %s", ", ".join(resumed))
        return resumed

    def sweep_temp(self, older_than_s: float = STALE_TMP_S) -> list[str]:
        """Copy folders (`.forward-*` in the library root) a crash left behind: removed once they are old (a copy
        running now in another instance on the same library is younger)."""
        root = getattr(self.library, "root", None)
        removed: list[str] = []
        if root is None:
            return removed
        try:
            entries = list(Path(root).glob(".forward-*"))
        except OSError:
            return removed
        now = time.time()
        for p in entries:
            try:
                if p.is_dir() and not p.is_symlink() and now - p.stat().st_mtime > older_than_s:
                    shutil.rmtree(p, ignore_errors=True)
                    removed.append(p.name)
            except OSError:
                continue
        if removed:
            _log.info("removed %d unfinished copy folder(s) from the library", len(removed))
        return removed

    def close(self) -> None:
        """This app stops: the polling threads end (their jobs stay running in the log for the next start)."""
        self.closed.set()

    # -- what the routes show -----------------------------------------------------------------------------
    def get(self, job_id: str, kind: Optional[str] = None) -> Optional[ForwardedJob]:
        job = self.jobs.get(job_id)
        if job is None or (kind is not None and job.kind != kind):
            return None
        return job

    def activity(self) -> list[dict[str, Any]]:
        out = []
        for job in list(self.jobs.values()):
            status = job.public_status()
            view = job.phases.view(started_at=job.created_at)
            entry: dict[str, Any] = {
                "id": job.id, "kind": job.kind, "status": "running" if status == "copying" else status,
                "title": job.title(), "created_at": int(job.created_at), "progress": job.progress,
                "session_id": job.session_id, "library_id": job.library_ids[0] if job.library_ids else None,
                "error": job.error or None, "stop": job.stop, "node": job.peer, "forwarded": job.view(),
                "estimate": job.estimate}
            if entry["status"] in ("running", "queued", "stop_requested", "stop_failed"):
                entry.update(view)
            else:
                entry["phases"] = view["phases"]
            if job.status == "interrupted":  # the peer forgot it: Retry sends the stored request again
                row = self.job_log.get(job.id) or {}
                entry.update(retryable=bool(row.get("retryable")) and not row.get("retried_by"),
                             not_retryable_reason=row.get("not_retryable_reason") or None,
                             retried_by=row.get("retried_by"))
            out.append(entry)
        return out

    def kind_snapshot(self, job: ForwardedJob) -> dict[str, Any]:
        """The job in the words of its kind's own API (what /v1/videos/{id}, /api/music/{id} and /api/cad/jobs/{id}
        answer), so the chat cards and API clients poll it as before."""
        status = job.public_status()
        view = job.phases.view(started_at=job.created_at)
        lib = job.library_ids[0] if job.library_ids else None
        common = {"id": job.id, "created_at": int(job.created_at), "session_id": job.session_id, "library_id": lib,
                  "stop": job.stop, "phase": view["phase"], "phase_detail": view["phase_detail"],
                  "forwarded": job.view(), "node": job.peer, "estimate": job.estimate}
        if job.kind == "video":
            word = {"running": "in_progress", "copying": "in_progress"}.get(status, status)
            return {**common, "object": "video", "status": word, "progress": job.progress or 0,
                    "seconds": job.extra.get("seconds"), "size": job.extra.get("size"), "prompt": job.prompt,
                    "error": {"message": job.error} if job.error and word != "completed" else None}
        if job.kind == "music":
            word = {"running": "in_progress", "copying": "in_progress"}.get(status, status)
            if word == "in_progress" and view["phase"] == "prompt":
                word = "writing"
            song = next((f for f in job.files if isinstance(f, str) and f.startswith("song.")), None)
            return {**common, "object": "music", "status": word, "prompt": job.prompt, "file": song,
                    "error": {"message": job.error} if job.error and word != "completed" else None,
                    **{k: job.extra.get(k) for k in EXTRA_KEYS["music"]}}
        if job.kind == "part":
            word = {"queued": "pending", "copying": "running", "completed": "done"}.get(status, status)
            code = ""
            if lib and word == "done":
                try:
                    code = self.library.file_path(lib, "part.scad").read_text(encoding="utf-8", errors="replace")
                except (OSError, ValueError):
                    code = ""
            return {**common, "status": word, "request": job.prompt, "error": job.error if word != "done" else "",
                    "events": [], "elapsed_s": round(time.time() - job.created_at, 1),
                    "files": [f for f in job.files if isinstance(f, str)], "report": job.extra.get("report"),
                    "summary": job.extra.get("summary") or "", "code": code}
        return {**common, "kind": "image", "status": status, "prompt": job.prompt, "library_ids": job.library_ids,
                "error": job.error or None}


def is_hop(request: Any) -> bool:
    """The request came from another LocalMesh node (it is never forwarded again: no loops)."""
    try:
        return bool(request is not None and request.headers.get(HOP_HEADER))
    except Exception:
        return False


def route(fw: MediaForwarder, kind: str, *, hop: bool, fields: dict[str, Any], session_id: Optional[str], prompt: str,
          stored: Optional[dict], retryable: bool = True, not_retryable_reason: str = "",
          in_retry: bool = False, project_id: Optional[str] = None) -> tuple[Optional[ForwardedJob], Any, Optional[str]]:
    """What a media route does with a new request: (job, None, None) forwarded; (None, response, None) refused (the
    route returns the response); (None, None, notice) made here, with the notice when "prefer" fell back."""
    d = fw.decide(kind, hop=hop, fetch=True)
    if d.action == "local":
        return None, None, d.notice
    if d.action == "refuse":
        return None, fw.refusal_response(d), None
    job, resp = fw.start(kind, d, fields, session_id=session_id, prompt=prompt, stored=stored, retryable=retryable,
                         not_retryable_reason=not_retryable_reason, in_retry=in_retry, project_id=project_id)
    if isinstance(resp, Decision):
        return None, None, resp.notice
    return job, resp, None
