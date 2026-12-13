"""Long media jobs, kept in the job log (#146): Retry of an interrupted job, resubmit keys (the same Idempotency-Key
answers with the same job), stopping and tracking a job, its phases, the start-up sweep and the library entry of a
finished job. Moved out of api.create_app (#159); the media routes use it through ctx."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from localmesh.api import _REQUEST_ORIGIN, _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.runtime.downloader import default_localmesh_dir
from localmesh.storage import estimates as _est
from localmesh.storage.jobs import LoggedJob
from localmesh.storage.jobs import job_state as _job_state
from localmesh.storage.library import sweep_old_dirs


def register(app: Any, ctx: Any) -> None:
    #: set while Retry sends a stored request through its route: the request is already in its chat
    _retrying = threading.local()

    def _in_retry() -> bool:
        return bool(getattr(_retrying, "on", False))
    #: kind -> f(stored request) -> new job snapshot: Retry sends the request through its normal route
    job_submitters: dict[str, Any] = {}

    # -- resubmit keys (#146): the same Idempotency-Key (header or body field) answers with the same job ------
    idem_lock = threading.RLock()

    def _idem_key(request: Optional[Request], extra: Optional[dict] = None) -> Optional[str]:
        """The resubmit key of a request. A client's key is scoped to its token (or "local" without one), so two
        devices cannot collide and no client can reach LocalMesh's own "retry:<id>" keys (request None)."""
        key = (request.headers.get("idempotency-key") if request is not None else None) \
            or (extra or {}).get("idempotency_key")
        key = str(key or "").strip()[:200]
        if not key:
            return None
        if request is None:
            return key  # LocalMesh's own (Retry)
        import hashlib

        auth = request.headers.get("authorization", "")
        tok = (auth[7:] if auth.lower().startswith("bearer ") else "") or request.headers.get("x-localmesh-token", "") \
            or request.headers.get("x-api-key", "") or request.query_params.get("token", "")
        scope = hashlib.sha256(tok.strip().encode()).hexdigest()[:12] if tok.strip() else "local"
        return f"c:{scope}:{key}"

    def _drop_session(req: Any, request: Optional[Request]) -> None:
        """A request from another node never names a chat of this one (#151): its session_id is ignored."""
        from localmesh.mesh.forward import is_hop

        if not (_REQUEST_ORIGIN.get() or is_hop(request)):
            return
        if isinstance(getattr(req, "model_extra", None), dict):
            req.model_extra.pop("session_id", None)
        if getattr(req, "session_id", None) is not None:
            req.session_id = None

    def _body_hash(req: Any) -> str:
        """The request a key was first used for (without the key itself): the same key with another body is refused."""
        import hashlib
        import json as _json

        try:
            body = req.model_dump(mode="json")
        except Exception:
            body = dict(req)
        body.pop("idempotency_key", None)
        return hashlib.sha256(_json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:32]

    def _key_conflict(kind: str, key: str, body_hash: str) -> Optional[str]:
        """The job an earlier submit with this key started, or None; HTTP 422 when the key came with another
        request (called with idem_lock held)."""
        prev = ctx.job_log.key_job(kind, key)
        if prev is None:
            return None
        job_id, old_hash = prev
        if old_hash and body_hash and old_hash != body_hash:
            raise HTTPException(status_code=422, detail="This Idempotency-Key was already used for a different request.")
        return job_id if ctx.job_log.get(job_id) is not None else None

    #: keys whose first submit is still starting its job: (kind, key) -> hash of its request. Held only in
    #: memory (one LocalMesh per job log): a crash mid-start leaves no reservation behind
    idem_pending: dict[tuple[str, str], str] = {}

    def _idem_reserve(kind: str, key: str, body_hash: str, wait_s: float = 120.0) -> Optional[str]:
        """The job an earlier submit with this key started, or None once this submit holds the key. The lock is
        held only to check and reserve the key, never while a job starts (that may ask another node, #151): a
        second submit with the same key waits for the first to settle; other keys go on."""
        deadline = time.monotonic() + wait_s
        while True:
            with idem_lock:
                pending = idem_pending.get((kind, key))
                if pending is None:
                    prev = _key_conflict(kind, key, body_hash)
                    if prev is not None:
                        return prev
                    idem_pending[(kind, key)] = body_hash
                    return None
                if pending and body_hash and pending != body_hash:
                    raise HTTPException(status_code=422,
                                        detail="This Idempotency-Key was already used for a different request.")
            if time.monotonic() > deadline:
                raise HTTPException(status_code=409, detail="A request with this Idempotency-Key is still starting: "
                                                            "try again in a moment.")
            time.sleep(0.05)

    def _idem_settle(kind: str, key: str, job_id: Optional[str], body_hash: str = "") -> None:
        """The reserved key now names the job it started (or is let go: nothing was started)."""
        with idem_lock:
            if job_id:
                ctx.job_log.claim_key(kind, key, job_id, body_hash)
            idem_pending.pop((kind, key), None)

    def _idempotent(kind: str, key: Optional[str], lookup: Callable[[str], Any], create: Callable[[], Any],
                    body_hash: str = "") -> Any:
        """`create()` once per key: a second submit with the key (double tap, reconnect, Retry pressed twice) gets
        the existing job's current snapshot instead of a second job. Keys expire after a day; a failed job lets its
        key go. The snapshot is read after the lock (it may ask a worker for its progress)."""
        if not key:
            return create()
        prev = _idem_reserve(kind, key, body_hash)
        if prev is None:
            job_id: Optional[str] = None
            try:
                res = create()
                if isinstance(res, dict) and res.get("id"):
                    job_id = str(res["id"])
                return res
            finally:
                _idem_settle(kind, key, job_id, body_hash)
        old = lookup(prev)
        if isinstance(old, dict):
            return {**old, "idempotent_replay": True}
        return JSONResponse(status_code=409, content={"detail": "The job of this Idempotency-Key is no longer known."})

    from localmesh.storage.jobs import JobFinished as _JobFinished

    def _stop_job(kind: str, job: Optional[dict], job_id: str, worker_cancel: Optional[Callable[[], Any]] = None) -> dict:
        """Stop a job: the stop is requested (never "stopped" here), the job's cancel event is set and the worker is
        told; a worker that refuses or cannot be reached makes it "stop_failed" with the reason. "stopped" comes
        only from the job's own end (see LoggedJob)."""
        if job is None:
            raise HTTPException(status_code=404, detail=f"No such {kind} job.")
        if isinstance(job, LoggedJob):
            try:
                job.request_stop()
            except _JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
        job.setdefault("_cancel", threading.Event()).set()
        if worker_cancel is not None:
            try:
                err = worker_cancel()
            except Exception as exc:
                err = f"The worker could not be told to stop ({type(exc).__name__})."
            if isinstance(err, str) and err and isinstance(job, LoggedJob):
                job.stop_failed(err)
        stop = job.get("stop") or {}
        return {"status": stop.get("state") or "stop_requested", "kind": kind, "id": job_id, "stop": stop or None}

    def _track_job(kind: str, job: dict, request: Optional[dict] = None, *, retryable: bool = True,
                   not_retryable_reason: str = "", title: Optional[str] = None, bucket: str = "") -> "LoggedJob":
        """A new job, written to the job log now and on each state change (the dict keeps its shape). `bucket`:
        its parameters as estimates compare them (same kind and bucket = comparable durations)."""
        origin = _REQUEST_ORIGIN.get() or None  # started by another node: only it may follow it (#151)
        ctx.job_log.create(str(job["id"]), kind, state=_job_state(kind, job.get("status")),
                       title=(title if title is not None else str(job.get("title") or job.get("prompt") or ""))[:120],
                       session_id=job.get("session_id"), request=request, retryable=retryable and bool(request),
                       not_retryable_reason=not_retryable_reason, created_at=job.get("created_at"), bucket=bucket,
                       origin=origin)
        logged = LoggedJob(job, log=ctx.job_log, kind=kind)
        logged._bucket = bucket
        logged._origin = origin
        if kind in _GPU_KINDS:
            _give_estimate(kind, logged)
        return logged

    #: the media jobs that wait for the GPU in one queue (a part uses the chat model)
    _GPU_KINDS = ("image", "video", "music")

    def _queue_ahead(job: dict) -> Optional[list[tuple[float, float, float]]]:
        """What is left of each media job ahead of `job` in the GPU queue, from their own estimates: [(low_s,
        high_s, seconds it has worked)]. Ahead means queued or running here at the moment the estimate is given,
        whenever it was submitted: a song gets its estimate once its lyrics are written, behind a video that came
        later but entered the queue first. None when the wait cannot be told: a job ahead without an estimate (a
        song still writing its lyrics, a bucket with too few samples), a part or a chat answer that needs the GPU,
        or a GPU lent to another program (D12). The GPU turn is not strictly first come first served (D12), so the
        sum is what the person most likely waits, not a promise."""
        gov = getattr(ctx, "gov", None)
        try:
            st = gov.status() if gov is not None else {}
        except Exception:
            return None
        if st.get("foreign_lock") or st.get("external_programs"):
            return None
        if any(getattr(r, "status", "") in ("running", "pending") for r in getattr(ctx, "cad_jobs", {}).values()):
            return None
        with ctx.active_runs_lock:
            if any(r.get("status") == "running" for r in ctx.active_runs.values()):
                return None
        ahead = []
        for store in (ctx.image_jobs, ctx.video_jobs, ctx.music_jobs):
            for other in list(store.values()):
                if other is job or other.get("id") == job.get("id"):
                    continue
                if not isinstance(other, LoggedJob):
                    if other.get("status") in ("queued", "running", "in_progress", "writing", "pending"):
                        return None  # a job this node runs that keeps no estimate: its wait cannot be told
                    continue
                if _job_state(other._kind, other.get("status")) not in ("queued", "running"):
                    continue
                est = other.get("estimate")
                if not est:
                    return None
                lo, hi = est.get("render") or (est["low_s"], est["high_s"])
                worked = sum(p["seconds"] for p in other.phases_view()["phases"] if p["phase"] not in _est.NOT_COVERED)
                ahead.append((float(lo), float(hi), float(worked)))
        return ahead

    def _give_estimate(kind: str, job: Any) -> Optional[dict]:
        """The estimate this job is shown, computed once when it starts (or when its settings are known: a song's
        length comes with its lyrics) and kept with it, so it can be scored against the real time (D12)."""
        bucket = getattr(job, "_bucket", "")
        est = ctx.job_log.estimate(kind, bucket) if bucket else None
        if est is not None and kind in _GPU_KINDS:
            ahead = _queue_ahead(job)
            if ahead:
                est = _est.with_queue(est, ahead)
        if isinstance(job, LoggedJob):
            job.set_estimate(est)
        else:
            job.estimate = est
            if est is not None:
                ctx.job_log.update(job.id, estimate=est)
        return est

    import inspect as _inspect

    def _with_phases(fn: Callable[..., Any], on_phase: Optional[Callable[[str, str], None]]) -> dict:
        """{"on_phase": on_phase} when `fn` takes it (the real workers), else {} (older or test doubles)."""
        try:
            return {"on_phase": on_phase} if on_phase is not None and "on_phase" in _inspect.signature(fn).parameters else {}
        except (TypeError, ValueError):
            return {}

    def _startup_sweep() -> None:
        """Leftovers of earlier runs: agent workspaces (up to 200 MB each) and CAD folders nobody can reach any more."""
        from localmesh.agent.workspace import default_workspaces_dir

        try:
            n = sweep_old_dirs(ctx.workspaces_dir or default_workspaces_dir(), max_age_s=7 * 86400)
            n += sweep_old_dirs((ctx.db_path.parent / "cad") if ctx.db_path is not None else (default_localmesh_dir() / "cad"),
                                max_age_s=86400)
            n += len(ctx.library.prune())
            if ctx.store is not None and ctx.library.root.is_dir():  # filings left behind by rotation (a missing
                # library folder, e.g. a restore of the database alone, never unfiles everything)
                t0 = ctx.store._now()  # before listing: anything filed from now on is kept
                n += ctx.store.unfile_missing("media", ctx.library.all_ids(), before=t0)
            if n:
                _log.info("startup sweep removed %d old folders/items", n)
        except Exception:
            _log.exception("startup sweep failed")

    threading.Thread(target=_startup_sweep, daemon=True, name="startup-sweep").start()

    def _library_add(kind: str, prompt: str, files: dict, **kw) -> Optional[dict]:
        try:
            return ctx.library.add(kind, prompt, files, **kw)
        except Exception:
            _log.exception("could not store a %s in the media library", kind)
            return None

    # what the rest of create_app and the other route modules use
    ctx._retrying = _retrying
    ctx._in_retry = _in_retry
    ctx.job_submitters = job_submitters
    ctx._idem_key = _idem_key
    ctx._drop_session = _drop_session
    ctx._body_hash = _body_hash
    ctx._idem_reserve = _idem_reserve
    ctx._idem_settle = _idem_settle
    ctx._idempotent = _idempotent
    ctx._stop_job = _stop_job
    ctx._track_job = _track_job
    ctx._give_estimate = _give_estimate
    ctx._with_phases = _with_phases
    ctx._library_add = _library_add
