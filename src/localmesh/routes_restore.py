"""Restore (#154, 0.10.0, step 10): an export archive back into this node, a dry run first, then one transaction.

Owner-only (D9: export, restore and memory writes): the main token or this machine, never a device token.

* `POST /api/restore/inspect?name=<file name>`: the archive is the request body (`application/zip`), streamed to a
  staging folder (a multi-GB archive never sits in memory); it is checked and compared with this node. The answer
  is the report: `inspect_id`, the checks, what will be added, what is already here and identical, and each
  conflict with its choices. Nothing outside the staging folder is written.
* `GET /api/restore/inspect/{inspect_id}`: the report again (the dialog going back a step).
* `DELETE /api/restore/inspect/{inspect_id}`: the dialog was cancelled: the staging folder goes.
* `POST /api/restore/apply` `{inspect_id, decisions: {<conflict id>: "copy"|"merge"|"skip"}, suffix?}`: starts the
  restore as a job (phases check, copy, write, place, index; Activity lists it and can stop it until the commit).
  Idempotent per `inspect_id`: the same request again answers with the same job.
* `GET /api/restore/job/{job_id}` and `POST /api/restore/job/{job_id}/cancel`.
"""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import asyncio
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from localmesh.storage import restore as restore_mod
from localmesh.storage.restore import RestoreCancelled, RestoreError, Restorer

_MAX_JOBS = 20
_WRITE_CHUNK = 1024 * 1024


class ApplyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    inspect_id: str
    decisions: dict = {}
    suffix: Optional[str] = None


def register(app: Any, ctx: Any) -> None:
    jobs: dict[str, Any] = {}
    by_inspect: dict[str, str] = {}
    ctx.restore_jobs = jobs  # Activity (routes_tools) lists them
    lock = threading.Lock()
    holder: dict[str, Restorer] = {}

    def _restorer() -> Restorer:
        store = getattr(ctx, "store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Restore is unavailable: no session storage on this node.")
        data_dir = store.db_path.parent
        ps = getattr(ctx, "project_sources", None)
        projects_root = ps.root if ps is not None else data_dir / "projects"
        r = holder.get("r")
        if r is None or r.store is not store or r.library is not getattr(ctx, "library", None) or r.sources is not ps:
            r = Restorer(store, projects_root=projects_root, staging_root=data_dir / "restore",
                         library=getattr(ctx, "library", None), sources=ps)
            holder["r"] = r
        return r

    def _fail(exc: RestoreError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})

    def _view(job: Any) -> dict:
        out = {k: job.get(k) for k in ("id", "status", "title", "created_at", "inspect_id", "error", "error_code",
                                       "stop", "result")}
        out["kind"] = "restore"
        if hasattr(job, "phases_view"):
            out.update(job.phases_view())
        return out

    @app.post("/api/restore/inspect")
    async def restore_inspect(request: Request, name: str = "") -> Any:
        """The dry run: check and unpack the uploaded archive, compare it with this node, write nothing else."""
        ctx._require_owner(request)
        r = _restorer()
        declared = request.headers.get("content-length", "").strip()
        if declared.isdigit() and int(declared) > restore_mod.MAX_ARCHIVE_BYTES:
            return _fail(RestoreError(413, "The archive is too large.", "too_large"))
        inspect_id, path = await asyncio.to_thread(r.begin)
        size = 0
        try:
            # the disk writes run off the event loop (a slow disk never stalls the other requests), 1 MiB at a time
            fh = await asyncio.to_thread(path.open, "wb")
            try:
                buf = bytearray()
                async for part in request.stream():
                    size += len(part)
                    if size > restore_mod.MAX_ARCHIVE_BYTES:
                        raise RestoreError(413, "The archive is too large.", "too_large")
                    buf += part
                    if len(buf) >= _WRITE_CHUNK:
                        await asyncio.to_thread(fh.write, bytes(buf))
                        buf.clear()
                if buf:
                    await asyncio.to_thread(fh.write, bytes(buf))
            finally:
                await asyncio.to_thread(fh.close)
            if size == 0:
                raise RestoreError(400, "Send the archive as the request body.", "not_zip")
        except RestoreError as exc:
            await asyncio.to_thread(r.discard, inspect_id)
            return _fail(exc)
        except BaseException:  # a dropped connection (cancelled): no await here
            r.discard(inspect_id)
            raise
        try:
            return await asyncio.to_thread(r.inspect, inspect_id, name.strip()[:200])
        except RestoreError as exc:
            return _fail(exc)

    @app.get("/api/restore/inspect/{inspect_id}")
    def restore_report(inspect_id: str, request: Request = None) -> Any:  # type: ignore[assignment]
        ctx._require_owner(request)
        try:
            return _restorer().report(inspect_id)
        except RestoreError as exc:
            return _fail(exc)

    @app.delete("/api/restore/inspect/{inspect_id}")
    def restore_discard(inspect_id: str, request: Request = None) -> dict:  # type: ignore[assignment]
        """The dialog was cancelled: the staging folder is removed (never while its restore runs)."""
        ctx._require_owner(request)
        jid = by_inspect.get(inspect_id)
        if jid and jobs.get(jid, {}).get("status") in ("queued", "running"):
            raise HTTPException(status_code=409, detail="This restore is running: stop it first.")
        return {"removed": _restorer().discard(inspect_id)}

    @app.post("/api/restore/apply")
    def restore_apply(req: ApplyRequest, request: Request = None) -> Any:  # type: ignore[assignment]
        """Start the restore of an inspected archive with these decisions (conflicts left out take "copy")."""
        ctx._require_owner(request)
        r = _restorer()
        decisions = {str(k): str(v) for k, v in (req.decisions or {}).items()}
        bad = [v for v in decisions.values() if v not in restore_mod.CHOICES]
        if bad:
            return _fail(RestoreError(400, f"Unknown choice {bad[0]!r}: use copy, merge or skip (a restore never "
                                           "replaces).", "bad_request"))
        with lock:
            jid = by_inspect.get(req.inspect_id)
            if jid and jid in jobs and jobs[jid].get("status") not in ("failed", "cancelled"):
                return {"status": jobs[jid]["status"], "job_id": jid, "job": _view(jobs[jid])}
            try:
                info = r.report(req.inspect_id)["archive"]
            except RestoreError as exc:
                return _fail(exc)
            if any(j.get("status") in ("queued", "running") for j in jobs.values()):
                raise HTTPException(status_code=409, detail="A restore is already running: wait for it to finish.")
            job_id = f"restore_{uuid.uuid4().hex[:16]}"
            job = ctx._track_job("restore", {"id": job_id, "status": "queued", "title": str(info.get("name") or "")[:120],
                                             "created_at": int(time.time()), "inspect_id": req.inspect_id},
                                 retryable=False, not_retryable_reason="Restore the archive again from its dialog.")
            job["_cancel"] = threading.Event()
            jobs[job_id] = job
            by_inspect[req.inspect_id] = job_id
            for old in sorted(jobs, key=lambda k: jobs[k].get("created_at") or 0)[:-_MAX_JOBS]:
                if jobs[old].get("status") not in ("queued", "running"):
                    jobs.pop(old, None)

        def run() -> None:
            job["status"] = "running"
            cancel = job["_cancel"]
            try:
                res = r.apply(req.inspect_id, decisions, suffix=req.suffix or restore_mod.DEFAULT_SUFFIX,
                              on_phase=lambda p, d: job.phase(p, d), cancel=cancel)
            except RestoreCancelled:
                job["status"] = "cancelled"
                return
            except RestoreError as exc:
                job.update(error=exc.message, error_code=exc.code)
                job["status"] = "failed"
                return
            except Exception as exc:  # a full disk, a locked database: nothing was kept, the job says so
                job["error"] = f"Nothing was restored ({type(exc).__name__}: {str(exc)[:200]})."
                job["status"] = "failed"
                return
            job["result"] = {k: res[k] for k in ("total", "adds", "same", "skipped", "not_restored", "projects")}
            # the sources are read again after the commit (a Stop now only stops the reading)
            if res["reindex"]:
                job.phase("index", "")

                def still() -> None:
                    if cancel.is_set():
                        raise RestoreCancelled()

                r.reindex(res["reindex"], check=still)
            job["status"] = "completed"

        def run_safe() -> None:
            try:
                run()
            except RestoreCancelled:  # stopped while reading the sources: the restore itself is done
                job["status"] = "completed"

        threading.Thread(target=run_safe, name=f"restore-{job_id}", daemon=True).start()
        return {"status": "queued", "job_id": job_id, "job": _view(job)}

    @app.get("/api/restore/job/{job_id}")
    def restore_status(job_id: str, request: Request = None) -> dict:  # type: ignore[assignment]
        ctx._require_owner(request)
        job = jobs.get(job_id)
        if job is not None:
            return _view(job)
        row = ctx.job_log.get(job_id)
        if row is None or row.get("kind") != "restore":
            raise HTTPException(status_code=404, detail="No such restore.")
        return {"id": job_id, "kind": "restore", "status": row.get("state"), "title": row.get("title") or "",
                "created_at": row.get("created_at"), "error": row.get("error") or None}

    @app.post("/api/restore/job/{job_id}/cancel")
    def restore_cancel(job_id: str, request: Request = None) -> dict:  # type: ignore[assignment]
        ctx._require_owner(request)
        return ctx._stop_job("restore", jobs.get(job_id), job_id)
