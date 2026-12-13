"""Export (#154, 0.10.0, step 9): a project, or everything, as one checked .zip, made as a background job.

Owner-only (D9: export, restore and memory writes): the main token or this machine, never a device token, for the
preview, the job and the download alike. The archive is written by storage/export.py (an allowlist of tables,
columns and files) to `<data dir>/exports`, and Activity lists the job with its phases (collect, write, verify)."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from localmesh import __version__
from localmesh.storage.export import ExportCancelled, ExportError, Exporter, ExportOptions, Scope

_NAME_RE = re.compile(r"^localmesh-[a-z0-9-]{1,80}\.zip$")
#: kept in memory for Activity and the dialog; older ones are read back from the job log
_MAX_JOBS = 20


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    scope: str
    options: dict = {}


def register(app: Any, ctx: Any) -> None:
    jobs: dict[str, Any] = {}
    ctx.export_jobs = jobs  # Activity (routes_tools) lists them
    lock = threading.Lock()

    def _exporter() -> Exporter:
        store = getattr(ctx, "store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Export is unavailable: no session storage on this node.")
        data_dir = store.db_path.parent
        ps = getattr(ctx, "project_sources", None)
        return Exporter(store, projects_root=ps.root if ps is not None else data_dir / "projects",
                        out_dir=data_dir / "exports", library=getattr(ctx, "library", None),
                        kb=getattr(ctx, "kb", None), app_version=__version__,
                        secrets_=[getattr(ctx, "auth_token", None)])

    def _fail(exc: ExportError) -> HTTPException:
        return HTTPException(status_code=exc.status, detail=exc.message)

    def _view(job: Any) -> dict:
        out = {k: job.get(k) for k in ("id", "status", "title", "created_at", "scope", "options", "error", "stop",
                                       "archive", "sha256", "bytes", "counts", "findings_total")}
        out["kind"] = "export"
        if hasattr(job, "phases_view"):
            out.update(job.phases_view())
        return out

    @app.get("/api/export/preview")
    def export_preview(scope: str, request: Request = None) -> dict:  # type: ignore[assignment]
        """What each switch of the dialog adds (count, bytes) and what the key scan found. Changes nothing."""
        ctx._require_owner(request)
        try:
            return _exporter().plan(Scope.parse(scope))
        except ExportError as exc:
            raise _fail(exc) from None

    @app.post("/api/export")
    def export_start(req: ExportRequest, request: Request = None) -> dict:  # type: ignore[assignment]
        """Start an export job; the dialog follows it at /api/export/{job_id} and downloads it when done."""
        ctx._require_owner(request)
        exporter = _exporter()
        try:
            scope = Scope.parse(req.scope)
        except ExportError as exc:
            raise _fail(exc) from None
        opts = ExportOptions.from_dict(req.options)
        title = "Everything"
        if scope.kind == "project":
            proj = exporter.store.get_project(scope.project_id or "")
            if proj is None:
                raise HTTPException(status_code=404, detail="Project not found.")
            title = str(proj.get("name") or "")
        with lock:
            if any(j.get("status") in ("queued", "running") for j in jobs.values()):
                raise HTTPException(status_code=409, detail="An export is already running: wait for it to finish.")
            job_id = f"export_{uuid.uuid4().hex[:16]}"
            job = ctx._track_job("export", {"id": job_id, "status": "queued", "title": title[:120],
                                            "created_at": int(time.time()), "scope": req.scope,
                                            "options": {"chats": True, **opts.__dict__}},
                                 retryable=False, not_retryable_reason="Start the export again from its dialog.")
            job["_cancel"] = threading.Event()
            jobs[job_id] = job
            for old in sorted(jobs, key=lambda k: jobs[k].get("created_at") or 0)[:-_MAX_JOBS]:
                if jobs[old].get("status") not in ("queued", "running"):
                    jobs.pop(old, None)

        def run() -> None:
            job["status"] = "running"
            try:
                res = exporter.write(scope, opts, on_phase=lambda p, d: job.phase(p, d), cancel=job["_cancel"])
            except ExportCancelled:
                job["status"] = "cancelled"
                return
            except ExportError as exc:
                job["error"] = exc.message
                job["status"] = "failed"
                return
            except Exception as exc:  # a full disk, a file that could not be read: the job says so
                job["error"] = f"The archive could not be written ({type(exc).__name__}: {str(exc)[:200]})."
                job["status"] = "failed"
                return
            job.update(archive=res.name, sha256=res.sha256, bytes=res.bytes, counts=res.manifest["counts"],
                       findings_total=res.manifest["key_warnings"])
            job["status"] = "completed"
            # after the state: the download survives a restart (the job log row names the archive)
            ctx.job_log.update(job_id, result={"archive": res.name, "sha256": res.sha256, "bytes": res.bytes})

        threading.Thread(target=run, name=f"export-{job_id}", daemon=True).start()
        return {"status": "queued", "job_id": job_id, "job": _view(job)}

    def _archive_of(job_id: str) -> tuple[Optional[dict], Optional[str]]:
        job = jobs.get(job_id)
        if job is not None:
            return _view(job), job.get("archive")
        row = ctx.job_log.get(job_id)
        if row is None or row.get("kind") != "export":
            return None, None
        res = row.get("result") or {}
        view = {"id": job_id, "kind": "export", "status": row.get("state"), "title": row.get("title") or "",
                "created_at": row.get("created_at"), "error": row.get("error") or None, "archive": res.get("archive"),
                "sha256": res.get("sha256"), "bytes": res.get("bytes")}
        return view, res.get("archive")

    @app.get("/api/export/{job_id}")
    def export_status(job_id: str, request: Request = None) -> dict:  # type: ignore[assignment]
        ctx._require_owner(request)
        view, _name = _archive_of(job_id)
        if view is None:
            raise HTTPException(status_code=404, detail="No such export.")
        return view

    @app.post("/api/export/{job_id}/cancel")
    def export_cancel(job_id: str, request: Request = None) -> dict:  # type: ignore[assignment]
        ctx._require_owner(request)
        return ctx._stop_job("export", jobs.get(job_id), job_id)

    @app.get("/api/export/{job_id}/download")
    def export_download(job_id: str, request: Request = None) -> Any:  # type: ignore[assignment]
        """The finished archive (owner only)."""
        ctx._require_owner(request)
        view, name = _archive_of(job_id)
        if view is None:
            raise HTTPException(status_code=404, detail="No such export.")
        if view.get("status") != "completed" or not name or not _NAME_RE.match(name):
            raise HTTPException(status_code=409, detail="This export has no archive (it is not finished, or it failed).")
        path: Path = _exporter().out_dir / name
        if not path.is_file():
            raise HTTPException(status_code=410, detail="The archive is no longer on this node: export again.")
        return FileResponse(path, media_type="application/zip", filename=name,
                            headers={"Cache-Control": "no-store", "X-Content-SHA256": str(view.get("sha256") or "")})
