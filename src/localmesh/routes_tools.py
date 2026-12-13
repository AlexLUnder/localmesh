"""Agent runs, printable parts, media library, jobs overview, MCP and knowledge-base routes (moved out of api.create_app; registered by register(app, ctx))."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from localmesh.runtime.embedder import EmbedderUnavailable
from localmesh import media_chat
from localmesh.api import AgentRunRequest, CadJobRequest, KBIndexRequest, MCPToolCallRequest, ProjectItemRequest
from localmesh.compat import anthropic_error, openai_error
from localmesh.mcp.server import LocalMeshMCPServer
from localmesh.mesh import forward as fwd_mod
from localmesh.registry.catalog import SpecialistRole
from localmesh.runtime.downloader import default_localmesh_dir
from localmesh.storage.db import ProjectNotFound
from localmesh.storage.jobs import (JobFinished, LoggedJob, PhaseClock, StopMixin, job_state, kind_status,
                                    snapshot_from_row, stop_status)


class LibraryPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protected: StrictBool


def register(app, ctx) -> None:
    # ------------------------------------------------------------------------------------------
    # Agent loop (Phase 4): a model with native tool calls works on a sandboxed copy of a project
    # ------------------------------------------------------------------------------------------
    from localmesh.agent.runner import AgentRun
    from localmesh.agent.workspace import ApplyConflict, Workspace, WorkspaceError

    agent_runs: dict[str, AgentRun] = {}
    agent_lock = threading.Lock()
    #: held for a whole filing (check, diff, insert) and for a whole Apply / Discard: one waits for the other, so
    #: the workspace is never applied or discarded while a filed result is still being built from it (#152)
    agent_file_lock = threading.RLock()

    def _agent_chat_local(run: "AgentRun"):
        def chat(messages: list[dict], tools: list[dict]) -> dict:
            ctx._wait_for_external(SpecialistRole.CODER, run.cancel_event, lambda m: run._event("wait", text=m))
            spec = ctx._resolve_direct_model("localmesh-coder", False)
            payload = ctx._build_direct_payload(spec, messages, max_tokens=8192, temperature=0.3, tools=tools,
                                            tool_choice="auto", stop=None, thinking=False, default_system=False)
            return ctx._direct_completion(spec, payload)
        return chat

    def _agent_chat_peer(run: "AgentRun", peer):
        def chat(messages: list[dict], tools: list[dict]) -> dict:
            body = {"model": "localmesh-coder", "messages": messages, "max_tokens": 8192, "temperature": 0.3}
            if tools:
                body.update(tools=tools, tool_choice="auto")
            deadline = time.time() + 1500
            while True:
                resp = ctx._httpx.post(f"{peer.base_url}/v1/chat/completions", json=body, headers=peer.auth_headers(),
                                   timeout=ctx._gen_timeout)
                if resp.status_code == 503 and time.time() < deadline:
                    try:
                        err = resp.json().get("error") or {}
                    except ValueError:
                        err = {}
                    if err.get("type") == "gpu_turn":  # the peer's GPU is busy with another job: wait it out
                        wait = min(120, int(err.get("retry_after_s") or 60))
                        run._event("wait", text=f"{peer.name}: GPU in use by {err.get('holder', 'another job')}, retrying in {wait} s")
                        if run.cancel_event.wait(wait):
                            raise RuntimeError("cancelled")
                        continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"{peer.name} answered HTTP {resp.status_code}: {ctx._upstream_detail(resp.text)}")
                return resp.json()
        return chat

    def _agent_chat_for(run: "AgentRun"):
        if ctx.agent_chat is not None:
            return ctx.agent_chat
        if ctx.agent_model and ctx.agent_model != "local":
            peer = next((p for p in ctx.mesh_coord.peers if p.name == ctx.agent_model), None)
            if peer is None:
                raise HTTPException(status_code=400, detail=f"--agent-model '{ctx.agent_model}' is not a paired mesh peer.")
            return _agent_chat_peer(run, peer)
        return _agent_chat_local(run)

    # ------------------------------------------------------------------------------------------
    # Printable parts: the agent's model writes OpenSCAD, rendered and checked here (runtime/cad.py)
    # ------------------------------------------------------------------------------------------
    from localmesh.runtime import cad as cad_mod

    cad_jobs: dict[str, Any] = {}
    ctx.cad_jobs = cad_jobs  # the GPU queue estimate looks at them (D12)
    cad_dir = (ctx.db_path.parent / "cad") if ctx.db_path is not None else (default_localmesh_dir() / "cad")
    _CAD_FILES = {"part.scad": "text/plain; charset=utf-8", "part.stl": "model/stl", "part.3mf": "model/3mf"}

    class _LoggedCadJob(StopMixin, cad_mod.CadJob):
        """A part job whose state changes are written to the job log (see storage/jobs.py), with the Stop states."""

        _kind = "part"
        _phases: PhaseClock
        _bucket: str = ""

        def _stop_status_value(self) -> Any:
            return self.__dict__.get("status")

        def _stop_value(self) -> Optional[dict]:
            return self.__dict__.get("stop")

        def _set_stop(self, rec: dict) -> None:
            self.stop = rec

        def _store_stop(self, rec: dict) -> None:
            object.__setattr__(self, "stop", rec)

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if name == "status":
                self._stop_resolved(job_state("part", value))
                if value == "failed":
                    ctx.job_log.drop_keys(self.id)  # a failed part does not hold its resubmit key
            if name in ("status", "error", "library_id", "stop") and self.__dict__.get("_logged"):
                lib = self.__dict__.get("library_id")
                stop = self.__dict__.get("stop") or {}
                ctx.job_log.update(self.id, state=job_state("part", self.status), phase=str(self.status),
                                   error=self.__dict__.get("error") or "", result={"library_ids": [lib]} if lib else {},
                                   stop_state=str(stop.get("state") or ""), stop_reason=str(stop.get("reason") or ""))

        def snapshot(self, *a: Any, **kw: Any) -> dict:
            return {**super().snapshot(*a, **kw), "stop": self.__dict__.get("stop"),
                    "estimate": self.__dict__.get("estimate")}

    def _cad_from_log(job_id: str) -> Optional[dict]:
        row = ctx.job_log.get(job_id)
        if row is None or row["kind"] != "part":
            return None
        return {"id": job_id, "status": kind_status("part", row["state"]), "request": row.get("title"), "error": row.get("error") or "",
                "events": [], "elapsed_s": 0, "files": [], "earlier": True}

    @app.get("/api/cad/status")
    def cad_status() -> dict:
        return {**cad_mod.cad_status(ctx.resolved_bin_dir), "running": any(j.status == "running" for j in cad_jobs.values())}

    @app.post("/api/cad/install")
    def cad_install(request: Request = None) -> dict:
        ctx._require_admin(request)
        try:
            path = cad_mod.install_openscad(ctx.resolved_bin_dir)
        except (cad_mod.CadError, ctx._httpx.HTTPError, OSError) as exc:
            raise HTTPException(status_code=502, detail=f"OpenSCAD not installed: {exc}") from exc
        return {**cad_mod.cad_status(ctx.resolved_bin_dir), "path": str(path)}

    def _cad_lookup(job_id: str) -> Optional[dict]:
        fj = ctx.forwarder.get(job_id, "part")  # made on another node (#151)
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        job = cad_jobs.get(job_id)
        return job.snapshot() if job is not None else _cad_from_log(job_id)

    @app.post("/api/cad/jobs")
    def cad_start(req: CadJobRequest, request: Request) -> dict:
        """A part. The same Idempotency-Key (header or `idempotency_key`) sent again answers with the job it started."""
        ctx._drop_session(req, request)
        hop = fwd_mod.is_hop(request)
        return ctx._idempotent("part", ctx._idem_key(request, req.model_extra), _cad_lookup,
                               lambda: _cad_start(req, hop=hop), ctx._body_hash(req))

    def _cad_start(req: CadJobRequest, hop: bool = False) -> Any:
        if not req.prompt.strip() and not (req.code or "").strip():
            raise HTTPException(status_code=400, detail="Describe the part, or send OpenSCAD code to render.")
        chat_sid = (req.model_extra or {}).get("session_id")
        stored = {"prompt": req.prompt, "code": req.code, "check_size": req.check_size, "max_rounds": req.max_rounds,
                  "session_id": chat_sid}
        # an allowed GPU node designs it (#151): the request goes there, the files come back here
        fj, refused, notice = fwd_mod.route(ctx.forwarder, "part", hop=hop, fields=req.model_dump(), session_id=chat_sid,
                                            prompt=req.prompt.strip() or "OpenSCAD part", stored=stored,
                                            in_retry=ctx._in_retry(), project_id=media_chat.project_of(req))
        if refused is not None:
            return refused
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        out = _cad_start_here(req)
        if notice and isinstance(out, dict):
            out["localmesh_route_notice"] = notice  # "there, else here": made here, and the answer says so
        return out

    def _cad_start_here(req: CadJobRequest) -> dict:
        if not cad_mod.find_openscad(ctx.resolved_bin_dir):
            st = cad_mod.cad_status(ctx.resolved_bin_dir)
            raise HTTPException(status_code=400, detail=st["hint"] or "OpenSCAD is not installed on this node: "
                                "install it from System → Printable parts (POST /api/cad/install).")
        if req.code:
            try:
                cad_mod.check_source(req.code)
            except cad_mod.CadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if any(j.status == "running" for j in cad_jobs.values()):
            raise HTTPException(status_code=409, detail="A part is already being designed: wait for it or cancel it.")
        job_id = uuid.uuid4().hex[:12]
        job = _LoggedCadJob(job_id, req.prompt.strip(), cad_dir / job_id, max_rounds=req.max_rounds,
                            check_size=req.check_size, bin_dir=ctx.resolved_bin_dir, code=req.code)
        chat = None if (req.code and not req.prompt.strip()) else _agent_chat_for(job)
        chat_sid = (req.model_extra or {}).get("session_id")
        job.session_id = chat_sid
        stored = {"prompt": req.prompt, "code": req.code, "check_size": req.check_size, "max_rounds": req.max_rounds,
                  "session_id": chat_sid}
        bucket = f"rounds{req.max_rounds}" + ("/code" if req.code else "")
        origin = ctx.request_origin() or None  # started by another node: only it may follow it (#151)
        ctx.job_log.create(job_id, "part", state="queued", title=(req.prompt.strip() or "OpenSCAD part")[:120],
                           session_id=chat_sid, request=stored, retryable=True, created_at=job.started, bucket=bucket,
                           origin=origin)
        job._origin = origin
        job._logged = True
        job._bucket = bucket
        job._phases = PhaseClock(ctx.job_log, job_id)
        ctx._give_estimate("part", job)  # how long such a part usually takes here, kept to be scored (D12)
        # the chat exists before the job: a first request in a new chat creates it (with the request in it)
        if not ctx._in_retry():  # a retry: the request is already in its chat
            media_chat.start(ctx.store, chat_sid, "part", req.prompt.strip() or "OpenSCAD part",
                             media_chat.project_of(req))
        cad_jobs[job_id] = job
        while len(cad_jobs) > 50:
            old = cad_jobs.pop(next(iter(cad_jobs)))
            shutil.rmtree(old.out_dir, ignore_errors=True)  # its files are in the library

        def _run_and_keep() -> None:
            job._phases.start("generate", "the model writes the part and OpenSCAD checks it")
            job.run(chat)
            if job.status == "done" and job.files:
                job._phases.start("save", "")
                files = {n: job.out_dir / n for n in job.files if (job.out_dir / n).is_file()}
                stored = ctx._library_add("part", job.request or "OpenSCAD part", files, item_id=f"part_{job_id}",
                                      session_id=getattr(job, "session_id", None),
                                      origin=getattr(job, "_origin", None), extra={"report": job.report, "summary": getattr(job, "summary", "")})
                job.library_id = stored["id"] if stored else None
            job._phases.end()
            job._kept = True  # the files are in the library: a node that forwarded it here may fetch them
            if job.status == "done":
                media_chat.done(ctx.store, chat_sid, "part", job.request or "OpenSCAD part",
                                [getattr(job, "library_id", None)])
            else:
                media_chat.failed(ctx.store, chat_sid, "part", job.error, cancelled=job.status == "cancelled")

        threading.Thread(target=_run_and_keep, daemon=True).start()
        return job.snapshot()

    @app.get("/api/cad/jobs")
    def cad_list() -> dict:
        return {"jobs": [j.snapshot() for j in reversed(list(cad_jobs.values()))]}

    def _cad_get(job_id: str):
        job = cad_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="No such part job.")
        return job

    @app.get("/api/cad/jobs/{job_id}")
    def cad_get(job_id: str) -> dict:
        fj = ctx.forwarder.get(job_id, "part")
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        if job_id not in cad_jobs:
            old = _cad_from_log(job_id)  # a job of an earlier run (interrupted by a restart)
            if old is not None:
                return old
        return _cad_get(job_id).snapshot(with_code=True)

    def _cad_submit(stored: dict) -> Any:
        req = CadJobRequest(**stored)
        return ctx._idempotent("part", ctx._idem_key(None, req.model_extra), _cad_lookup, lambda: _cad_start(req),
                               ctx._body_hash(req))

    ctx.job_submitters["part"] = _cad_submit

    @app.post("/api/cad/jobs/{job_id}/cancel")
    def cad_cancel(job_id: str) -> dict:
        if ctx.forwarder.get(job_id, "part") is not None:
            try:
                out = ctx.forwarder.stop(job_id)
            except JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            return {**ctx.forwarder.kind_snapshot(ctx.forwarder.get(job_id, "part")), "stop": out["stop"]}
        job = _cad_get(job_id)
        if isinstance(job, StopMixin):
            try:
                job.request_stop()
            except JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
        job.cancel_event.set()
        return job.snapshot()

    @app.get("/api/cad/jobs/{job_id}/files/{name}")
    def cad_file(job_id: str, name: str) -> Response:
        fj = ctx.forwarder.get(job_id, "part")
        if fj is not None:  # made on another node: served from the copy in this node's library
            if name not in _CAD_FILES or not fj.library_ids:
                raise HTTPException(status_code=404, detail="No such file for this part.")
            try:
                path = ctx.library.file_path(fj.library_ids[0], name)
            except ctx.LibraryError as exc:
                raise HTTPException(status_code=404, detail="No such file for this part.") from exc
            return Response(content=path.read_bytes(), media_type=_CAD_FILES[name],
                            headers={"Content-Disposition": f'attachment; filename="part.{name.split(".")[1]}"'})
        job = _cad_get(job_id)
        if name not in _CAD_FILES or name not in job.files:
            raise HTTPException(status_code=404, detail="No such file for this part.")
        data = (job.out_dir / name).read_bytes()
        nice = re.sub(r"[^a-z0-9]+", "-", (job.request or "part").lower())[:40].strip("-") or "part"
        return Response(content=data, media_type=_CAD_FILES[name],
                        headers={"Content-Disposition": f'attachment; filename="{nice}.{name.split(".")[1]}"'})

    # -- library and jobs overview (the backend of the Activity and Library views) ----------------
    def _mark_chats(entries: list) -> None:
        """session_exists on each entry made in a chat: "Open chat" says so when that chat was deleted. For the owner's
        pages (not another node), also where each one is in a project (#152): `project_id`, the project of the chat it
        was made in (derived), and `projects`, the ones it was filed in with "Add to project"."""
        alive = media_chat.existing_sessions(ctx.store, (e.get("session_id") for e in entries))
        for e in entries:
            if e.get("session_id"):
                e["session_exists"] = e["session_id"] in alive
        if ctx.store is None or ctx.request_origin() or not entries:
            return
        try:
            of_chat = ctx.store.sessions_projects(e.get("session_id") for e in entries)
            filed = ctx.store.projects_for_refs("media", (e.get("id") for e in entries))
        except Exception:
            return
        for e in entries:
            e["project_id"] = of_chat.get(e.get("session_id") or "")
            e["projects"] = filed.get(e.get("id") or "", [])

    @app.get("/api/library")
    def library_list(kind: Optional[str] = None, session_id: Optional[str] = None, limit: int = 60,
                     before: Optional[float] = None) -> dict:
        items = ctx.library.list(kind=kind, session_id=session_id, limit=limit, before=before)
        _mark_chats(items)
        return {"items": items, "next_before": items[-1]["created"] if len(items) >= max(1, limit) else None}

    @app.get("/api/library/usage")
    def library_usage() -> dict:
        """Space used against the rotation limits (the Library shows it; over_limit: only protected items left)."""
        return ctx.library.usage()

    @app.get("/api/library/{item_id}")
    def library_get(item_id: str) -> dict:
        try:
            meta = ctx.library.get(item_id)
        except ctx.LibraryError:
            meta = None
        if meta is None or ctx.origin_denied(meta.get("origin")):  # another node sees only what it started
            raise HTTPException(status_code=404, detail="No such item.")
        _mark_chats([meta])
        return meta

    @app.get("/api/library/{item_id}/files/{name}")
    def library_file(item_id: str, name: str) -> Response:
        if ctx.request_origin():  # another node fetches only the files of the jobs it started (#151)
            try:
                meta = ctx.library.get(item_id)
            except ctx.LibraryError:
                meta = None
            if meta is None or ctx.origin_denied(meta.get("origin")):
                raise HTTPException(status_code=404, detail="No such item.")
        try:
            path = ctx.library.file_path(item_id, name)
        except ctx.LibraryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path, media_type=ctx._lib_media_type(name),
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/library/{item_id}/thumb")
    def library_thumb(item_id: str) -> Response:
        """A small WebP made once per image; 404 for kinds without one (or without Pillow): the UI uses an icon or
        the original."""
        try:
            path = ctx.library.thumb_path(item_id)
        except ctx.LibraryError:
            path = None
        if path is None:
            raise HTTPException(status_code=404, detail="No thumbnail for this item.")
        return FileResponse(path, media_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})

    @app.patch("/api/library/{item_id}")
    def library_patch(item_id: str, body: LibraryPatchRequest, request: Request = None) -> dict:
        """{protected: bool}: a protected item is never removed by rotation."""
        ctx._require_admin(request)
        try:
            meta = ctx.library.set_protected(item_id, body.protected)
        except ctx.LibraryError as exc:
            raise HTTPException(status_code=404, detail="No such item.") from exc
        _mark_chats([meta])
        return meta

    @app.delete("/api/library/{item_id}")
    def library_delete(item_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        try:
            ok = ctx.library.delete(item_id)
        except ctx.LibraryError:
            ok = False
        if not ok:
            raise HTTPException(status_code=404, detail="No such item.")
        if ctx.store is not None:  # its filings go with it (foreign keys are off: by hand)
            ctx.store.delete_items_for_ref("media", item_id)
        return {"deleted": item_id}

    # -- project items (#152, step 4): media, Canvas work and agent results of a project -----------------------
    # Media and Canvas made in a project chat are derived (the library item's session_id, the messages' artifacts),
    # so moving a chat moves them; anything else is filed explicitly (project_items). Same access as the projects:
    # the main token or a full-scope device token (the scope middleware keeps peer and api tokens out); agent
    # results, which hold code diffs, only for the callers that may see the agent runs (_require_admin).

    def _items_store() -> Any:
        if ctx.store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        return ctx.store

    def _live_project(st: Any, project_id: str) -> dict:
        proj = st.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        return proj

    def _can_see_agent(request: Optional[Request]) -> bool:
        try:
            ctx._require_admin(request)
        except HTTPException:
            return False
        return True

    def _media_entry(meta: dict, *, filed: Optional[dict], derived: bool) -> dict:
        return {"kind": "media", "ref": meta["id"], "item_ref": filed["item_ref"] if filed else None,
                "derived": derived, "title": meta.get("prompt") or "", "created": meta.get("created"),
                "variant_of": filed.get("variant_of") if filed else None, "item": meta}

    def _agent_entry(row: dict) -> dict:
        data = row.get("data") or {}
        return {"kind": "agent", "ref": row["ref"], "item_ref": row["item_ref"], "derived": False,
                "title": row.get("title") or data.get("task") or "", "created_at": row["created_at"],
                "variant_of": row.get("variant_of"), "data": data}

    def _project_items(st: Any, project_id: str, kind: str, request: Optional[Request]) -> list[dict]:
        if kind == "media":
            filed = {r["ref"]: r for r in st.list_project_items(project_id, "media")}
            sids = set(st.project_session_ids(project_id))
            metas = ctx.library.for_project(sids, set(filed))  # a filed item rotated out of the library is skipped
            _mark_chats(metas)
            return [_media_entry(m, filed=filed.get(m["id"]), derived=m.get("session_id") in sids) for m in metas]
        if kind == "canvas":
            derived = st.project_canvas(project_id)
            seen = {e["ref"] for e in derived}
            rows = [r for r in st.list_project_items(project_id, "canvas") if r["ref"] not in seen]
            found = st.canvas_by_refs(r["ref"] for r in rows)
            out = [{**e, "item_ref": None, "derived": True} for e in derived]
            for r in rows:
                if r["ref"] in found:
                    out.append({**found[r["ref"]], "item_ref": r["item_ref"], "derived": False,
                                "variant_of": r.get("variant_of")})
            out.sort(key=lambda e: e.get("created_at") or "", reverse=True)
            return out
        if not _can_see_agent(request):
            return []
        return [_agent_entry(r) for r in st.list_project_items(project_id, "agent")]

    @app.get("/api/projects/{project_id}/items")
    def project_items(project_id: str, kind: str = "media", limit: int = 60, offset: int = 0,
                      request: Request = None) -> dict:  # type: ignore[assignment]
        """A project's media, Canvas work or agent results (`kind`), derived and filed, newest first, paginated
        (`offset`, `next_offset`). `total` is the count of every page."""
        if kind not in {"media", "canvas", "agent"}:
            raise HTTPException(status_code=422, detail="kind must be media, canvas or agent.")
        st = _items_store()
        _live_project(st, project_id)
        items = _project_items(st, project_id, kind, request)
        start = max(0, int(offset))
        size = max(1, min(int(limit), 200))
        page = items[start:start + size]
        nxt = start + size if start + size < len(items) else None
        return {"items": page, "total": len(items), "next_offset": nxt}

    @app.post("/api/projects/{project_id}/items")
    def project_item_add(project_id: str, req: ProjectItemRequest,
                         request: Request = None) -> dict:  # type: ignore[assignment]
        """File an item in a project: a library item ("Add to project"), a Canvas artifact ("<message id>:<index>")
        or a finished agent run (its summary, changed files and diff are kept, so it survives a restart)."""
        st = _items_store()
        proj = _live_project(st, project_id)
        if proj.get("archived"):
            raise HTTPException(status_code=409, detail="The project is archived: unarchive it first.")
        kind, ref = req.kind, req.ref.strip()
        title, data = "", None
        if kind == "media":
            try:
                meta = ctx.library.get(ref)
            except ctx.LibraryError:
                meta = None
            if meta is None:
                raise HTTPException(status_code=404, detail="No such library item.")
            title = (meta.get("prompt") or "")[:200]
        elif kind == "canvas":
            found = st.canvas_by_refs([ref])
            if ref not in found:
                raise HTTPException(status_code=404, detail="No such Canvas artifact.")
            title = found[ref]["title"]
        elif kind == "agent":
            ctx._require_admin(request)
            run = agent_runs.get(ref)
            if run is None:
                raise HTTPException(status_code=404, detail="No such agent run (runs are kept in memory until a restart: "
                                    "file it before then).")
            if run.status in {"pending", "running"}:
                raise HTTPException(status_code=409, detail="The run is still going: it is filed once it stops.")
            with agent_file_lock:  # not while an Apply / Discard is emptying the workspace
                data = _agent_result(run)
            title = run.task[:200]
        else:
            raise HTTPException(status_code=422, detail="kind must be media, canvas or agent.")
        try:
            row = st.add_project_item(project_id, kind, ref, title=title, variant_of=req.variant_of, data=data)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        return {"status": "ok", "item": row}

    @app.delete("/api/projects/{project_id}/items/{item_ref}")
    def project_item_delete(project_id: str, item_ref: str) -> dict:
        """Unfile an item (the library item, the chat or the run itself is left alone). A derived item has no
        item_ref: it leaves the project with its chat."""
        if not _items_store().delete_project_item(project_id, item_ref):
            raise HTTPException(status_code=404, detail="No such item in this project.")
        return {"status": "ok", "item_ref": item_ref}

    @app.get("/api/jobs")
    def jobs_overview() -> dict:
        """Everything long-running in one list: images, videos, songs, parts, agent runs, downloads, benchmark."""
        out: list[dict] = []
        for j in ctx.image_jobs.values():
            out.append({"id": j["id"], "kind": "image", "status": j["status"], "title": j["prompt"][:120],
                        "created_at": j["created_at"], "progress": round(100 * j["done"] / max(1, j["n"])),
                        "session_id": j.get("session_id"), "error": j.get("error"), "stop": j.get("stop")})
        for j in ctx.video_jobs.values():
            snap = ctx._video_snapshot(j)
            status = {"queued": "queued", "in_progress": "running", "completed": "completed"}.get(snap["status"], snap["status"])
            out.append({"id": snap["id"], "kind": "video", "status": status, "title": snap["prompt"][:120],
                        "created_at": snap["created_at"], "progress": snap.get("progress", 0),
                        "session_id": snap.get("session_id"), "library_id": snap.get("library_id"),
                        "error": (snap.get("error") or {}).get("message") if snap.get("error") else None,
                        "stop": snap.get("stop")})
        for j in ctx.music_jobs.values():
            status = {"writing": "running", "in_progress": "running"}.get(j["status"], j["status"])
            out.append({"id": j["id"], "kind": "music", "status": status,
                        "title": (j.get("title") or j.get("prompt") or "music")[:120], "created_at": j["created_at"],
                        "progress": None, "session_id": j.get("session_id"), "library_id": j.get("library_id"),
                        "error": (j.get("error") or {}).get("message") if j.get("error") else None,
                        "stop": j.get("stop")})
        for j in cad_jobs.values():
            snap = j.snapshot()
            status = {"done": "completed", "pending": "queued"}.get(snap.get("status"), snap.get("status"))
            out.append({"id": snap["id"], "kind": "part", "status": status, "title": (j.request or "part")[:120],
                        "created_at": int(getattr(j, "started", 0) or 0) or None, "progress": None,
                        "session_id": getattr(j, "session_id", None), "library_id": getattr(j, "library_id", None),
                        "error": snap.get("error"), "stop": snap.get("stop")})
        for r in agent_runs.values():
            out.append({"id": r.id, "kind": "agent", "status": {"done": "completed"}.get(r.status, r.status),
                        "title": (getattr(r, "task", "") or "")[:120], "created_at": int(getattr(r, "started", 0) or 0),
                        "progress": None, "error": getattr(r, "error", None) or None})
        for kind_, store_ in (("export", "export_jobs"), ("restore", "restore_jobs")):  # archives (#154)
            for j in getattr(ctx, store_, {}).values():
                out.append({"id": j["id"], "kind": kind_, "status": j["status"], "title": j.get("title") or "",
                            "created_at": j.get("created_at"), "progress": None, "error": j.get("error"),
                            "stop": j.get("stop")})
        with ctx.active_runs_lock:  # answers being written, from any device: they can be stopped here too
            for sid, run in ctx.active_runs.items():
                if run.get("status") == "running":
                    out.append({"id": sid, "kind": "chat", "status": "running", "title": str(run.get("prompt") or "")[:120],
                                "created_at": int(run.get("started_at") or 0), "progress": None, "session_id": sid,
                                "error": None, "stop": run.get("stop")})
        out.extend(ctx.forwarder.activity())  # made on another node (#151): its phases, Stop, copy state
        for x in out:  # Stop: requested, stopped (confirmed), or failed with the reason
            if x.get("stop"):
                x["status"] = stop_status(x["status"], x["stop"])
        # timed phases: the current one, what it waits for, how long; an estimate only from measured runs
        clocks: dict[str, Any] = {j["id"]: j for j in (*ctx.image_jobs.values(), *ctx.video_jobs.values(),
                                                        *ctx.music_jobs.values(),
                                                        *getattr(ctx, "export_jobs", {}).values(),
                                                        *getattr(ctx, "restore_jobs", {}).values()) if isinstance(j, LoggedJob)}
        clocks.update({j.id: j for j in cad_jobs.values() if hasattr(j, "_phases")})
        for x in out:
            src = clocks.get(x["id"])
            if src is None:
                continue
            view = src.phases_view() if isinstance(src, LoggedJob) else src._phases.view()
            if x["status"] in {"running", "queued", "pending", "stop_requested", "stop_failed"}:
                x.update(view)
                # the estimate given when the job started (D12): the same one the chat card shows, scored later
                x["estimate"] = src.get("estimate") if isinstance(src, LoggedJob) else src.__dict__.get("estimate")
            else:
                x["phases"] = view["phases"]
        # jobs of earlier runs from the job log: interrupted by a restart (with Retry), or finished before it
        seen = {x["id"] for x in out}
        out.extend(snapshot_from_row(r) for r in ctx.job_log.earlier(30) if r["id"] not in seen)
        active = {"running", "queued", "pending", "stop_requested", "stop_failed", "copying"}
        _mark_chats([x for x in out if x["status"] not in active])  # a new chat's first answer
        out.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
        running = sum(1 for x in out if x["status"] in active)
        gpu = ctx.gov.status() if ctx.gov is not None else None
        rec = ctx.job_log.last_reconcile
        recovery = {"interrupted": len(rec.get("interrupted") or []), "left_running": rec.get("left_running") or [],
                    "worker_processes": rec.get("worker_processes") or [], "foreign": rec.get("foreign") or {}}
        return {"jobs": out, "running": running, "gpu": gpu, "recovery": recovery}

    @app.get("/api/jobs/estimates")
    def job_estimates(limit: int = 10, kind: Optional[str] = None) -> dict:
        """The newest finished media jobs that were shown an estimate (D12): the interval shown, what each really
        took in its terms, and whether that fell inside. What scripts/measure_gpu_queue.py scores."""
        if kind is not None and kind not in ("image", "video", "music", "part"):
            raise HTTPException(status_code=400, detail="kind must be image, video, music or part.")
        jobs = ctx.job_log.scored(max(1, min(int(limit), 200)), kind)
        counted = [j for j in jobs if j["inside"] is not None]
        return {"jobs": jobs, "counted": len(counted), "inside": sum(1 for j in counted if j["inside"])}

    retry_lock = threading.Lock()

    @app.post("/api/jobs/{kind}/{job_id}/retry")
    def job_retry(kind: str, job_id: str) -> dict:
        """Interrupted · Retry: the stored request goes through its normal route again (validation, the chat, the
        GPU governor). Pressed twice, it answers with the job the first press started."""
        with retry_lock:
            row = ctx.job_log.get(job_id)
            if row is None or row["kind"] != kind:
                raise HTTPException(status_code=404, detail="No such job in the job log.")
            done = row.get("retried_by") or ""
            if done and not done.startswith("pending:"):
                return {"retried": True, "kind": kind, "id": done, "existing": True}
            if done:
                raise HTTPException(status_code=409, detail="This job is being sent again already.")
            if row["state"] != "interrupted":
                raise HTTPException(status_code=409, detail="Only an interrupted job can be retried.")
            submit = ctx.job_submitters.get(kind)
            if not row["retryable"] or submit is None:
                raise HTTPException(status_code=409, detail=row.get("not_retryable_reason")
                                    or "This job cannot be sent again from here.")
            sid = row.get("session_id")
            if sid and ctx.store is not None and not media_chat.existing_sessions(ctx.store, [sid]):
                # a deleted chat stays deleted: Retry would bring it back with a result nobody can open
                raise HTTPException(status_code=409, detail="The chat of this job was deleted: it cannot be sent again.")
            token = f"pending:{uuid.uuid4().hex[:12]}"
            if not ctx.job_log.claim_retry(job_id, token):  # another press (or another LocalMesh) was first
                again = ctx.job_log.get(job_id) or {}
                return {"retried": True, "kind": kind, "id": again.get("retried_by"), "existing": True}
            ok = False
            ctx._retrying.on = True  # the request is already in its chat: the route does not add it again
            try:
                try:
                    # the retry's own resubmit key: a second press can never start a second job
                    res = submit({**(row.get("request") or {}), "idempotency_key": f"retry:{job_id}"})
                except ValidationError as exc:
                    raise HTTPException(status_code=400, detail=f"The stored request is no longer valid: {exc}") from exc
                if isinstance(res, Response):  # the route refused it (e.g. the service is no longer set up)
                    try:
                        import json as _json

                        body = _json.loads(bytes(res.body))
                        msg = (body.get("error") or {}).get("message") or body.get("detail") or ""
                    except Exception:
                        msg = ""
                    raise HTTPException(status_code=res.status_code, detail=msg or f"HTTP {res.status_code}")
                new_id = str(res["id"])
                ctx.job_log.link_retry(job_id, new_id)
                ok = True
            finally:
                ctx._retrying.on = False
                if not ok:
                    ctx.job_log.release_retry(job_id, token)
            return {"retried": True, "kind": kind, "id": new_id, "existing": False, "job": res}

    @app.post("/api/jobs/{kind}/{job_id}/cancel")
    def job_cancel(kind: str, job_id: str, request: Request = None) -> dict:
        """One Stop for every kind of job in Activity: an image waits no longer for its turn (the ones already made
        stay), a video stops (also mid-render), a part, an agent run or an answer being written stops. A job made
        on another node (#151) is stopped there; "stopped" only once that node's job ended cancelled. Another node
        stops only the jobs it started here."""
        if not _peer_may_see(kind, job_id):
            raise HTTPException(status_code=404, detail=f"No such {kind} job.")
        if ctx.forwarder.get(job_id, kind) is not None:
            try:
                return ctx.forwarder.stop(job_id)
            except JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
        if kind == "image":
            return ctx._stop_job("image", ctx.image_jobs.get(job_id), job_id)
        if kind == "video":
            job = ctx.video_jobs.get(job_id)

            def tell_video() -> Any:
                vt = ctx._video_tenant()
                return vt.cancel() if vt is not None and job is not None and job.get("_rendering") else None
            return ctx._stop_job("video", job, job_id, tell_video)
        if kind == "music":
            mjob = ctx.music_jobs.get(job_id)

            def tell_music() -> Any:
                mt = ctx._music_tenant()
                return mt.cancel() if mt is not None and mjob is not None and mjob.get("status") == "in_progress" else None
            return ctx._stop_job("music", mjob, job_id, tell_music)
        if kind == "part":
            snap = cad_cancel(job_id)
            stop = snap.get("stop") or {}
            return {"status": stop.get("state") or "stop_requested", "kind": kind, "id": job_id, "stop": stop or None}
        if kind == "agent":
            return agent_cancel(job_id, request)
        if kind == "export":
            ctx._require_owner(request)
            return ctx._stop_job("export", getattr(ctx, "export_jobs", {}).get(job_id), job_id)
        if kind == "restore":
            ctx._require_owner(request)
            return ctx._stop_job("restore", getattr(ctx, "restore_jobs", {}).get(job_id), job_id)
        if kind == "chat":
            ev = ctx.active_cancels.get(job_id)
            if ev is None:
                raise HTTPException(status_code=404, detail="No answer is being written for this chat.")
            with ctx.active_runs_lock:
                run = ctx.active_runs.get(job_id)
            stop = None
            if isinstance(run, LoggedJob):
                try:
                    stop = run.request_stop()
                except JobFinished as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from None
            ev.set()
            return {"status": "stop_requested", "kind": kind, "id": job_id, "stop": stop}
        raise HTTPException(status_code=400, detail="kind must be image, video, music, part, agent, export, restore or chat.")

    _JOB_EXTRA = {"image": ("width", "height", "steps"), "video": ("seconds", "size"),
                  "music": ("title", "caption", "lyrics", "language", "duration", "notice"), "part": ("report", "summary")}

    def _peer_may_see(kind: str, job_id: str) -> bool:
        """Another node (a peer-scope token) sees and stops only the jobs it started here (#151)."""
        if not ctx.request_origin():
            return True
        mem = {"image": ctx.image_jobs, "video": ctx.video_jobs, "music": ctx.music_jobs}.get(kind, {}).get(job_id)
        if mem is None and kind == "part":
            mem = cad_jobs.get(job_id)
        if mem is not None:
            return not ctx.origin_denied(getattr(mem, "_origin", None))
        if ctx.forwarder.get(job_id) is not None:
            return False  # this node's own job, made on another node
        row = ctx.job_log.get(job_id)
        return row is not None and not ctx.origin_denied(row.get("origin"))

    @app.get("/api/jobs/{kind}/{job_id}")
    def job_status(kind: str, job_id: str) -> dict:
        """One job in one shape, for a node that forwarded it here (#151): state (job log words), the current phase,
        progress, Stop, error, and its files in the library (id, name, size) once it is over. Peer scope: only the
        jobs that node started."""
        if kind not in _JOB_EXTRA:
            raise HTTPException(status_code=400, detail="kind must be image, video, music or part.")
        if not _peer_may_see(kind, job_id):
            raise HTTPException(status_code=404, detail=f"No such {kind} job.")
        fj = ctx.forwarder.get(job_id, kind)
        if fj is not None:
            return {"id": fj.id, "kind": kind, "state": fj.public_status(), "forwarded": fj.view(),
                    "library_ids": fj.library_ids, "files": [], "error": fj.error or None, "stop": fj.stop,
                    "estimate": fj.estimate,
                    **{k: v for k, v in fj.phases.view().items() if k in ("phase", "phase_detail")}}
        state, view, progress, stop, error, ids, extra = "", {}, None, None, "", [], {}
        estimate: Optional[dict] = None
        mem = {"image": ctx.image_jobs, "video": ctx.video_jobs, "music": ctx.music_jobs}.get(kind, {}).get(job_id)
        part = cad_jobs.get(job_id) if kind == "part" else None
        if mem is not None:
            state = job_state(kind, mem.get("status"))
            estimate = mem.get("estimate")
            view = mem.phases_view() if isinstance(mem, LoggedJob) else {}
            stop = mem.get("stop")
            err = mem.get("error")
            error = (err.get("message") if isinstance(err, dict) else err) or ""
            ids = list(mem.get("library_ids") or [])
            if mem.get("library_id") and mem.get("library_id") not in ids:
                ids.append(mem.get("library_id"))
            extra = {k: mem.get(k) for k in _JOB_EXTRA[kind] if mem.get(k) is not None}
            if kind == "video":
                progress = ctx._video_snapshot(mem).get("progress")
            elif kind == "image":
                progress = round(100 * int(mem.get("done") or 0) / max(1, int(mem.get("n") or 1)))
        elif part is not None:
            state = job_state("part", part.status)
            if state == "completed" and not getattr(part, "_kept", False):
                state = "running"  # its files are being stored: not over until they can be fetched
            view = part._phases.view() if hasattr(part, "_phases") else {}
            stop, error = part.__dict__.get("stop"), part.error or ""
            estimate = part.__dict__.get("estimate")
            lib = getattr(part, "library_id", None)
            ids = [lib] if lib else []
        else:
            row = ctx.job_log.get(job_id)
            if row is None or row["kind"] != kind:
                raise HTTPException(status_code=404, detail=f"No such {kind} job.")
            state, error = row["state"], row.get("error") or ""
            estimate = row.get("estimate")
            ids = list((row.get("result") or {}).get("library_ids") or [])
            if row.get("stop_state"):
                stop = {"state": row["stop_state"], "reason": row.get("stop_reason") or None}
        files: list[dict] = []
        if state in ("completed", "cancelled"):  # a stopped image job keeps the images it made
            for lib in ids:
                try:
                    meta = ctx.library.get(lib)
                except ctx.LibraryError:
                    meta = None
                if not meta:
                    continue
                for k in _JOB_EXTRA[kind]:
                    if (meta.get("extra") or {}).get(k) is not None:
                        extra.setdefault(k, meta["extra"][k])
                for name in meta.get("files") or []:
                    try:
                        size = ctx.library.file_path(lib, name).stat().st_size
                    except (ctx.LibraryError, OSError):
                        continue
                    files.append({"library_id": lib, "name": name, "bytes": size})
        return {"id": job_id, "kind": kind, "state": state, "phase": view.get("phase"),
                "phase_detail": view.get("phase_detail"), "phases": view.get("phases") or [], "progress": progress,
                "stop": stop, "error": error or None, "library_ids": ids, "files": files, "extra": extra,
                "estimate": estimate}

    @app.post("/api/jobs/{kind}/{job_id}/copy")
    def job_retry_copy(kind: str, job_id: str) -> dict:
        """Retry copy: a job done on another node whose files did not reach this one is copied again (#151)."""
        if kind not in _JOB_EXTRA:
            raise HTTPException(status_code=400, detail="kind must be image, video, music or part.")
        try:
            return ctx.forwarder.retry_copy(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="No such job made on another node.") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    #: an agent result kept in a project (#152): what the Results tab shows after a restart
    _AGENT_DIFF_MAX = 200_000

    def _agent_result(run: "AgentRun") -> dict:
        snap = run.snapshot(with_diff=True)
        diff = snap.get("diff") or ""
        return {"task": run.task[:2000], "status": run.status, "summary": (run.summary or "")[:8000],
                "error": (run.error or "")[:1000], "folder": snap.get("folder") or "", "steps": snap.get("steps", 0),
                "elapsed_s": snap.get("elapsed_s", 0), "changed": (snap.get("changed") or [])[:500],
                "diff": diff[:_AGENT_DIFF_MAX], "diff_truncated": len(diff) > _AGENT_DIFF_MAX,
                "finished": run.finished or None}

    def _file_agent_run(run: "AgentRun") -> None:
        """File a stopped run in its project, once (when the run stops, or at Apply / Discard if that comes first,
        while the diff is still there); a project deleted meanwhile just gets nothing."""
        if ctx.store is None or not run.project_id:
            return
        with agent_file_lock:
            if run.filed:
                return
            run.filed = True
            try:
                ctx.store.add_project_item(run.project_id, "agent", run.id, title=run.task[:200],
                                           data=_agent_result(run))
            except ProjectNotFound:
                pass
            except Exception:  # never let the filing break the run's own state
                import logging

                logging.getLogger("localmesh.agent").exception("could not file agent run %s in project %s", run.id,
                                                               run.project_id)

    def _refile(run: "AgentRun") -> None:
        """Apply / discard after the filing: the kept result says so."""
        if ctx.store is not None:
            try:
                ctx.store.update_project_item_data("agent", run.id, {"status": run.status})
            except Exception:
                pass

    def _agent_get(run_id: str) -> "AgentRun":
        run = agent_runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="No such agent run.")
        return run

    @app.post("/api/agent/runs")
    def agent_start(req: AgentRunRequest, request: Request = None) -> dict:
        ctx._require_admin(request)
        from localmesh.runtime.code_exec import sandbox_status

        if ctx.agent_chat is None and sandbox_status() != "bwrap":
            import shutil as _sh

            hint = ("bubblewrap is installed but cannot create namespaces here: if LocalMesh runs as a systemd user "
                    "service, remove PrivateTmp=true from its unit." if _sh.which("bwrap") and sys.platform.startswith("linux")
                    else "this machine does not have it. Run the agent on a Linux node.")
            raise HTTPException(status_code=400, detail="The agent runs commands only inside the Linux sandbox "
                                f"(bubblewrap): {hint}")
        project_id = (req.project_id or "").strip() or None
        if project_id is not None:
            proj = ctx.store.get_project(project_id) if ctx.store is not None else None
            if proj is None:
                raise HTTPException(status_code=404, detail="Project not found.")
            if proj.get("archived"):
                raise HTTPException(status_code=409, detail="The project is archived: unarchive it first.")
        with agent_lock:
            if any(r.status == "running" for r in agent_runs.values()):
                raise HTTPException(status_code=409, detail="An agent run is already in progress.")
            run_id = uuid.uuid4().hex[:12]
            try:
                ws = Workspace.create(Path(req.folder), run_id, ctx.workspaces_dir)
            except (WorkspaceError, OSError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            run = AgentRun(task=req.task, workspace=ws, chat=lambda m, t: {}, max_steps=req.max_steps,
                           max_seconds=req.max_minutes * 60, id=run_id, project_id=project_id)
            try:
                run.chat = _agent_chat_for(run)
            except HTTPException:
                ws.discard()
                raise
            agent_runs[run_id] = run
            finished = [k for k, r in agent_runs.items() if r.status != "running"]
            for k in finished[: max(0, len(agent_runs) - 50)]:  # bounded history (a run keeps its whole log)
                agent_runs.pop(k, None)
        def _go() -> None:
            run.run()
            _file_agent_run(run)

        threading.Thread(target=_go, daemon=True, name=f"agent-{run_id}").start()
        return run.snapshot()

    @app.get("/api/agent/runs")
    def agent_list(request: Request = None) -> dict:
        ctx._require_admin(request)
        runs = sorted(agent_runs.values(), key=lambda r: r.started, reverse=True)
        return {"runs": [{k: v for k, v in r.snapshot().items() if k != "events"} for r in runs],
                "model": ctx.agent_model or "local"}

    @app.get("/api/agent/runs/{run_id}")
    def agent_get(run_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        return _agent_get(run_id).snapshot(with_diff=True)

    @app.post("/api/agent/runs/{run_id}/cancel")
    def agent_cancel(run_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        run = _agent_get(run_id)
        run.cancel_event.set()
        return run.snapshot()

    @app.post("/api/agent/runs/{run_id}/apply")
    def agent_apply(run_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        run = _agent_get(run_id)
        if run.status not in {"done", "failed", "cancelled"}:
            raise HTTPException(status_code=409, detail=f"The run is {run.status}: apply it once it has stopped.")
        with agent_file_lock:  # waits for a filing in progress (the run's own, when it stopped)
            if run.status not in {"done", "failed", "cancelled"}:  # applied / discarded meanwhile
                raise HTTPException(status_code=409, detail=f"The run is {run.status}: apply it once it has stopped.")
            _file_agent_run(run)  # before the workspace goes: the filed result keeps its diff
            try:
                applied = run.workspace.apply()
            except ApplyConflict as exc:
                # structured so the UI can list the files; nothing was written, the run stays reviewable
                raise HTTPException(status_code=409, detail={"message": str(exc), "conflicts": exc.paths}) from exc
            except (WorkspaceError, OSError) as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            run.status = "applied"
            run.workspace.discard()
            _refile(run)
        return {**run.snapshot(), "applied": applied}

    @app.post("/api/agent/runs/{run_id}/discard")
    def agent_discard(run_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        run = _agent_get(run_id)
        if run.status == "running":
            raise HTTPException(status_code=409, detail="Cancel the run first.")
        with agent_file_lock:  # waits for a filing in progress
            if run.status in ("applied", "discarded", "pending", "running"):
                # checked under the lock: an Apply that just finished is never turned into "discarded"
                raise HTTPException(status_code=409, detail=f"This run is {run.status}: nothing to discard.")
            _file_agent_run(run)
            run.workspace.discard()
            run.status = "discarded"
            _refile(run)
        return run.snapshot()

    @app.exception_handler(RequestValidationError)
    async def _v1_validation_errors(request: Request, exc: RequestValidationError):
        """Return OpenAI / Anthropic-shaped errors to SDK clients instead of FastAPI's 422 detail list."""
        path = request.url.path
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = f"{loc}: {first.get('msg', 'invalid request')}" if loc else str(first.get("msg", "invalid request"))
        if path.startswith("/v1/messages"):
            return JSONResponse(status_code=400, content=anthropic_error(msg))
        if path.startswith("/v1/"):
            return JSONResponse(status_code=400, content=openai_error(msg))
        from fastapi.exception_handlers import request_validation_exception_handler

        return await request_validation_exception_handler(request, exc)

    @app.post("/mcp")
    def mcp_http_endpoint(payload: dict[str, Any]) -> Response:
        """Streamable HTTP JSON-RPC 2.0 MCP Server endpoint exposing LocalMesh tools."""
        mcp_server = LocalMeshMCPServer(
            pipeline=ctx.state["pipeline"],
            profile=ctx.state["profile"],
            pool=ctx.state["pool"],
            mesh=ctx.state["mesh"],
        )
        resp = mcp_server.handle_message(payload)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(content=resp)

    @app.get("/api/mcp/tools")
    def mcp_list_external_tools() -> dict:
        """List external MCP servers configured in config/mcp.yaml and their discovered tools."""
        return {
            "servers": [s.name for s in ctx.mcp_mgr.servers],
            "tools": [t.model_dump() for t in ctx.mcp_mgr.list_tools()],
        }

    @app.post("/api/mcp/call")
    def mcp_call_external_tool(req: MCPToolCallRequest, request: Request = None) -> dict:
        """Invoke a tool on a configured external MCP server."""
        ctx._require_admin(request)
        try:
            res = ctx.mcp_mgr.call_tool(req.server, req.tool, req.arguments)
            return {"status": "ok", "result": res}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/kb/status")
    def kb_status() -> dict:
        if ctx.kb is None:
            return {"files": 0, "chunks": 0, "sources": []}
        return ctx.kb.status()

    @app.post("/api/kb/index")
    def kb_index_folder(req: KBIndexRequest, request: Request = None) -> dict:
        ctx._require_admin(request)
        if ctx.kb is None:
            raise HTTPException(status_code=503, detail="Knowledge Base storage unavailable.")
        try:
            stats = ctx.kb.index_folder(Path(req.path))
            return {"status": "ok", **stats}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/kb/embed")
    def kb_embed_missing(request: Request = None) -> dict:
        """Vectors for chunks indexed before the embedder was downloaded (search by meaning for them too)."""
        ctx._require_admin(request)
        if ctx.kb is None:
            raise HTTPException(status_code=503, detail="Knowledge Base storage unavailable.")
        if ctx.embedder is None or not ctx.embedder.available():
            raise HTTPException(status_code=400, detail="Download the embedding model first (System -> Models).")
        try:
            added = ctx.kb.embed_missing()
        except EmbedderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"status": "ok", "embedded": added, **ctx.kb.status()}

    @app.post("/api/kb/clear")
    def kb_clear(request: Request = None) -> dict:
        ctx._require_admin(request)
        if ctx.kb is not None:
            ctx.kb.clear()
        return {"status": "ok"}
