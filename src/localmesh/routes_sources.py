"""Project sources (#153, 0.10.0): list, upload, link a KB folder, rescan, remove.

Same access as the projects: the main token or a full-scope device token (the scope middleware keeps peer and api
tokens out of /api/projects). Indexing a folder by its path needs the owner (the main token): it reads a path of
this machine."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from localmesh.runtime.media import MediaError, parse_multipart
from localmesh.storage.project_sources import MAX_UPLOAD_BYTES, ProjectSources, SourceError

#: one file per request (the UI sends them one by one): the body is refused past this, on its declared length before
#: anything is read and while it streams in, so a request never holds more than one file in memory
_MAX_BODY = MAX_UPLOAD_BYTES + 64 * 1024
_MAX_FILES = 8


def register(app: Any, ctx: Any) -> None:
    def _sources() -> ProjectSources:
        ps = getattr(ctx, "project_sources", None)
        if ps is None:
            raise HTTPException(status_code=503, detail="Project sources are unavailable (no session or KB storage).")
        return ps

    def _fail(exc: SourceError) -> HTTPException:
        return HTTPException(status_code=exc.status, detail=exc.message)

    async def _read_body(request: Request, cap: int, what: str) -> bytes:
        declared = request.headers.get("content-length", "").strip()
        if declared.isdigit() and int(declared) > cap:
            raise HTTPException(status_code=413, detail=what)
        buf = bytearray()
        async for part in request.stream():
            buf.extend(part)
            if len(buf) > cap:
                raise HTTPException(status_code=413, detail=what)
        return bytes(buf)

    @app.get("/api/projects/{project_id}/sources")
    def list_project_sources(project_id: str) -> dict:
        """The project's sources with their state, a count per state, and the node's KB folders that can be linked."""
        ps = _sources()
        try:
            rows = ps.list(project_id)
        except SourceError as exc:
            raise _fail(exc) from None
        linked = ps.linked_roots(project_id)
        folders = [{**f, "linked": f["root_id"] in linked} for f in ps.kb.roots()]
        return {"sources": rows, "summary": ps.summary(project_id), "folders": folders,
                "max_upload_bytes": MAX_UPLOAD_BYTES}

    @app.post("/api/projects/{project_id}/sources")
    async def add_project_sources(project_id: str, request: Request) -> Any:
        """Add sources: multipart/form-data with one or more `file` fields (uploads), or JSON `{folder_root_id}` (a
        folder the node's KB already indexed) or `{path}` (a folder to index now)."""
        ps = _sources()
        ctype = request.headers.get("content-type", "")
        if ctype.lower().startswith("multipart/form-data"):
            body = await _read_body(request, _MAX_BODY, f"Send one file of at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"
                                                                  " per request.")
            try:
                _fields, files = await asyncio.to_thread(parse_multipart, body, ctype)
            except MediaError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            files = [f for f in files if f[0] == "file"]
            if not files:
                raise HTTPException(status_code=400, detail="Send the files as 'file' fields.")
            if len(files) > _MAX_FILES:
                raise HTTPException(status_code=400, detail=f"At most {_MAX_FILES} files at a time.")
            added: list[dict] = []
            errors: list[dict] = []
            for _field, filename, _type, data in files:
                try:
                    added.append(await asyncio.to_thread(ps.add_upload, project_id, filename, data))
                except SourceError as exc:
                    if exc.status == 404 or len(files) == 1:
                        raise _fail(exc) from None
                    errors.append({"name": filename[:160], "status": exc.status, "detail": exc.message})
            return {"status": "ok", "sources": added, "errors": errors, "summary": ps.summary(project_id)}
        raw = await _read_body(request, 64 * 1024, "The request is too large.")
        try:
            req = json.loads(raw or b"{}")
        except ValueError:
            raise HTTPException(status_code=400, detail="Send JSON {folder_root_id} or {path}, or multipart files.") from None
        if not isinstance(req, dict):
            raise HTTPException(status_code=400, detail="Send JSON {folder_root_id} or {path}.")
        root_id, path = req.get("folder_root_id"), req.get("path")
        try:
            if isinstance(path, str) and path.strip():
                ctx._require_owner(request)  # reading a path of this machine: not for a device token
                row = await asyncio.to_thread(ps.link_folder, project_id, path=Path(path.strip()))
            elif isinstance(root_id, str) and root_id.strip():
                row = await asyncio.to_thread(ps.link_folder, project_id, root_id=root_id.strip())
            else:
                raise HTTPException(status_code=400, detail="Send {folder_root_id} or {path}.")
        except SourceError as exc:
            raise _fail(exc) from None
        return {"status": "ok", "sources": [row], "errors": [], "summary": ps.summary(project_id)}

    @app.post("/api/projects/{project_id}/sources/{ref}/rescan")
    def rescan_project_source(project_id: str, ref: str) -> dict:
        ps = _sources()
        try:
            row = ps.rescan(project_id, ref)
        except SourceError as exc:
            raise _fail(exc) from None
        return {"status": "ok", "source": row, "summary": ps.summary(project_id)}

    @app.delete("/api/projects/{project_id}/sources/{ref}")
    def remove_project_source(project_id: str, ref: str) -> dict:
        ps = _sources()
        if not ps.remove(project_id, ref):
            raise HTTPException(status_code=404, detail="Source not found.")
        return {"status": "ok", "source_ref": ref, "summary": ps.summary(project_id)}
