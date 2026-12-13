"""Projects (#152): a named container of chats in sessions.db; list, create, read, edit, archive, delete.

Same access as the chats: the main token or a full-scope device token. Moved out of api.create_app (#159)."""

from __future__ import annotations

from typing import Any
from fastapi import HTTPException
from localmesh.storage.db import PROJECT_COLORS, PROJECT_NAME_MAX, SessionStore, clean_project_name

from localmesh.api import (  # noqa: F401  (api is loaded: create_app calls register)
    ProjectCreateRequest, ProjectUpdateRequest,
)


def register(app: Any, ctx: Any) -> None:
    def _project_name(raw: str) -> str:
        name = clean_project_name(raw)
        if not name:
            raise HTTPException(status_code=422, detail="The project name cannot be empty.")
        if len(name) > PROJECT_NAME_MAX:
            raise HTTPException(status_code=422, detail=f"The project name is longer than {PROJECT_NAME_MAX} characters.")
        return name

    def _project_color(raw: str) -> str:
        color = raw.strip().lower()
        if color not in PROJECT_COLORS:
            raise HTTPException(status_code=422, detail=f"Unknown colour {raw!r}: choose one of {list(PROJECT_COLORS)}.")
        return color

    def _project_store() -> SessionStore:
        if ctx.store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        return ctx.store

    @app.get("/api/projects")
    def list_projects(archived: int = 0, q: str = "") -> dict:
        if ctx.store is None:
            return {"projects": []}
        return {"projects": ctx.store.list_projects(archived=bool(archived), q=q[:200])}

    @app.post("/api/projects")
    def create_project(req: ProjectCreateRequest) -> dict:
        st = _project_store()
        name = _project_name(req.name)
        color = _project_color(req.color) if req.color is not None else "em"
        return {"status": "ok", "project": st.create_project(name, color=color, instructions=req.instructions or "")}

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict:
        row = _project_store().get_project(project_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        if ctx.project_sources is not None:
            row["sources"] = ctx.project_sources.summary(project_id)  # a count per state (#153)
        return {"project": row}

    @app.patch("/api/projects/{project_id}")
    def update_project(project_id: str, req: ProjectUpdateRequest) -> dict:
        st = _project_store()
        row = st.update_project(
            project_id,
            name=_project_name(req.name) if req.name is not None else None,
            color=_project_color(req.color) if req.color is not None else None,
            instructions=req.instructions,
            pinned=req.pinned,
            archived=req.archived,
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        return {"status": "ok", "project": row}

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str, chats: str = "keep") -> dict:
        """Delete a project. `chats=keep` (the default): its chats go back to no project; `chats=delete`: they
        are deleted with it."""
        if chats not in {"keep", "delete"}:
            raise HTTPException(status_code=422, detail="chats must be 'keep' or 'delete'.")
        deleted = _project_store().delete_project(project_id, delete_chats=chats == "delete")
        if deleted is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        if ctx.project_sources is not None:
            ctx.project_sources.drop_project(project_id)  # its uploads and their chunks (the rows went with the project)
        for sid in deleted:
            ctx.memory.clear(sid)
        return {"status": "ok", "project_id": project_id, "deleted_sessions": deleted}

    # what the rest of create_app and the other route modules use
    ctx._project_store = _project_store
