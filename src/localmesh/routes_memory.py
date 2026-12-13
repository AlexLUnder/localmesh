"""Personal memory (#152, step 8): list, add, edit, delete, the switch, and the answers to a proposal.

Off by default. Reading it has the chats' access (the main token or a full-scope device token); every write (the
switch included) is owner-only (D9), like export and restore. Moved out of api.create_app (#159)."""

from __future__ import annotations

from fastapi import HTTPException, Request
from localmesh.storage.memory import MEMORY_TEXT_MAX, MemoryFull, MemoryStore, clean_memory_text
from typing import Any, Optional

from localmesh.api import (  # noqa: F401  (api is loaded: create_app calls register)
    MemoryAcceptRequest, MemoryCreateRequest, MemorySettingsRequest, MemoryUpdateRequest,
)


def register(app: Any, ctx: Any) -> None:
    def _memory_store() -> MemoryStore:
        if ctx.personal_memory is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        return ctx.personal_memory

    def _memory_text(raw: str) -> str:
        text = clean_memory_text(raw)
        if not text:
            raise HTTPException(status_code=422, detail="The memory item cannot be empty.")
        if len(text) > MEMORY_TEXT_MAX:
            raise HTTPException(status_code=422, detail=f"A memory item is at most {MEMORY_TEXT_MAX} characters.")
        return text

    def _memory_payload(mem: MemoryStore) -> dict:
        return {"enabled": mem.enabled(), "items": mem.list_items(), "proposals": mem.list_proposals(),
                "text_max": MEMORY_TEXT_MAX}

    @app.get("/api/memory")
    def get_memory() -> dict:
        """The switch, every item (newest first, with its project and the chat it came from) and the proposals
        waiting for an answer. Listed even when the switch is off: the person can always read and delete."""
        if ctx.personal_memory is None:
            return {"enabled": False, "items": [], "proposals": [], "text_max": MEMORY_TEXT_MAX}
        return _memory_payload(ctx.personal_memory)

    @app.put("/api/memory/settings")
    def set_memory_settings(req: MemorySettingsRequest, request: Request) -> dict:
        ctx._require_owner(request)
        mem = _memory_store()
        mem.set_enabled(req.enabled)
        return {"status": "ok", "enabled": mem.enabled()}

    @app.post("/api/memory")
    def create_memory_item(req: MemoryCreateRequest, request: Request) -> dict:
        ctx._require_owner(request)
        mem = _memory_store()
        try:
            item = mem.add_item(_memory_text(req.text), project_id=(req.project_id or "").strip() or None)
        except LookupError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except MemoryFull as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return {"status": "ok", "item": item}

    @app.patch("/api/memory/{memory_id}")
    def update_memory_item(memory_id: str, req: MemoryUpdateRequest, request: Request) -> dict:
        ctx._require_owner(request)
        mem = _memory_store()
        extra: dict[str, Any] = {}
        if "project_id" in req.model_fields_set:
            extra["project_id"] = (req.project_id or "").strip() or None
        try:
            item = mem.update_item(memory_id, text=_memory_text(req.text) if req.text is not None else None, **extra)
        except LookupError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        if item is None:
            raise HTTPException(status_code=404, detail="Memory item not found.")
        return {"status": "ok", "item": item}

    @app.delete("/api/memory/{memory_id}")
    def delete_memory_item(memory_id: str, request: Request) -> dict:
        """Gone from the next prompt (the prompt reads the table on every turn) and from future exports."""
        ctx._require_owner(request)
        if not _memory_store().delete_item(memory_id):
            raise HTTPException(status_code=404, detail="Memory item not found.")
        return {"status": "ok"}

    @app.delete("/api/memory")
    def delete_all_memory(request: Request, confirm: str = "") -> dict:
        """Every item and every pending proposal: only with `?confirm=all` (a plain DELETE deletes nothing)."""
        ctx._require_owner(request)
        if confirm != "all":
            raise HTTPException(status_code=400, detail="Deleting the whole memory needs confirm=all.")
        return {"status": "ok", "deleted": _memory_store().delete_all()}

    @app.post("/api/memory/proposals/{proposal_id}/accept")
    def accept_memory_proposal(proposal_id: str, request: Request,
                               req: Optional[MemoryAcceptRequest] = None) -> dict:
        ctx._require_owner(request)
        try:
            item = _memory_store().accept_proposal(proposal_id, scope=req.scope if req is not None else None)
        except MemoryFull as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        if item is None:
            raise HTTPException(status_code=404, detail="Proposal not found (already answered?).")
        return {"status": "ok", "item": item}

    @app.post("/api/memory/proposals/{proposal_id}/dismiss")
    def dismiss_memory_proposal(proposal_id: str, request: Request) -> dict:
        """"No": never asked again about the same text."""
        ctx._require_owner(request)
        if not _memory_store().dismiss_proposal(proposal_id):
            raise HTTPException(status_code=404, detail="Proposal not found (already answered?).")
        return {"status": "ok"}
