"""Chats: the list, search, read, rename/pin/archive/move, delete, variants, an answer's saved context, attached
files (upload, remove) and the live conversation's compact, rewind and reset. Moved out of api.create_app (#159)."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from localmesh.api import _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.api_models import (
    RemoveUploadRequest,
    SessionResetRequest,
    SessionUpdateRequest,
    UploadBinaryRequest,
    UploadDocumentRequest,
    VariantRequest,
)
from localmesh.orchestrator.artifacts import UIArtifact
from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.orchestrator.profiles import WORK_PROFILES
from localmesh.storage.db import UNSET, ProjectNotFound, VariantTooLarge, clean_title, is_interrupted
from localmesh.storage.knowledge import PROJECT_SOURCE_PREFIX


def register(app: Any, ctx: Any) -> None:
    @app.get("/api/profiles")
    def list_profiles() -> dict:
        return {"profiles": [p.model_dump() for p in WORK_PROFILES.values()]}

    @app.get("/api/sessions")
    def list_sessions(
        limit: int = 50, before: Optional[str] = None, archived: int = 0, project: Optional[str] = None
    ) -> dict:
        """One page of chats, pinned first; `next_cursor` (None on the last page) is the `before` of the next.
        `project`: a project's id for its chats only, "none" for the chats with no project (#152)."""
        if ctx.store is None:
            return {"sessions": [], "next_cursor": None}
        scope: Any = UNSET
        if project is not None and project.strip():
            wanted = project.strip()
            if wanted.lower() == "none":
                scope = None
            else:
                if ctx.store.get_project(wanted) is None:
                    raise HTTPException(status_code=404, detail="Project not found.")
                scope = wanted
        rows, cursor = ctx.store.list_sessions_page(
            max(1, min(int(limit), 200)), before=before or None, archived=bool(archived), project=scope
        )
        return {"sessions": rows, "next_cursor": cursor}

    @app.get("/api/sessions/search")
    def search_sessions(q: str = "", limit: int = 20) -> dict:
        """Full-text search over every chat's title and messages (archived included), one result per chat."""
        query = q.strip()[:200]
        if ctx.store is None or not query:
            return {"results": [], "query": query}
        return {"results": ctx.store.search_sessions(query, limit=max(1, min(int(limit), 50))), "query": query}

    @app.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, req: SessionUpdateRequest) -> dict:
        if ctx.store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        if req.title is not None and not clean_title(req.title):  # blank or only zero-width characters
            raise HTTPException(status_code=422, detail="The title cannot be empty.")
        extra: dict[str, Any] = {}
        if "model_pref" in req.model_fields_set:
            # the chat's own model: one of this node's chat models, or null / "auto" for Auto
            pref = (req.model_pref or "").strip().lower()
            if pref == "auto":
                pref = ""
            if pref and pref not in ctx._chat_model_ids():
                raise HTTPException(status_code=422, detail=f"Unknown chat model {pref!r}: choose one of "
                                    f"{sorted(ctx._chat_model_ids())} or null (Auto).")
            extra["model_pref"] = pref or None
        if "project_id" in req.model_fields_set:
            extra["project_id"] = (req.project_id or "").strip() or None  # null or "": out of any project
        try:
            row = ctx.store.update_session(session_id, title=req.title, pinned=req.pinned, archived=req.archived, **extra)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"status": "ok", "session": row}

    @app.post("/api/sessions/{session_id}/variant")
    def make_variant(session_id: str, req: VariantRequest) -> dict:
        """A variant (#152): the chat copied (up to `up_to_message_id`) into the same project, with `variant_of`
        set to the original. Deleting the original later keeps the variant."""
        st = ctx._project_store()
        try:
            row = st.create_variant(session_id, up_to_message_id=req.up_to_message_id, title=req.title)
        except VariantTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except OSError as exc:  # nothing was kept (create_variant is all or nothing); 507 only for a full disk
            import errno as _errno
            code = 507 if exc.errno in (_errno.ENOSPC, getattr(_errno, "EDQUOT", -1)) else 500
            raise HTTPException(status_code=code, detail=f"Could not copy the chat's attached files: {exc.strerror or exc}") from None
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"status": "ok", "session": row}

    @app.get("/api/sessions/{session_id}/messages/{message_id}/context")
    def get_message_context(session_id: str, message_id: int) -> dict:
        """What the model was given for one answer (#153): the `message_context` rows saved with it, in order (project
        instructions, the knowledge-base outcome, the numbered excerpts). Read as saved, never rebuilt, so it stays
        true after a restart and after the sources change. `detail` is returned parsed when it holds JSON."""
        if ctx.store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        rows = ctx.store.get_message_context(message_id, session_id)
        if rows is None:
            raise HTTPException(status_code=404, detail="Message not found.")
        out = []
        for row in rows:
            row = dict(row)
            raw = str(row.get("detail") or "")
            if raw.startswith("{"):
                try:
                    row["detail"] = json.loads(raw)
                except ValueError:
                    pass
            if row["kind"] == "kb" and row.get("cite_n") is not None:
                row["current"] = _excerpt_current(row)
            out.append(row)
        kb_row = next((r for r in out if r["kind"] == "kb" and r.get("cite_n") is None), None)
        telemetry = ctx.store.message_telemetry(message_id) or {}
        web = telemetry.get("web_search")
        return {"session_id": session_id, "message_id": message_id, "rows": out,
                "kb_status": kb_row["status"] if kb_row else None,
                "excerpts": sum(1 for r in out if r["kind"] == "kb" and r.get("cite_n") is not None),
                # None: not recorded (an answer saved before the web search was noted with it)
                "web_search": web if isinstance(web, bool) else None}

    def _excerpt_current(row: dict) -> str:
        """Whether a saved excerpt still matches its source (#153): unchanged | changed | removed | unknown. An upload
        whose bytes are gone from the index but whose name the project still holds was replaced: `changed`."""
        if ctx.kb is None:
            return "unknown"
        ref = str(row.get("ref") or "")
        try:
            current = ctx.kb.excerpt_state(ref, row.get("chunk_index"), row.get("content_hash"))
        except Exception:
            _log.warning("could not compare a saved excerpt with its source", exc_info=True)
            return "unknown"
        if current == "removed" and ctx.project_sources is not None and ref.startswith(PROJECT_SOURCE_PREFIX):
            pid = ref[len(PROJECT_SOURCE_PREFIX):].split(":", 1)[0]
            detail = row.get("detail") if isinstance(row.get("detail"), dict) else {}
            name = str((detail or {}).get("name") or "")
            try:
                if name and ctx.project_sources.has_upload_named(pid, name):
                    current = "changed"
            except Exception:
                _log.warning("could not read the project's sources", exc_info=True)
        return current

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        if ctx.store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        data = ctx.store.get_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found.")
        # A read never changes the live conversation (another device may be in the middle of it): the memory is
        # filled from the store only when it does not hold this chat yet (after a restart), and nothing in it
        # (images, documents, turns) is cleared.
        with ctx.active_runs_lock:
            run = ctx.active_runs.get(session_id, {})
            running = run.get("status") == "running"
            run_id = str(run.get("request_id") or "") if running else ""
        msgs = data["messages"]
        for m in msgs:
            # the mark of the answer being written now (not an interrupted one): the page follows the live run
            m["in_progress"] = bool(run_id) and is_interrupted(m.get("telemetry")) and \
                m["telemetry"].get("run_id") == run_id
        if not running and not ctx.memory.has_history(session_id):
            # each question with the answer right after it: a lone message (a media request whose result
            # never came, a turn of another device in between) must not shift every later pair. An answer that
            # did not complete is not context: the model never answered that question.
            for prev, cur in zip(msgs, msgs[1:]):
                if prev["role"] == "user" and cur["role"] == "assistant" and not is_interrupted(cur.get("telemetry")):
                    ctx.memory.record_turn(session_id, prev["content"], cur["content"])
        known = {name for name, _ in ctx.memory.document_names(session_id)}
        for fname, raw_content in ctx.store.load_session_files(session_id).items():
            if fname not in known:
                ctx.memory.add_document(session_id, fname, raw_content)
        data["attached_files"] = [{"name": n, "size": size} for n, size in ctx.memory.document_names(session_id)]
        data["compaction"] = ctx.memory.compaction_info(session_id)  # the context meter shows it on restore
        return data

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        ctx.memory.clear(session_id)
        if ctx.store is not None:
            ctx.store.delete_session(session_id)
        return {"status": "ok", "session_id": session_id}

    @app.post("/api/session/compact")
    def compact_session(req: SessionResetRequest) -> dict:
        res = ctx.memory.compact_session(req.session_id, keep_recent=2)
        return {"status": "ok", **res}

    @app.post("/api/upload/binary")
    def upload_binary_document(req: UploadBinaryRequest) -> dict:
        try:
            raw_bytes = base64.b64decode(req.content_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid Base64 payload.") from exc
        if len(raw_bytes) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File too large (max 8 MB).")

        lower_name = req.filename.lower()
        img_mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        img_ext = next((ext for ext in img_mime_map if lower_name.endswith(ext)), None)
        if img_ext is not None:
            data_url = f"data:{img_mime_map[img_ext]};base64,{req.content_base64}"
            ctx.memory.add_image(req.session_id, req.filename, data_url)
            artifact = UIArtifact(
                id=f"img-{uuid.uuid4().hex[:8]}",
                title=req.filename,
                kind="image",
                language=img_ext.lstrip("."),
                content=data_url,
                filename=req.filename,
            )
            return {
                "status": "ok",
                "filename": req.filename,
                "stored_name": req.filename,
                "size_bytes": len(raw_bytes),
                "ui_artifact": artifact.model_dump(),
            }
        try:
            extracted_text, kind = parse_binary_document(req.filename, raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        doc_name = req.filename if kind == "document" else (Path(req.filename).stem + ".csv")
        doc = ctx.memory.add_document(req.session_id, doc_name, extracted_text)
        if ctx.store is not None:
            try:
                ctx.store.save_session_file(req.session_id, doc_name, extracted_text)
            except Exception:
                _log.exception("could not save the uploaded document")
        artifact = UIArtifact(
            id=f"file-{uuid.uuid4().hex[:8]}",
            title=req.filename,
            kind=kind,
            language="csv" if kind == "csv" else "markdown",
            content=doc.raw_content or doc.content,
            filename=doc_name,
        )
        return {
            "status": "ok",
            "filename": req.filename,
            # the name the chat keeps it under (a workbook becomes .csv): the composer removes it by this name
            "stored_name": doc_name,
            "size_bytes": len(raw_bytes),
            "ui_artifact": artifact.model_dump(),
        }

    @app.post("/api/upload")
    def upload_document(req: UploadDocumentRequest) -> dict:
        if len(req.content) > 250_000:
            raise HTTPException(status_code=413, detail="File too large (max 250 KB of text).")
        doc = ctx.memory.add_document(req.session_id, req.filename, req.content)
        if ctx.store is not None:
            try:
                ctx.store.save_session_file(req.session_id, req.filename, req.content)
            except Exception:
                _log.exception("could not save the uploaded file")
        is_csv = req.filename.lower().endswith(".csv")
        artifact = UIArtifact(
            id=f"file-{uuid.uuid4().hex[:8]}",
            title=req.filename,
            kind="csv" if is_csv else "document",
            language="csv" if is_csv else "text",
            content=doc.raw_content or doc.content,
            filename=req.filename,
        )
        return {
            "status": "ok",
            "filename": doc.name,
            "stored_name": doc.name,
            "size_bytes": doc.size_bytes,
            "ui_artifact": artifact.model_dump(),
        }

    @app.post("/api/upload/remove")
    def remove_upload(req: RemoveUploadRequest) -> dict:
        """Take an attachment out of a chat before the next message (the × on its chip in the composer)."""
        removed = ctx.memory.remove_document(req.session_id, req.filename)
        removed = ctx.memory.remove_image(req.session_id, req.filename) or removed
        if ctx.store is not None:
            try:
                removed = ctx.store.delete_session_file(req.session_id, req.filename) or removed
            except OSError:
                _log.exception("could not remove the uploaded file")
        return {"status": "ok", "filename": req.filename, "removed": removed}

    @app.post("/api/session/rewind")
    def rewind_session(req: SessionResetRequest) -> dict:
        """Remove the last user/assistant exchange so Regenerate replaces it instead of appending."""
        with ctx.active_runs_lock:
            running = ctx.active_runs.get(req.session_id, {}).get("status") == "running"
        if running:
            raise HTTPException(status_code=409, detail="A response is still being generated for this chat.")
        # an interrupted last exchange was never model context (restoreSession, chat_stream): removing it from the
        # chat must not drop the complete turn before it from the model's memory
        interrupted = False
        if ctx.store is not None:
            try:
                interrupted = ctx.store.last_answer_interrupted(req.session_id)
            except Exception:
                interrupted = False
        if not interrupted:
            ctx.memory.drop_last_turn(req.session_id)
        removed = 0
        if ctx.store is not None:
            try:
                removed = ctx.store.remove_last_exchange(req.session_id)
            except Exception:
                removed = 0
        return {"status": "ok", "removed_messages": removed}

    @app.post("/api/session/reset")
    def reset_session(req: SessionResetRequest) -> dict:
        ctx.memory.clear(req.session_id)
        return {"status": "ok", "session_id": req.session_id}
