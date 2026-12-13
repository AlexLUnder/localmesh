"""A chat turn on this node: POST /api/run/stream (the pipeline's server-sent events), where a send would run
(/api/route/preview), and following or stopping a turn (/api/run/status, /api/run/cancel).

Moved out of api.create_app (#159); the event stream itself is iter_pipeline_sse (chat_stream.py)."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Iterator, Optional

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from localmesh.api import _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.api_models import RoutePreviewRequest, SessionResetRequest, StreamRunRequest
from localmesh.chat_stream import _format_sse, iter_pipeline_sse, resolve_explicit_roles
from localmesh.mesh.coordinator import MeshPeer
from localmesh.registry.catalog import SpecialistRole
from localmesh.storage.db import UNSET
from localmesh.storage.jobs import LoggedJob


def register(app: Any, ctx: Any) -> None:
    @app.post("/api/run/cancel")
    def cancel_run(req: SessionResetRequest) -> dict:
        with ctx.active_runs_lock:
            ev = ctx.active_cancels.get(req.session_id)
            current = (ctx.active_runs.get(req.session_id) or {}).get("request_id")
        if req.request_id and current and req.request_id != current:
            return {"status": "ok", "session_id": req.session_id, "cancelled": False}  # an older turn: already over
        if ev is not None:
            ev.set()
        return {"status": "ok", "session_id": req.session_id, "cancelled": ev is not None}

    @app.get("/api/run/status/{session_id}")
    def run_status(session_id: str) -> dict:
        with ctx.active_runs_lock:
            entry = ctx.active_runs.get(session_id)
            if entry is None:
                return {"status": "idle", "session_id": session_id}
            return {
                "session_id": entry.get("session_id", session_id),
                "request_id": entry.get("request_id", ""),
                "regenerate": bool(entry.get("regenerate")),
                "saved": entry.get("saved"),
                "save_error": entry.get("save_error", ""),
                "prompt": entry.get("prompt", ""),
                "status": entry.get("status", "idle"),
                "role": entry.get("role", ""),
                "model_id": entry.get("model_id", ""),
                "partial_text": entry.get("partial_text", ""),
                "final_answer": entry.get("final_answer", ""),
                "ui_artifacts": list(entry.get("ui_artifacts") or []),
                "telemetry": dict(entry.get("telemetry") or {}),
                "compaction": dict(entry.get("compaction") or {}),
                "compressed_context": entry.get("compressed_context", ""),
                "error": entry.get("error", ""),
                # a client back after a reload reads the saved answer's id and its sources as the done event gave them
                "message_id": entry.get("message_id"),
                "context": entry.get("context"),
                "has_context": bool(entry.get("has_context")),
            }

    _ROUTE_WHY = {
        "forced_peer": "Execution target: {peer}.",
        "auto_peer": "Auto: {peer} is the best node for this right now.",
        "local_only": "Execution target: this device only.",
        "vision_local": "Images are answered on this node (they are not sent to other nodes yet).",
        "no_better_peer": "Auto: no other node is better for this right now.",
        "no_peer": "No other node is configured.",
        "single_node": "No other node is configured.",
        "forced_failed": "The pinned node failed this step.",
        "media_local": "Images, video, music and parts are made on this node.",
        "media_worker": "Images are made by the image worker on {peer}.",
        "on_device": "Runs in this browser, on your device.",
        "media_forward": "Made on {peer} (allowed in Settings → Network and devices); the result is copied here.",
        "media_forward_limited": "Made on {peer}, an older LocalMesh: progress and Stop are limited; the result "
                                 "is copied here.",
    }

    def _peer_model_label(peer: MeshPeer, role: SpecialistRole) -> str:
        """The model a peer uses for a role: from its catalogue entry when known, else what is sent to it."""
        if peer.engine == "openai":
            return str(peer.model_map.get(role.value) or "localmesh-auto")
        entry = ctx.peer_catalogue.entry_of(peer.name) or {}
        chat = (entry.get("functions") or {}).get("chat") or {}
        for m in chat.get("models") or []:
            if role.value in (m.get("roles") or []):
                return str(m.get("name") or m.get("id") or role.value)
        return role.value

    def _media_route(kind: str) -> dict[str, Any]:
        fwd = ctx.forwarder.preview(kind)  # a rule for this kind (#151): made on the allowed GPU node, or refused
        if fwd is not None and not fwd.get("fallback"):
            return fwd
        caps = app.state.ctx.node_capabilities()  # routes_mesh sets it (GET /api/node/capabilities, cached)
        fn = (caps.get("functions") or {}).get({"image": "images", "part": "parts"}.get(kind, kind)) or {}
        out = {"where": "local", "node": ctx._node_name(), "model": fn.get("model"), "reason": "media_local",
               "function_state": fn.get("state", "off"), "missing": fn.get("missing")}
        if fwd is not None:  # "there, else here" and there cannot be used now: here, and the line says why
            out.update(reason="media_forward_fallback", fallback=True, notice=fwd.get("notice"),
                       forward_peer=fwd.get("forward_peer"), node_state=fwd.get("node_state"))
            return out
        worker = app.state.ctx.images
        if kind == "image" and worker is not None:
            # the image worker may be another computer (serve --image-worker http://gpu-box:8100): name it
            from urllib.parse import urlparse

            from localmesh.mesh.coordinator import is_same_machine

            if not is_same_machine(worker.url):
                out.update(where="worker", node=(urlparse(worker.url).hostname or "image worker")[:60],
                           reason="media_worker")
        return out

    def _route_preview(req: "RoutePreviewRequest") -> dict[str, Any]:
        """Where a send with these inputs would run (the scheduler's own decision, see CollaborationPipeline.
        preview_route). Never runs anything."""
        mesh_on = bool(ctx.mesh_coord.peers)
        pref = (req.node or ctx.mesh_coord.preferred_node or "auto").strip() or "auto"
        base: dict[str, Any] = {"mesh": mesh_on, "preferred_node": pref, "refused": False, "refusal": None,
                                "steps": [], "estimated_plan": False, "node_state": None}
        if req.mode == "on_device":
            out = {**base, "where": "device", "node": None, "model": None, "reason": "on_device"}
        elif req.mode != "chat":
            out = {**base, **_media_route(req.mode)}
        else:
            explicit_roles = resolve_explicit_roles(req.roles, req.profile)
            sid = req.session_id
            has_images = req.attachments == "images" or bool(ctx.memory.get_images(sid) if sid else [])
            routing = ctx.memory.build_routing_context(sid, req.prompt) if sid else req.prompt
            preview = ctx.state["pipeline"].preview_route(
                req.prompt, routing_prompt=routing, has_images=has_images, use_router_model=req.use_router_model,
                explicit_roles=explicit_roles, preferred=req.node)
            steps = []
            for st in preview.steps:
                if st.refusal:
                    steps.append({"role": st.role.value, "where": "refused", "node": pref, "model": None,
                                  "reason": st.reason})
                elif st.peer is not None:
                    steps.append({"role": st.role.value, "where": "peer", "node": st.peer.name,
                                  "model": _peer_model_label(st.peer, st.role), "reason": st.reason})
                else:
                    steps.append({"role": st.role.value, "where": "local", "node": ctx._node_name(),
                                  "model": st.local_model.name if st.local_model is not None else None,
                                  "reason": st.reason})
            if preview.refusal:
                out = {**base, "where": "refused", "node": pref, "model": None,
                       "reason": steps[0]["reason"] if steps else "refused", "refused": True,
                       "refusal": preview.refusal, "steps": steps}
            else:
                last = steps[-1] if steps else {"where": "local", "node": ctx._node_name(), "model": None,
                                                "reason": "single_node"}
                out = {**base, "where": last["where"], "node": last["node"], "model": last["model"],
                       "reason": last["reason"], "steps": steps, "estimated_plan": preview.estimated_plan}
                if last["where"] == "peer":
                    out["node_state"] = ctx.peer_catalogue.state_of(str(last["node"]))
        why = _ROUTE_WHY.get(out.get("reason") or "", "")
        out["message"] = out["refusal"] or out.get("notice") or why.format(peer=out.get("node") or "")
        return out

    def _forced_refusal(req: StreamRunRequest) -> Optional[str]:
        """The refusal a send gets when it is pinned to a peer that cannot be used (same text as the preview)."""
        pref = (ctx.mesh_coord.preferred_node or "auto").strip().lower()
        if pref in ("auto", "local"):
            return None
        preview = _route_preview(RoutePreviewRequest(mode="chat", profile=req.profile, roles=req.roles,
                                                     use_router_model=req.use_router_model, prompt=req.prompt[:20000],
                                                     session_id=req.session_id))
        return preview["refusal"]

    @app.post("/api/route/preview")
    def route_preview(req: RoutePreviewRequest) -> dict:
        return _route_preview(req)

    def _run_stream(req: StreamRunRequest, *, guidance: Optional[str] = None,
                    answer_filter: Optional[Callable[[str], str]] = None,
                    exclusive: bool = False, provisional: bool = False) -> tuple[Iterator[str], threading.Event]:
        """Start a chat run: its SSE events and the event that cancels it (used by the chat and the voice mode).

        `exclusive` (the chat): one generating turn per chat. A second send while one runs (another device or
        tab) gets 409 instead of overwriting the first turn's state and cancel; the other device can follow the
        running answer with /api/run/status.

        `provisional` (the voice mode's early answer at a pause): the question is not kept when the run starts, only
        with its answer once complete; a run dropped because the person went on talking leaves nothing in the chat."""
        refusal = _forced_refusal(req)
        if refusal:
            # the route preview said so with the same words: nothing is run elsewhere without saying so (D4)
            raise HTTPException(status_code=503, detail=refusal)
        ctx._ensure_external_reservation()
        cancel_ev = threading.Event()
        run_entry: Optional[dict[str, Any]] = None
        replaced: Optional[dict[str, Any]] = None
        if req.session_id:
            request_id = uuid.uuid4().hex[:16]
            run_entry = LoggedJob({  # written to the job log once registered (below)
                "id": f"chat_{request_id}",
                "session_id": req.session_id,
                "request_id": request_id,
                "regenerate": req.regenerate,
                "prompt": req.prompt,
                "status": "running",
                "role": "",
                "model_id": "",
                "partial_text": "",
                "final_answer": "",
                "ui_artifacts": [],
                "telemetry": {},
                "compaction": {},
                "compressed_context": "",
                "error": "",
                "started_at": time.time(),
            }, log=None, kind="chat")
            if req.regenerate and ctx.store is not None and not ctx.store.can_replace_last(req.session_id, req.prompt):
                raise HTTPException(status_code=409, detail="This chat changed since that answer (a newer message "
                                    "or a media result): ask again instead of regenerating.")
            with ctx.active_runs_lock:  # check and register in one step: two sends cannot both pass
                current = ctx.active_runs.get(req.session_id)
                current_cancel = ctx.active_cancels.get(req.session_id)
                # a run whose response never started (the client left before the first byte) is not a turn
                stale = (current is not None and not current.get("worker_started")
                         and time.time() - float(current.get("started_at") or 0) > 30)
                if (exclusive and current is not None and current.get("status") == "running" and not stale
                        and not (current_cancel is not None and current_cancel.is_set())):
                    raise HTTPException(status_code=409, detail="A response is already being generated in this "
                                        "chat (on another device or tab). Wait for it or stop it, then send again.")
                if req.regenerate and current is not None and current.get("status") == "running" and not stale:
                    raise HTTPException(status_code=409, detail="A response is still being generated for this chat.")
                ctx.active_cancels[req.session_id] = cancel_ev
                ctx.active_runs[req.session_id] = run_entry
                if current is not None and current is not run_entry and current.get("status") == "running":
                    replaced = current  # a stale or stopped run whose place is taken: it is over
                if len(ctx.active_runs) > 20:
                    removable = [
                        (k, v.get("started_at", 0.0))
                        for k, v in ctx.active_runs.items()
                        if k != req.session_id and v.get("status") != "running"
                    ]
                    removable.sort(key=lambda item: item[1])
                    for k, _ in removable[: len(ctx.active_runs) - 20]:
                        ctx.active_runs.pop(k, None)
            # outside the registry's lock: an answer cut by a restart shows as interrupted in Activity (the chat
            # holds the request: no Retry); a run replaced here is marked as over
            ctx.job_log.create(run_entry["id"], "chat", state="running", phase="running",
                           title=str(req.prompt or "")[:120], session_id=req.session_id,
                           created_at=run_entry["started_at"],
                           not_retryable_reason="Answers are sent again from their chat.")
            run_entry._log = ctx.job_log
            if replaced is not None:
                replaced.update(status="error", error="Replaced by a newer request in this chat.")
        with ctx.active_jobs_lock:
            ctx.state["active_jobs"] += 1

        cleaned = threading.Event()

        def _cleanup() -> None:
            if cleaned.is_set():
                return
            cleaned.set()
            with ctx.active_jobs_lock:
                ctx.state["active_jobs"] = max(0, ctx.state["active_jobs"] - 1)
            if req.session_id and ctx.active_cancels.get(req.session_id) is cancel_ev:
                ctx.active_cancels.pop(req.session_id, None)

        # re-read per run: the external server may have come back (or gone), a mesh peer may write the answers
        budget = ctx._effective_budget()
        # the chat's own model (#149): the one the request carries (null = Auto), else the one saved with the chat
        # (Regenerate, the voice mode); stored with the turn only when the request names a valid one or Auto
        if "model_pref" in req.model_fields_set:
            pref = (req.model_pref or "").strip().lower()
            pref = "" if pref == "auto" else pref
            persist = bool(req.session_id) and (not pref or pref in ctx._chat_model_ids())
        else:
            pref = (ctx.store.get_model_pref(req.session_id) or "") if ctx.store is not None and req.session_id else ""
            persist = False

        def _model_scope() -> Any:  # a _ChatModelScope (api.create_app)
            return ctx._ChatModelScope(pref or None, persist=persist, cancel=cancel_ev)

        # the chat's project, read for this turn (#152): a chat moved out stops getting the instructions on its next
        # turn, and a Regenerate gets the instructions as they are now
        project = (ctx.store.project_for_turn(req.session_id, (req.project_id or "").strip() or None)
                   if ctx.store is not None and req.session_id else None)

        def _guarded() -> Iterator[str]:
            """A run that fails before its worker starts (bad role, web search, KB) must not stay "running" and
            keep the job counter up forever (that blocked rewind and the external-model reservation)."""
            if run_entry is not None:
                run_entry["worker_started"] = True
            try:
                yield from iter_pipeline_sse(
                    ctx.state["pipeline"],
                    req,
                    memory=ctx.memory,
                    store=ctx.store,
                    kb=ctx.kb,
                    token_budget=budget.handoff_token_budget,
                    default_max_tokens=budget.max_output_tokens,
                    cancel_event=cancel_ev,
                    on_finished=_cleanup,
                    run_state=run_entry,
                    run_state_lock=ctx.active_runs_lock,
                    guidance=guidance,
                    answer_filter=answer_filter,
                    model_scope=_model_scope,
                    project=project,
                    kb_scope=(ctx.project_sources.scope(project["project_id"])
                              if project is not None and ctx.project_sources is not None else None),
                    kb_unreadable=(ctx.project_sources.unreadable(project["project_id"])
                                   if project is not None and ctx.project_sources is not None else ()),
                    personal_memory=ctx.personal_memory,
                    memory_proposals=guidance is None,  # not in voice mode: the line would be spoken
                    provisional=provisional,
                    model_pref=(pref or None) if persist else UNSET,
                )
            except Exception as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
                _log.warning("run for session %s failed before it started: %s", req.session_id, detail)
                if run_entry is not None:
                    with ctx.active_runs_lock:
                        run_entry.update(status="error", error=str(detail))
                _cleanup()
                yield _format_sse("error", {"message": str(detail)})

        return _guarded(), cancel_ev

    @app.post("/api/run/stream")
    def stream_run(req: StreamRunRequest) -> StreamingResponse:
        events, _cancel = _run_stream(req, exclusive=True)
        with ctx.active_runs_lock:
            request_id = (ctx.active_runs.get(req.session_id or "") or {}).get("request_id", "")
        return StreamingResponse(
            events,
            media_type="text/event-stream",
            headers={
                "X-Request-Id": request_id,
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # what the rest of create_app and the other route modules use
    ctx._run_stream = _run_stream
