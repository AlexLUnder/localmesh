"""A chat turn as server-sent events: the collaboration pipeline run in a worker thread, its steps and tokens streamed,
the turn saved whole (or not at all) with its context rows, and the run's state kept for a client that reconnects.
Moved out of api.py (#159); POST /api/run/stream (routes_chat.py) serves it."""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import uuid
from typing import Any, Callable, Iterator, Optional, Sequence

from fastapi import HTTPException

from localmesh.api_models import StreamRunRequest
from localmesh.chat_context import (
    knowledge_context,
    knowledge_context_event,
    knowledge_context_rows,
    project_instructions_context,
)
from localmesh.orchestrator.artifacts import extract_artifacts_from_run
from localmesh.orchestrator.handoff import StepResult
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.orchestrator.profiles import get_work_profile
from localmesh.orchestrator.web_search import web_search_context
from localmesh.registry.catalog import SpecialistRole
from localmesh.storage.db import UNSET, SessionStore
from localmesh.storage.knowledge import KnowledgeBase
from localmesh.storage.memory import MemoryStore, extract_proposal, memory_context

_log = logging.getLogger("localmesh.api")


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def resolve_explicit_roles(roles: Optional[list[str]], profile: str) -> Optional[list[SpecialistRole]]:
    """The specialists a send names (its pipeline preset), else its work mode's own, else None (the router picks).
    Shared by the chat run and the route preview."""
    if roles:
        try:
            return [SpecialistRole(r.strip().lower()) for r in roles if r.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid specialist role: {exc}") from exc
    work_profile = get_work_profile(profile)
    return list(work_profile.preferred_roles) if work_profile.preferred_roles else None


def iter_pipeline_sse(
    pipeline: CollaborationPipeline,
    req: StreamRunRequest,
    *,
    memory: Optional[ConversationMemory] = None,
    store: Optional[SessionStore] = None,
    kb: Optional[KnowledgeBase] = None,
    token_budget: int = 800,
    default_max_tokens: int = 1024,
    cancel_event: Optional[threading.Event] = None,
    on_finished: Optional[Callable[[], None]] = None,
    run_state: Optional[dict[str, Any]] = None,
    run_state_lock: Optional[threading.Lock] = None,
    guidance: Optional[str] = None,
    answer_filter: Optional[Callable[[str], str]] = None,
    model_scope: Optional[Callable[[], Any]] = None,
    project: Optional[dict] = None,
    kb_scope: Optional[set[str]] = None,
    kb_unreadable: Sequence[tuple[str, str]] = (),
    personal_memory: Optional[MemoryStore] = None,
    memory_proposals: bool = True,
    provisional: bool = False,
    model_pref: Any = UNSET,
) -> Iterator[str]:
    """Run CollaborationPipeline in a worker thread and yield SSE-formatted events.

    `model_scope` makes the chat's own model (#149) apply to this run only: a context manager entered in the worker
    thread around the pipeline, whose `result(steps)` says which model answered and whether it fell back to Auto.

    `guidance` is put before the request for the model only (e.g. the voice mode's "answer for speech"): the
    saved chat and the memory keep the person's own words. `answer_filter` cleans the answer before it is saved
    and returned (e.g. the voice mode's expression tags).

    `project` (#152): the chat's project as read for this turn; its instructions go before the work-mode guidance
    (after `guidance`) and are saved with the answer as a `message_context` row.

    `kb_scope` (#153): the KB keys of the project's readable sources. A project chat searches only those (whether or
    not the Knowledge base switch is on, and nothing when it has none); a chat with no project searches the global
    KB when `use_kb` is on, as before. `kb_unreadable`: (name, reason) of the project's unreadable sources. The KB
    part is numbered for citations and says its outcome (knowledge_context); it is saved with the answer as
    `message_context` rows, in the turn's transaction.

    `personal_memory` (#152, step 8): read only when its switch is on (off by default: then nothing is injected,
    nothing is proposed, nothing is stripped). The items this chat may see (every chat's, plus its own project's)
    go after the project instructions and before the work-mode guidance, capped, and are saved as `message_context`
    rows of kind `memory`. `memory_proposals`: the model may append a `[[ricorda: …]]` line to the answer it is
    writing anyway (no extra model call); it is stripped before the answer is saved and kept as a pending proposal
    that only the person can accept (off in voice mode, where the line would be spoken)."""
    work_profile = get_work_profile(req.profile)
    explicit_roles = resolve_explicit_roles(req.roles, req.profile)

    base_prompt = f"{work_profile.guidance}\n\n{req.prompt}" if work_profile.guidance else req.prompt
    instructions_block, instructions_row = project_instructions_context(project)
    context_rows: list[dict] = [instructions_row] if instructions_row else []
    memory_on = False
    if personal_memory is not None:
        try:
            memory_on = personal_memory.enabled()
            mem_items = personal_memory.items_for_chat((project or {}).get("project_id")) if memory_on else []
        except Exception:
            _log.warning("could not read the personal memory: the turn goes on without it", exc_info=True)
            memory_on, mem_items = False, []
        if memory_on:
            memory_block, memory_rows = memory_context(mem_items, proposals=memory_proposals)
            context_rows.extend(memory_rows)
            if memory_block:
                base_prompt = f"{memory_block}\n\n{base_prompt}"
    if instructions_block:
        base_prompt = f"{instructions_block}\n\n{base_prompt}"
    if guidance:
        base_prompt = f"{guidance}\n\n{base_prompt}"
    if req.web_search:
        # results, "no results" or "the search failed": each is said plainly, never an empty context
        base_prompt = f"{base_prompt}\n\n{web_search_context(req.prompt, max_results=5)}"
    kb_ctx = knowledge_context(kb, req.prompt, project=project, use_kb=req.use_kb, kb_scope=kb_scope,
                               kb_unreadable=kb_unreadable)
    if kb_ctx is not None:
        base_prompt = f"{base_prompt}\n\n{kb_ctx.text}"
        context_rows.extend(knowledge_context_rows(kb_ctx))
    kb_event = knowledge_context_event(kb_ctx)
    # Regenerate: the old exchange leaves the context for this run only; it comes back if the run does not finish
    dropped_turn = (memory.pop_last_turn(req.session_id, req.prompt)
                    if req.regenerate and memory is not None and req.session_id else None)
    finished = threading.Event()

    def _restore_dropped() -> None:
        """Put the old exchange back into the context before the run reports its end (a Regenerate sent right
        after must find it there)."""
        nonlocal dropped_turn
        if dropped_turn is not None and not finished.is_set() and memory is not None and req.session_id:
            memory.restore_turn(req.session_id, dropped_turn)
        dropped_turn = None
    enriched_prompt = (
        memory.build_enriched_prompt(req.session_id, base_prompt)
        if memory is not None and req.session_id
        else base_prompt
    )
    event_queue: queue.Queue[Optional[str]] = queue.Queue()

    # Integrity (zero lost turns): the question is kept from the start, with an interrupted mark the run's end
    # replaces (the answer, or why it did not complete). Regenerate keeps its old exchange until the new answer is
    # saved, so it writes nothing here. A store that fails here does not stop the turn: it is saved at its end.
    # A provisional run (the voice mode's early answer at a pause, dropped when the person goes on talking) writes
    # nothing either: it is saved only once it completes, as every turn was before. `model_pref` (UNSET: none to
    # store) is the chat's model choice, kept with a chat begin_turn creates even if this first run never completes.
    pending: Optional[dict[str, Any]] = None
    if store is not None and req.session_id and not req.regenerate and not provisional:
        run_id = str((run_state or {}).get("request_id") or uuid.uuid4().hex[:16])
        try:
            pending = store.begin_turn(req.session_id, req.prompt, run_id=run_id, title=req.prompt,
                                       profile=work_profile.id, project_id=(project or {}).get("project_id"),
                                       model_pref=model_pref)
        except Exception:
            _log.warning("could not keep the question of chat %s before its answer", req.session_id, exc_info=True)
    began = pending  # the answer is written into this mark even if a stop marked it meanwhile (same run id)
    step_text = {"index": -1, "text": ""}  # the text of the step being written (what an interrupted mark keeps)
    interrupt_lock = threading.Lock()

    def _interrupt(reason: str, error: str = "", text: Optional[str] = None) -> None:
        """Say in the chat why the answer did not complete, with what was written so far (once per run), cleaned as a
        saved answer is (voice expression tags, a memory proposal line)."""
        nonlocal pending
        with interrupt_lock:
            mark, pending = pending, None
        if mark is None or store is None:
            return
        try:
            partial = step_text["text"] if text is None else text
            if text is None and answer_filter is not None:
                partial = answer_filter(partial)
            if text is None and memory_on:
                partial, _ = extract_proposal(partial)
            store.mark_interrupted(mark, reason, partial=partial, error=error)
        except Exception:
            _log.warning("could not mark the interrupted answer of chat %s", req.session_id, exc_info=True)
    if pending is not None and run_state is not None:
        # LocalMesh stopping while the answer is written (api.py lifespan) keeps the text written so far
        run_state["interrupt_turn"] = _interrupt

    def _update_run_state(updates: dict[str, Any]) -> None:
        if run_state is None:
            return
        if run_state_lock is not None:
            with run_state_lock:
                run_state.update(updates)
        else:
            run_state.update(updates)

    def worker() -> None:
        nonlocal pending
        scope: Any = None
        try:
            def _on_start(idx: int, total: int, role: SpecialistRole, model_id: str) -> None:
                _update_run_state({"role": role.value, "model_id": model_id})
                event_queue.put(
                    _format_sse(
                        "step_start",
                        {
                            "index": idx,
                            "total": total,
                            "role": role.value,
                            "model_id": model_id,
                        },
                    )
                )

            def _on_token(idx: int, total: int, role: SpecialistRole, token: str) -> None:
                if step_text["index"] != idx:
                    step_text["index"], step_text["text"] = idx, ""
                step_text["text"] += token
                if run_state is not None:
                    if run_state_lock is not None:
                        with run_state_lock:
                            run_state["partial_text"] = run_state.get("partial_text", "") + token
                    else:
                        run_state["partial_text"] = run_state.get("partial_text", "") + token
                event_queue.put(
                    _format_sse(
                        "token",
                        {
                            "index": idx,
                            "total": total,
                            "role": role.value,
                            "text": token,
                        },
                    )
                )

            def _on_done(idx: int, total: int, step: StepResult) -> None:
                tuned = getattr(pipeline.pool.backend, "last_tuned_config", None)
                tuning_notes = list(tuned.notes) if (tuned and tuned.model_id == step.model_id) else []
                event_queue.put(
                    _format_sse(
                        "step_done",
                        {
                            "index": idx,
                            "total": total,
                            "role": step.role.value,
                            "model_id": step.model_id,
                            "compressed_summary": step.compressed_summary,
                            "swap_time_ms": step.swap_time_ms,
                            "generation_time_ms": step.generation_time_ms,
                            "tokens_per_second": step.tokens_per_second,
                            "ttft_ms": step.ttft_ms,
                            "tuning_notes": tuning_notes,
                            "notice": step.notice,
                        },
                    )
                )

            raw_files = memory.get_raw_documents(req.session_id) if memory is not None else {}
            raw_images = memory.get_images(req.session_id) if memory is not None else []
            routing_text = (
                memory.build_routing_context(req.session_id, req.prompt)
                if memory is not None and req.session_id
                else req.prompt
            )
            scope = model_scope() if model_scope is not None else None
            if scope is not None:
                scope.has_images = bool(raw_images)  # the vision step needs a model that reads them
            with scope if scope is not None else contextlib.nullcontext():
                res = pipeline.run(
                    enriched_prompt,
                    routing_prompt=routing_text,
                    attached_files=raw_files,
                    attached_images=raw_images,
                    use_router_model=req.use_router_model,
                    explicit_roles=explicit_roles,
                    token_budget=token_budget,
                    max_tokens=req.max_tokens or default_max_tokens,
                    think_mode=req.think_mode,
                    cancel_event=cancel_event,
                    on_step_start=_on_start,
                    on_step_done=_on_done,
                    on_token=_on_token,
                    on_plan=scope.planned if scope is not None else None,
                    on_last_generated=scope.drop_lease if scope is not None else None,
                )

            if cancel_event is not None and cancel_event.is_set():
                _restore_dropped()
                _interrupt("cancelled")
                _update_run_state({"status": "cancelled"})
                event_queue.put(_format_sse("cancelled", {"message": "Generation cancelled by user."}))
                return

            final_answer = answer_filter(res.final_answer) if answer_filter else res.final_answer
            proposal_text: Optional[str] = None
            if memory_on:
                # the proposal line is never shown nor saved, whatever it holds
                final_answer, proposal_text = extract_proposal(final_answer)
            if memory is not None and req.session_id:
                memory.record_turn(req.session_id, req.prompt, final_answer)
            finished.set()

            compaction = memory.compaction_info(req.session_id) if memory is not None else {
                "compacted_turns": 0,
                "compacted_summary": "",
                "context_pct": 0,
                "used_chars": 0,
                "max_chars": 0,
            }

            ui_artifacts = extract_artifacts_from_run(
                final_answer=final_answer,
                step_outputs=[s.output for s in res.steps],
                handoff_artifacts=res.handoff.artifacts,
            )
            ui_artifacts_dicts = [a.model_dump() for a in ui_artifacts]

            telemetry_payload: dict[str, Any] = {
                "plan_steps": [r.value for r in res.plan.steps],
                "total_generation_time_ms": res.total_generation_time_ms,
                "total_swap_time_ms": res.total_swap_time_ms,
                "peak_memory_gb": res.pool_stats.peak_memory_gb,
                "memory_budget_gb": res.pool_stats.memory_budget_gb,
                "swap_count": res.pool_stats.swap_count,
                "notices": [s.notice for s in res.steps if s.notice],
                # Context used (#153): whether this answer sent the question to the web search (an external service)
                "web_search": bool(req.web_search),
            }
            # the chat's own model: which one answered, and a fallback to Auto said in the answer (never silent)
            save_pref: dict[str, Any] = {}
            if scope is not None:
                model_info = scope.result(res.steps)
                if model_info.get("pref") or model_info.get("notice"):
                    telemetry_payload["model"] = model_info
                if model_info.get("notice"):
                    telemetry_payload["notices"].append(model_info["notice"])
                if scope.persist:
                    save_pref["model_pref"] = scope.pref

            # saved: True (stored), False (the store failed: the person must know the answer is not kept),
            # None (no store or no session)
            saved: Optional[bool] = None
            save_error = ""
            replaced: Optional[bool] = None
            saved_ids: dict[str, int] = {}
            if store is not None and req.session_id:
                try:
                    with interrupt_lock:
                        pending = None  # the answer takes the mark's place (or the save fails): no later mark
                    replaced = store.save_turn(
                        req.session_id,
                        req.prompt,
                        final_answer,
                        title=req.prompt,
                        profile=work_profile.id,
                        compacted_turns=compaction["compacted_turns"],
                        compacted_summary=compaction["compacted_summary"],
                        telemetry=telemetry_payload,
                        artifacts=ui_artifacts_dicts,
                        replace_last=req.regenerate,
                        project_id=(project or {}).get("project_id"),
                        context=context_rows,
                        saved_ids=saved_ids,
                        pending=began,
                        **save_pref,
                    )
                    saved = True
                    if not req.regenerate:
                        replaced = None
                except Exception as exc:
                    _log.exception("could not save the chat turn to the session store")
                    saved, save_error = False, f"{type(exc).__name__}: {exc}"[:300]
                    if began is not None:  # the question stays, said as not completed (when the store lets us)
                        with interrupt_lock:
                            pending = began
                        _interrupt("error", save_error, final_answer)
            # a memory proposal (#152): kept pending, saved as an item only if the person accepts it
            memory_proposal: Optional[dict] = None
            if proposal_text and memory_proposals and personal_memory is not None and saved is not False:
                try:
                    found = personal_memory.propose(proposal_text, project_id=(project or {}).get("project_id"),
                                                    origin=req.session_id or "")
                    if found is not None:
                        memory_proposal = {k: found.get(k) for k in ("proposal_id", "text", "project_id",
                                                                      "project_name")}
                except Exception:
                    _log.warning("could not keep a memory proposal", exc_info=True)
            # the project the chat is really in now (#152): the page's breadcrumb follows it, never the chip it sent
            chat_project: Optional[str] = None
            if saved and store is not None and req.session_id:
                try:
                    chat_project = store.session_project(req.session_id)
                except Exception:
                    _log.warning("could not read the project of chat %s", req.session_id)

            _update_run_state(
                {
                    "status": "done",
                    "final_answer": final_answer,
                    "ui_artifacts": ui_artifacts_dicts,
                    "telemetry": telemetry_payload,
                    "compaction": compaction,
                    "compressed_context": res.handoff.compressed_context,
                    "saved": saved,
                    "save_error": save_error,
                    "replaced": replaced,
                    "context": kb_event,
                    "message_id": saved_ids.get("answer_id"),
                    "memory_proposal": memory_proposal,
                    "has_context": bool(context_rows) and bool(saved_ids.get("answer_id")),
                }
            )
            event_queue.put(
                _format_sse(
                    "done",
                    {
                        "final_answer": final_answer,
                        "plan_steps": [r.value for r in res.plan.steps],
                        "rationale": res.plan.rationale,
                        "compressed_context": res.handoff.compressed_context,
                        "artifacts": res.handoff.artifacts,
                        "ui_artifacts": ui_artifacts_dicts,
                        "compaction": compaction,
                        "saved": saved,
                        "save_error": save_error,
                        "replaced": replaced,
                        "project_id": chat_project,
                        # the saved answer (its Context used: GET /api/sessions/{sid}/messages/{id}/context) and
                        # what the knowledge base gave it (#153): None when the turn did not consult it
                        "message_id": saved_ids.get("answer_id"),
                        "context": kb_event,
                        # a proposal to remember (#152): null unless memory is on and the model made a new one
                        "memory_proposal": memory_proposal,
                        # whether Context used has saved rows for this answer (instructions, sources)
                        "has_context": bool(context_rows) and bool(saved_ids.get("answer_id")),
                        "model": telemetry_payload.get("model"),
                        # the chat's model as this run read it (the web app's chip follows another device's change)
                        "model_pref": scope.pref if scope is not None else None,
                        "total_generation_time_ms": res.total_generation_time_ms,
                        "total_swap_time_ms": res.total_swap_time_ms,
                        "peak_memory_gb": res.pool_stats.peak_memory_gb,
                        "memory_budget_gb": res.pool_stats.memory_budget_gb,
                        "swap_count": res.pool_stats.swap_count,
                    },
                )
            )
        except Exception as exc:
            _restore_dropped()
            if cancel_event is not None and cancel_event.is_set():
                # Stop while the run waited (e.g. for the GPU): a cancelled run, not a failure
                _interrupt("cancelled")
                _update_run_state({"status": "cancelled"})
                event_queue.put(_format_sse("cancelled", {"message": "Generation cancelled by user."}))
                return
            _interrupt("error", str(exc))
            _update_run_state({"status": "error", "error": str(exc)})
            err: dict[str, Any] = {"message": str(exc)}
            if scope is not None and scope.failed:
                err["model"] = scope.result([])  # the fallback to Auto is said even when the answer failed
            event_queue.put(_format_sse("error", err))
        finally:
            _restore_dropped()
            if on_finished is not None:
                try:
                    on_finished()
                except Exception:
                    _log.exception("a run's on_finished callback failed")
            event_queue.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        try:
            item = event_queue.get(timeout=5.0)
        except queue.Empty:
            # Keep Tailscale Serve HTTPS proxy & mobile browsers alive during model load / long steps
            yield ": keepalive\n\n"
            continue
        if item is None:
            break
        yield item
