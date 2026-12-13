"""Direct generation for the model APIs (/v1, Ollama, voice): which local model or peer answers a request, the
llama-server payload and the call (whole or streamed), GPU turns with the other tenants, the chat's own model (#149),
and the pipeline as a chunk stream. Moved out of api.create_app (#159); the route modules use it through ctx.

Two execution modes:
  * pipeline: `localmesh-auto` (or legacy `role:<name>`) with a single user turn and no tools
              -> the multi-specialist pipeline (router, hand-off, canvas artifacts).
  * direct:   anything an IDE/agent sends (tools, multi-turn history, other model names)
              -> the full conversation, tools and streaming go straight to ONE local model
                 (the coder by default) through llama-server's OpenAI endpoint."""

from __future__ import annotations

import contextvars
import itertools
import json
import os
import platform
import queue
import re
import threading
import time
import uuid
from typing import Any, Callable, Iterator, Optional

import httpx as _httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from localmesh.api import _DIRECT_PASSTHROUGH, _NEIGHBOR_TURN_S, _REASONING_OFF, _GpuSwitchError, _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.compat import (
    AnthropicStreamTranslator,
    anthropic_error,
    anthropic_error_type,
    estimate_tokens,
    flatten_text,
    is_context_overflow,
    openai_error,
    sse,
)
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelSpec, SpecialistRole
from localmesh.runtime import gpu_governor as _gg


def register(app: Any, ctx: Any) -> None:
    _direct_role_aliases = {
        "localmesh-coder": SpecialistRole.CODER,
        "localmesh-writer": SpecialistRole.WRITER,
        "localmesh-reasoner": SpecialistRole.REASONER,
        "localmesh-vision": SpecialistRole.VISION,
    }
    # how long a model server may stay silent (prompt reading before the first token; a whole non-streamed reply):
    # slow CPU-only machines and long thinking replies need more than the default 10 minutes
    _gen_timeout = _httpx.Timeout(connect=10.0, read=float(os.environ.get("LOCALMESH_GEN_TIMEOUT", "600")),
                                  write=60.0, pool=10.0)

    class _UpstreamError(Exception):
        def __init__(self, status: int, message: str, *, err_type: str = "", extra: Optional[dict] = None) -> None:
            super().__init__(message)
            self.status = status
            self.message = message
            self.err_type = err_type
            self.extra = extra or {}

    def _named_spec(model_name: str):
        """The catalog model a client named: an id ('qwen4-35b-a3b-coder') or a base id ('qwen4-35b-a3b',
        resolved to its coder entry, else its first one). None for aliases and unknown names."""
        try:
            return ctx.registry.get(model_name)
        except KeyError:
            pass
        from localmesh.runtime.external import _base_id

        same = [m for m in ctx.registry.models if _base_id(m.id) == model_name.lower()]
        if not same:
            return None
        return next((m for m in same if m.role == SpecialistRole.CODER), same[0])

    def _gpu_turn(model_name: str, has_images: bool) -> Optional[_UpstreamError]:
        """When the external server this request needs is paused for another job's GPU turn (e.g. Qwen4
        stopped while FLUX renders): an error the client can recognise, instead of loading a local stand-in
        into a GPU that is busy anyway."""
        if not ctx.external_map:
            return None
        if ctx.gov is not None:
            outsider = ctx.gov.foreign_lock()
            if outsider:
                label = next(iter(ctx.external_map.values())).label
                who = outsider.split()[0][:40]
                return _UpstreamError(503, f"The GPU is in use by another program ({who}), so {label} is paused.",
                                      err_type="gpu_turn", extra={"holder": who, "model": label, "retry_after_s": 300})
            spec = _named_spec(model_name)
            if (spec is not None and spec.filename in ctx.alt_filenames) or (ctx.alt_default["on"] and ctx.alt_filenames and not has_images):
                return None  # the alternate model: the lease waits for the chat model to finish and swaps it in
            holder = ctx.gov.holder
            if holder in ctx.alt_tenant_of.values() and ctx.gov.holder_busy():
                # an alternate model is answering: short retry (the bridge retries by itself up to 30 s)
                label = next(iter(ctx.external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by the alternate model, so {label} is paused. Retry in about 30 s.",
                                      err_type="gpu_turn", extra={"holder": holder, "model": label, "retry_after_s": 30})
            if holder != "llm" and holder is not None and ctx.gov.holder_busy():
                # another job is working on the card: say so at once (the phone shows "GPU node busy")
                retry = 300 if holder == "video" else 90 if holder == "music" else 60
                label = next(iter(ctx.external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by {holder}, so {label} is paused. Retry in about {retry} s.",
                                      err_type="gpu_turn", extra={"holder": holder, "model": label, "retry_after_s": retry})
            try:
                # idle holder: switch now (about a minute) and serve the request, on the model it will really use
                # (an image stays on the main model even with the alternate as the node default)
                need = None
                try:
                    need = ctx._governor_gate._tenant(_resolve_direct_model(model_name, has_images)) \
                        if ctx._governor_gate is not None else None
                except Exception:
                    need = None
                ctx._governor_bring_llm(tenant=need or "llm")
            except _gg.GpuBusy as exc:
                return _UpstreamError(503, str(exc), err_type="gpu_turn", extra={"holder": ctx.gov.holder or "other", "retry_after_s": 60})
            return None
        from localmesh.runtime.external import paused_server_for_role

        named = _named_spec(model_name)
        srv = None
        if named is not None:
            cand = ctx.external_map.get(named.filename)
            srv = cand if cand is not None and cand.paused() else None
        else:
            role = SpecialistRole.VISION if has_images else _direct_role_aliases.get(model_name, SpecialistRole.CODER)
            found = paused_server_for_role(role, ctx.registry, ctx.external_map)
            srv = found[0] if found else None
        if srv is None:
            return None
        if ctx._claim_gpu_for_chat() and srv.wait_until_ready(ctx._CLAIM_WAIT_S):
            return None  # the neighbour unloaded and the model is back: serve the request
        status = ctx._gpu_status_payload() or {}
        holder = status.get("holder") if status.get("holder_kind") == "neighbor" else None
        since = status.get("since_s")
        retry = max(15, _NEIGHBOR_TURN_S - int(since)) if since is not None else 60
        who = holder or "another job"
        return _UpstreamError(
            503,
            f"The GPU is in use by {who}, so {srv.label} is paused. Retry in about {retry} s.",
            err_type="gpu_turn",
            extra={"holder": holder or "other", "model": srv.label, "retry_after_s": retry},
        )

    def _openai_upstream_response(exc: "_UpstreamError") -> JSONResponse:
        if exc.err_type == "gpu_turn":
            body = openai_error(exc.message, status=503, err_type="gpu_turn")
            body["error"].update(exc.extra)
            return JSONResponse(status_code=503, content=body,
                                headers={"Retry-After": str(exc.extra.get("retry_after_s", 60))})
        body = openai_error(exc.message, status=exc.status)
        if exc.status < 500 and is_context_overflow(exc.message):
            body["error"]["code"] = "context_length_exceeded"  # what Codex and the OpenAI SDKs look for
        return JSONResponse(status_code=exc.status if exc.status < 500 else 502, content=body)

    def _explain_upstream(status: int, detail: str) -> str:
        if is_context_overflow(detail):
            return (
                f"{detail} — the conversation does not fit the loaded context window. In LocalMesh open "
                "System & Models -> Context and pick Extended (64K); agents like Claude Code need >= 32K."
            )
        return detail or f"llama-server HTTP {status}"

    def _wants_pipeline(model_name: str, roles: list[str], has_tools: bool, needs_direct: bool = False) -> bool:
        """The multi-step pipeline only for a plain one-turn question to localmesh-auto. A request with a system
        prompt, images, a JSON format, sampling, stop words or a reasoning switch wants one model to follow it
        exactly (the pipeline would drop them), so it goes the direct way."""
        if has_tools:
            return False
        if model_name.startswith("role:"):
            return True  # legacy single-specialist path (used by mesh delegation)
        if model_name != "localmesh-auto" or needs_direct:
            return False
        turns = [r for r in roles if r not in {"system", "developer"}]
        return turns == ["user"]

    def _alt_spec():
        """The alternate model of the variant setting: the first one configured."""
        first = next((f for f, t in ctx.alt_tenant_of.items() if t == "llm-alt"), None)
        return next((m for m in ctx.registry.models if m.filename == first), None) if first else \
            next((m for m in ctx.registry.models if m.filename in ctx.alt_filenames), None)

    def _variant_for(spec, has_images: bool):
        """The alternate chat model in place of the main one, when the owner switched to it (it has no vision).
        Inside a chat run with its own model (#149) that one decides instead, for that run only."""
        scope = _chat_scope.get()
        if scope is not None and spec is not None:
            chosen = scope.substitute(spec, has_images)
            if chosen is not None:
                return chosen
        return _node_default_for(spec, has_images)

    def _node_default_for(spec: Optional[ModelSpec], has_images: bool) -> Optional[ModelSpec]:
        """The node default: what IDEs, the API and every chat on Auto get."""
        if ctx.alt_default["on"] and not has_images and spec is not None and spec.filename in ctx.external_map \
                and spec.filename not in ctx.alt_filenames:
            alt = _alt_spec()
            if alt is not None:
                return alt
        return spec

    def _variant_payload() -> dict:
        alt = _alt_spec() if ctx.alt_filenames else None
        return {"available": alt is not None, "default": "alt" if ctx.alt_default["on"] and alt is not None else "main",
                "alt_model": alt.id if alt is not None else None}

    # ---- the chat's own model (#149): per chat, per request, never the node default ------------------------
    #: the run's _ChatModelScope, set in the chat's worker thread only (IDE and API requests never see one)
    _chat_scope: contextvars.ContextVar[Optional["_ChatModelScope"]] = contextvars.ContextVar("lm_chat_model",
                                                                                              default=None)

    def _spec_of_file(filename: str) -> Optional[ModelSpec]:
        """The catalog entry for a weights file: its coder entry (the chat's), else the first one."""
        same = [m for m in ctx.registry.models if m.filename == filename]
        return next((m for m in same if m.role == SpecialistRole.CODER), same[0] if same else None)

    def _main_chat_spec() -> Optional[ModelSpec]:
        """The node's main chat model: the external server's (the "llm" GPU tenant), else the best local one."""
        main_file = next((f for f in ctx.external_map if f not in ctx.alt_filenames), None)
        if main_file is not None:
            return _spec_of_file(main_file)
        try:
            return ctx.registry.select_best_model(SpecialistRole.CODER, ctx.state["profile"], prefer_available=True)
        except Exception:
            return None

    def _short_model_name(spec: ModelSpec) -> str:
        return re.sub(r"\s*\((coder|writer|reasoner|vision|router)\)\s*$", "", spec.name, flags=re.I).strip() or spec.id

    def _chat_models() -> list[dict[str, Any]]:
        """Every chat model a chat may choose on this node, main first, then each alternate (llm-alt, llm-alt-2,
        ...). "default" marks the node default (Settings: also used by IDEs and the API)."""
        from localmesh.runtime.external import _base_id

        node = (platform.node() or "").split(".")[0][:40] or "this node"
        out: list[dict[str, Any]] = []
        main = _main_chat_spec()
        alt_on = bool(ctx.alt_default["on"] and ctx.alt_filenames)
        first_alt = _alt_spec() if ctx.alt_filenames else None
        if main is not None:
            out.append({"id": _base_id(main.id), "name": _short_model_name(main), "node": node,
                        "tenant": "llm" if ctx.gov is not None else None, "filename": main.filename,
                        "vision": bool(main.mmproj_filename), "default": not alt_on})
        tenants = sorted({f: ctx.alt_tenant_of.get(f, "llm-alt") for f in ctx.alt_filenames}.items(),
                         key=lambda ft: (len(ft[1]), ft[1]))
        for fname, tname in tenants:
            spec = _spec_of_file(fname)
            if spec is None:
                continue
            out.append({"id": _base_id(spec.id), "name": _short_model_name(spec), "node": node, "tenant": tname,
                        "filename": fname, "vision": bool(spec.mmproj_filename),
                        "default": bool(alt_on and first_alt is not None and first_alt.filename == fname)})
        return out

    def _chat_model_ids() -> set[str]:
        return {m["id"] for m in _chat_models()}

    #: a chat model that could not be loaded, by weights file: (when, why). For a few minutes chats that chose it go
    #: straight to Auto (with the notice) instead of stopping the main model again on every message.
    _load_failures: dict[str, tuple[float, str]] = {}
    _LOAD_COOLDOWN_S = float(os.environ.get("LOCALMESH_CHAT_MODEL_COOLDOWN_S", "300"))

    class _ChatModelScope:
        """One chat run, with the chat's own model or on Auto (pref None). Every text generation of the run (each
        step of the pipeline, not the small router model) goes to the chosen one. On a GPU node the run takes that
        model's governor tenant once, before its first step, and keeps the lease until the run ends: one switch per
        message. A step's own acquire of that tenant is then a counted no-op; the lease is never held while waiting
        for another tenant, and it is not taken at all when the chat has images the chosen model cannot read (the
        vision step runs on the main model). Every wait honours Stop and a time limit. If the model is gone or
        cannot be started, the run falls back to Auto and says so in the answer: never silently."""

        def __init__(self, pref: Optional[str], *, persist: bool = False,
                     cancel: Optional[threading.Event] = None) -> None:
            self.pref = pref or None
            self.persist = persist
            self.cancel = cancel
            self.has_images = False
            self.vision_planned = True  # until the plan is known, assume the worst
            self.entry: Optional[dict[str, Any]] = None
            self.spec: Optional[ModelSpec] = None
            self.failed = ""
            self.used = False
            self.holding = False
            self.nested = 0
            self.notes: list[str] = []
            self._token: Optional[contextvars.Token] = None
            if self.pref:
                self.entry = next((m for m in _chat_models() if m["id"] == self.pref), None)
                self.spec = _spec_of_file(self.entry["filename"]) if self.entry else None
                if self.spec is None:
                    self.failed = (f"The model chosen for this chat ({self.pref}) is not available on this node "
                                   "any more: answered with Auto.")
                elif ctx.gov is not None and self.tenant and self.tenant not in ctx.gov.tenants:
                    self.failed = (f"The model chosen for this chat ({self._label()}) is not configured on "
                                   "this node's GPU: answered with Auto.")
                else:
                    failed_at = _load_failures.get(self.spec.filename)
                    if failed_at is not None and time.time() - failed_at[0] < _LOAD_COOLDOWN_S:
                        self.failed = (f"The model chosen for this chat ({self._label()}) could not be loaded "
                                       f"({failed_at[1]}): answered with Auto.")

        @property
        def tenant(self) -> Optional[str]:
            return (self.entry or {}).get("tenant")

        @property
        def active(self) -> bool:
            return bool(self.pref and not self.failed and self.spec is not None)

        @property
        def lease_ok(self) -> bool:
            """The run may keep the chosen tenant: not when a step needs another one (images it cannot read)."""
            return bool(self.active and self.spec is not None and not (self.has_images and not self.spec.mmproj_filename
                                                                        and self.vision_planned))

        def planned(self, plan: Any) -> None:
            """The run's steps are known. A vision step on images the chosen model cannot read: the whole message
            goes to Auto (one model, one GPU turn) instead of switching back and forth inside it; said in the answer."""
            self.vision_planned = SpecialistRole.VISION in list(getattr(plan, "steps", []) or [])
            if self.active and self.spec is not None and self.has_images and self.vision_planned \
                    and not self.spec.mmproj_filename:
                self.failed = (f"{self._label()} cannot read images: this answer came from the node's default "
                               "model (Auto).")

        def __enter__(self) -> "_ChatModelScope":
            self._token = _chat_scope.set(self)
            return self

        def __exit__(self, *exc: Any) -> None:
            self.drop_lease()
            if self._token is not None:
                _chat_scope.reset(self._token)
                self._token = None

        def drop_lease(self) -> None:
            if self.holding and ctx.gov is not None and self.tenant:
                self.holding = False
                self.nested = 0
                ctx.gov.release(self.tenant)

        def _label(self) -> str:
            return self.entry["name"] if self.entry else str(self.pref)

        def hold(self, notify: Optional[Callable[[str], None]] = None) -> bool:
            """Take the chosen model's GPU tenant for the rest of the run (once). False when it could not be had
            (the run then goes on with Auto, said in the answer)."""
            if not self.lease_ok or ctx.gov is None or not self.tenant:
                return False
            if self.holding:
                return True
            try:
                ctx._governor_acquire(self.tenant, self.cancel, notify)
            except _gg.GpuBusy:
                raise  # Stop or the time limit: the run ends with that, it does not quietly change model
            except Exception as exc:
                self._switch_failed(exc)
                return False
            assert self.spec is not None
            _load_failures.pop(self.spec.filename, None)
            self.holding = True
            return True

        def _pick(self, spec: ModelSpec, has_images: bool, mark: bool) -> Optional[ModelSpec]:
            if not self.active or self.spec is None:
                return None
            if spec.role == SpecialistRole.ROUTER:
                return spec  # the small router model only picks the steps: never swapped (nor a GPU switch)
            if spec.filename == self.spec.filename:
                self.used = self.used or mark
                return spec  # already the chosen weights (keeps the step's own role entry)
            if has_images and not self.spec.mmproj_filename:
                note = f"{self._label()} cannot read images: this step used the node's default model."
                if mark and note not in self.notes:
                    self.notes.append(note)
                return None
            self.used = self.used or mark
            return self.spec

        def substitute(self, spec: ModelSpec, has_images: bool) -> Optional[ModelSpec]:
            """The model that answers for `spec` in this run; None leaves it to the node default (Auto)."""
            return self._pick(spec, has_images, True)

        def peek(self, spec: ModelSpec, has_images: bool) -> Optional[ModelSpec]:
            """The same choice, without counting it (to bring the right tenant before a step)."""
            return self._pick(spec, has_images, False)

        def _switch_failed(self, exc: BaseException) -> None:
            """The switch to the chosen model failed. Its own start or load failing puts it in the cool-down (and
            names it); the previous holder failing to stop says what happened without blaming the chosen model."""
            reason = str(exc).strip().splitlines()[0][:160] if str(exc).strip() else type(exc).__name__
            own = not isinstance(exc, _GpuSwitchError) and not (
                isinstance(exc, _gg.TenantStartError) and exc.tenant != self.tenant)
            if own and self.spec is not None:  # its server did not start, or its weights did not load
                _load_failures[self.spec.filename] = (time.time(), reason)
                self.failed = (f"The model chosen for this chat ({self._label()}) could not be loaded ({reason}): "
                               "answered with Auto.")
                _log.warning("chat model %s could not start, Auto for %.0f s: %s", self.pref, _LOAD_COOLDOWN_S, reason)
            else:
                self.failed = f"The GPU could not switch models ({reason}): answered with Auto."
                _log.warning("switch to chat model %s failed (not its own start): %s", self.pref, reason)

        def load_failed(self, model: ModelSpec, exc: BaseException) -> bool:
            """The chosen model could not be brought up at a step: Auto from here on, said in the answer. A Stop or
            the time limit is not a load failure: it ends the run."""
            if not self.active or self.spec is None or model.filename != self.spec.filename:
                return False
            if isinstance(exc, _gg.GpuBusy):
                return False
            self._switch_failed(exc)
            return True

        def result(self, steps: list) -> dict[str, Any]:
            used_ids = list(dict.fromkeys(str(getattr(st, "model_id", "") or "") for st in steps if getattr(st, "model_id", "")))
            notice = self.failed
            if self.pref and not self.failed and not self.used:
                peers = [m for m in used_ids if "/" in m]
                if peers:
                    notice = (f"The model chosen for this chat ({self._label()}) did not answer this request: it ran "
                              f"on a mesh peer ({', '.join(peers)}).")
                elif steps:
                    notice = (f"The model chosen for this chat ({self._label()}) did not answer this request: "
                              f"it was answered by {', '.join(used_ids) or 'another model'} (Auto).")
            if not notice and self.notes:
                notice = " ".join(self.notes)
            return {"pref": self.pref, "name": self._label() if self.pref else None,
                    "node": (self.entry or {}).get("node"), "used": used_ids,
                    "fallback": bool(self.pref and (self.failed or not self.used)), "notice": notice}

    def _chat_target_tenant(role: Optional[SpecialistRole] = None) -> str:
        """The chat-slot tenant the next step will run on: the one of the model the pipeline will pick for `role`
        as the run's scope (or the node default) substitutes it, images included; without a role, the chat's own
        model, else the node default."""
        scope = _chat_scope.get()
        if role is not None and ctx._governor_gate is not None:
            step_images = bool(scope is not None and scope.has_images and role == SpecialistRole.VISION)
            try:
                spec = ctx.registry.select_best_model(role, ctx.state["profile"], prefer_available=True)
            except Exception:
                spec = None
            if spec is not None:
                chosen = scope.peek(spec, step_images) if scope is not None else None
                tenant = ctx._governor_gate._tenant(chosen if chosen is not None else _node_default_for(spec, step_images))
                if tenant is not None:
                    return tenant
        if scope is not None and scope.active and scope.tenant:
            return scope.tenant
        if ctx.alt_default["on"] and ctx.alt_filenames:
            alt = _alt_spec()
            if alt is not None:
                return ctx.alt_tenant_of.get(alt.filename, "llm-alt")
        return "llm"

    def _chat_substitute_failed(model: ModelSpec, exc: BaseException) -> bool:
        scope = _chat_scope.get()
        return scope.load_failed(model, exc) if scope is not None else False

    def _resolve_direct_model(model_name: str, has_images: bool):
        return _variant_for(_resolve_direct_model_main(model_name, has_images), has_images)

    def _resolve_direct_model_main(model_name: str, has_images: bool):
        cur_profile = ctx.state["profile"]
        spec = _named_spec(model_name)
        if spec is not None and has_images and not spec.mmproj_filename:
            # images for a named model: its own vision entry when that one can run (e.g. Qwen4 with its projector)
            avail = ctx.registry.availability
            twin = next((m for m in ctx.registry.models if m.filename == spec.filename and m.role == SpecialistRole.VISION
                         and (avail is None or avail(m))), None)
            if twin is not None:
                return twin
        if spec is None:
            role = _direct_role_aliases.get(model_name)
            if role is None:
                role = SpecialistRole.VISION if has_images else SpecialistRole.CODER
            spec = ctx.registry.select_best_model(role, cur_profile, prefer_available=True)
        if has_images and not spec.mmproj_filename:
            spec = ctx.registry.select_best_model(SpecialistRole.VISION, cur_profile, prefer_available=True)
        return spec

    def _has_images(messages: list[dict[str, Any]]) -> bool:
        for m in messages:
            content = m.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") in {"image_url", "input_image"} for part in content
            ):
                return True
        return False

    _MEMORY_FIELDS = ("max_history_chars", "max_doc_chars", "max_turns", "handoff_token_budget", "max_output_tokens")

    def _local_budget():
        return ctx._context_budget_for(ctx.state["profile"], ctx.state["context_preset"]) if ctx.external_map else ctx.state["context_budget"]

    def _effective_budget():
        """This node's budget, raised to the one of the stronger mesh peer that will write the answers (a small
        node in front of gpu-node remembered only ~1.6K tokens of chat). Applied to the conversation memory."""
        budget = _local_budget()
        pref = ctx.mesh_coord.preferred_node.lower()
        if pref != "local":
            local_tier = int(ctx.state["profile"].tier)
            for peer in list(ctx.mesh_coord.peers):
                if not peer.enabled or (pref != "auto" and peer.name.lower() != pref):
                    continue
                try:
                    h = ctx.mesh_coord.cached_health(peer)
                except Exception:
                    continue
                tier = h.tier_level if h.tier_level is not None else peer.tier
                if not h.online or not h.context or (pref == "auto" and tier <= local_tier):
                    continue
                # the reply length is the pipeline's business per step (a local fallback must not be asked for 32K)
                budget = budget.model_copy(update={
                    k: max(getattr(budget, k), int(h.context.get(k) or 0)) for k in _MEMORY_FIELDS
                    if k != "max_output_tokens"})
        ctx.memory.apply_budget(max_turns=budget.max_turns, max_history_chars=budget.max_history_chars,
                            max_doc_chars=budget.max_doc_chars)
        return budget

    def _default_max_output() -> int:
        budget = ctx._context_budget_for(ctx.state["profile"], ctx.state["context_preset"]) if ctx.external_map else ctx.state["context_budget"]
        return int(budget.max_output_tokens)

    def _build_direct_payload(
        model_spec,
        messages: list[dict[str, Any]],
        *,
        max_tokens: Optional[int],
        temperature: Optional[float],
        tools: Optional[list[dict[str, Any]]],
        tool_choice: Any,
        stop: Any,
        thinking: bool,
        extra: Optional[dict[str, Any]] = None,
        default_system: bool = True,
        default_temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = []
        for m in messages:
            mm = {k: v for k, v in m.items() if v is not None or k == "content"}
            if mm.get("role") == "developer":
                mm["role"] = "system"
            msgs.append(mm)
        if default_system and not tools and not any(m.get("role") == "system" for m in msgs) and model_spec.system_prompt:
            # the role's prompt only for LocalMesh's own aliases without tools: with a named model or tools the
            # client owns the behaviour (Qwen4 with the coder prompt skipped tool calls 2 times in 6, 2026-12-05)
            msgs.insert(0, {"role": "system", "content": model_spec.system_prompt})
        if sum(1 for m in msgs if m.get("role") == "system") > 1 or any(
                m.get("role") == "system" for m in msgs[1:]):
            # one leading system message: Codex sends instructions plus developer items, and Qwen-style templates
            # reject a system message that is not the first one
            sys_text = "\n\n".join(flatten_text(m.get("content")) for m in msgs if m.get("role") == "system")
            msgs = [{"role": "system", "content": sys_text}] + [m for m in msgs if m.get("role") != "system"]
        payload: dict[str, Any] = {
            "model": model_spec.id,
            "messages": msgs,
            # no limit from the client (Codex, the OpenAI SDKs): the reply budget of the context window, not a fixed
            # 4096 that a thinking model can spend before it starts answering
            "max_tokens": int(max_tokens or _default_max_output()),
            # Qwen-style templates: no hidden <think> phase unless the client asked for reasoning
            "chat_template_kwargs": {**((extra or {}).get("chat_template_kwargs") or {}), "enable_thinking": bool(thinking)},
        }
        effort = (extra or {}).get("reasoning_effort")
        if thinking and effort is not None and str(effort).strip().lower() not in _REASONING_OFF:
            # Qwen-style templates accept only low / high / xhigh and answer 400 to OpenAI's usual "medium"
            # (seen with pi and the OpenAI SDKs): map the common levels onto those three
            e = str(effort).strip().lower()
            payload["reasoning_effort"] = {"minimal": "low", "low": "low", "medium": "high", "high": "high",
                                           "xhigh": "xhigh", "max": "xhigh"}.get(e, effort)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            # agents expect several tool calls in one turn (the OpenAI default); llama-server defaults to one
            payload["parallel_tool_calls"] = True
        if stop:
            payload["stop"] = stop
        # client-requested structured output and sampling, forwarded as-is to llama-server
        for key in _DIRECT_PASSTHROUGH:
            if extra and extra.get(key) is not None:
                payload[key] = extra[key]
        # the model's own recommended sampling fills what the client left unset: the thinking profile while it
        # thinks (Qwen4: 1.0 / top_p 0.95; with the non-thinking 0.2 / 0.8 it reasoned in circles), else the
        # non-thinking one and LocalMesh's low default temperature
        profile = (model_spec.sampling_thinking or model_spec.sampling) if thinking else model_spec.sampling
        for key, value in profile.items():
            payload.setdefault(key, int(value) if key == "top_k" else value)
        if "temperature" not in payload and default_temperature is not None and not thinking:
            payload["temperature"] = float(default_temperature)
        return payload

    def _mock_direct_text(model_spec, payload: dict[str, Any]) -> tuple[str, int]:
        if "prompt" in payload:  # /v1/completions
            gen = ctx.state["pool"].backend.generate(model_spec, "", str(payload["prompt"]), max_tokens=int(payload.get("max_tokens") or 512))
            return gen.content, gen.completion_tokens
        msgs = payload["messages"]
        system = "\n".join(flatten_text(m.get("content")) for m in msgs if m.get("role") == "system")
        last_user = next((flatten_text(m.get("content")) for m in reversed(msgs) if m.get("role") == "user"), "")
        gen = ctx.state["pool"].backend.generate(
            model_spec, system, last_user, max_tokens=int(payload.get("max_tokens") or 512)
        )
        return gen.content, gen.completion_tokens

    def _record_direct(model_spec, t0: float, *, usage: Optional[dict] = None, timings: Optional[dict] = None,
                       ttft_ms: float = 0.0, load_ms: float = 0.0, error: str = "") -> None:
        """Log a direct /v1 call (client-supplied messages, bypasses pool.generate) in the metrics store."""
        if ctx._record_metric is None:
            return
        usage, timings = usage or {}, timings or {}
        total_ms = (time.perf_counter() - t0) * 1000
        n_out = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        tps = float(timings.get("predicted_per_second") or 0.0)
        if not tps and n_out and total_ms > ttft_ms:
            tps = n_out / max(0.001, (total_ms - ttft_ms) / 1000)
        external = bool(getattr(ctx.state["pool"].backend, "serves_externally", lambda m: False)(model_spec))
        ctx._record_metric(
            model_id=model_spec.id, role=model_spec.role.value, source="external" if external else "local",
            prompt_tokens=int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0), completion_tokens=n_out,
            ttft_ms=ttft_ms or float(timings.get("prompt_ms") or 0.0), total_ms=total_ms,
            tokens_per_second=round(tps, 2), load_ms=load_ms, ok=not error, error=error,
        )

    def _raise_if_paused(model_spec) -> None:
        """The external server went away because a GPU turn started: say so rather than reloading."""
        srv = ctx.external_map.get(model_spec.filename) if ctx.external_map else None
        if srv is None:
            return
        srv.healthy(fresh=True)  # the cached "healthy" predates the failure
        if srv.paused():
            err = _gpu_turn(model_spec.id, bool(model_spec.mmproj_filename))
            if err is not None:
                raise err

    def _payload_input(payload: dict[str, Any]) -> str:
        return json.dumps(payload["messages"]) if "messages" in payload else str(payload.get("prompt") or "")

    def _direct_completion(model_spec, payload: dict[str, Any], endpoint: str = "chat/completions") -> dict[str, Any]:
        """Non-streaming OpenAI chat (or text) completion against the local server hosting `model_spec`."""
        pool = ctx.state["pool"]
        with ctx.active_jobs_lock:
            ctx.state["active_jobs"] += 1
        t0 = time.perf_counter()
        try:
            with pool.lease(model_spec) as load_ms:
                base = pool.backend.openai_base_url(model_spec.id)
                if base is None:
                    text, n_out = _mock_direct_text(model_spec, payload)
                    n_in = estimate_tokens(_payload_input(payload))
                    _record_direct(model_spec, t0, usage={"prompt_tokens": n_in, "completion_tokens": n_out}, load_ms=load_ms)
                    if endpoint == "completions":
                        return {
                            "id": f"cmpl-{uuid.uuid4().hex[:12]}", "object": "text_completion", "created": int(time.time()),
                            "model": model_spec.id, "choices": [{"index": 0, "text": text, "finish_reason": "stop", "logprobs": None}],
                            "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                        }
                    return {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_spec.id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                    }
                body = {**payload, "stream": False}
                with pool.slot(model_spec):  # FIFO with chat runs when the server's slots are all busy
                    try:
                        resp = _httpx.post(f"{base}/{endpoint}", json=body, timeout=_gen_timeout)
                    except _httpx.ConnectError:
                        _raise_if_paused(model_spec)
                        pool.reload(model_spec)  # server died (sleep/OOM): reload once
                        base = pool.backend.openai_base_url(model_spec.id)
                        resp = _httpx.post(f"{base}/{endpoint}", json=body, timeout=_gen_timeout)
                if resp.status_code >= 400:
                    detail = _explain_upstream(resp.status_code, _upstream_detail(resp.text))
                    _record_direct(model_spec, t0, load_ms=load_ms, error=f"HTTP {resp.status_code}: {detail}")
                    raise _UpstreamError(resp.status_code, detail)
                data = resp.json()
                _record_direct(model_spec, t0, usage=data.get("usage"), timings=data.get("timings"), load_ms=load_ms)
                return data
        finally:
            with ctx.active_jobs_lock:
                ctx.state["active_jobs"] = max(0, ctx.state["active_jobs"] - 1)

    def _upstream_detail(text: str) -> str:
        try:
            data = json.loads(text)
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            return str(err or data.get("detail") or text)[:600]
        except Exception:
            return (text or "")[:600]

    _OPENED = object()

    def _direct_stream(model_spec, payload: dict[str, Any], endpoint: str = "chat/completions") -> Iterator[Any]:
        """Yield `_OPENED` once the upstream accepted the request, then OpenAI chunk dicts.

        Holds a pool lease for the whole stream; closing the generator (client disconnect) closes the
        upstream connection, which makes llama-server stop generating.
        """
        pool = ctx.state["pool"]
        with ctx.active_jobs_lock:
            ctx.state["active_jobs"] += 1
        t0 = time.perf_counter()
        seen: dict[str, Any] = {"usage": None, "timings": None, "ttft_ms": 0.0, "error": "", "load_ms": 0.0, "opened": False}
        try:
            with pool.lease(model_spec) as load_ms:
                seen["load_ms"] = load_ms
                base = pool.backend.openai_base_url(model_spec.id)
                if base is None:
                    seen["opened"] = True
                    yield _OPENED
                    text, n_out = _mock_direct_text(model_spec, payload)
                    seen["usage"] = {"prompt_tokens": estimate_tokens(_payload_input(payload)), "completion_tokens": n_out}
                    for i, word in enumerate(text.split(" ")):
                        piece = word if i == 0 else " " + word
                        if endpoint == "completions":
                            yield {"choices": [{"index": 0, "text": piece, "finish_reason": None}]}
                        else:
                            yield {"choices": [{"index": 0, "delta": {"content": piece}}]}
                    end = {"index": 0, "finish_reason": "stop", **({"text": ""} if endpoint == "completions" else {"delta": {}})}
                    yield {"choices": [end], "usage": dict(seen["usage"])}
                    return
                body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
                seen["slot"] = pool.slot(model_spec)  # FIFO with chat runs when the server's slots are all busy
                seen["slot"].__enter__()
                for attempt in (0, 1):
                    try:
                        with _httpx.Client(timeout=_gen_timeout) as client:
                            with client.stream("POST", f"{base}/{endpoint}", json=body) as resp:
                                if resp.status_code >= 400:
                                    raw = resp.read().decode("utf-8", errors="replace")
                                    detail = _explain_upstream(resp.status_code, _upstream_detail(raw))
                                    seen["error"] = f"HTTP {resp.status_code}: {detail}"
                                    raise _UpstreamError(resp.status_code, detail)
                                seen["opened"] = True
                                yield _OPENED
                                for line in resp.iter_lines():
                                    if not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if data_str == "[DONE]":
                                        return
                                    try:
                                        chunk = json.loads(data_str)
                                    except json.JSONDecodeError:
                                        continue
                                    if isinstance(chunk, dict) and chunk.get("error"):
                                        err = chunk["error"]
                                        msg = err.get("message") if isinstance(err, dict) else str(err)
                                        seen["error"] = str(msg)
                                        raise _UpstreamError(500, _explain_upstream(500, str(msg)))
                                    if isinstance(chunk, dict):
                                        if chunk.get("usage"):
                                            seen["usage"] = chunk["usage"]
                                        if chunk.get("timings"):
                                            seen["timings"] = chunk["timings"]
                                        if not seen["ttft_ms"] and chunk.get("choices"):
                                            seen["ttft_ms"] = (time.perf_counter() - t0) * 1000
                                    yield chunk
                                return
                    except _httpx.ConnectError:
                        if attempt:
                            raise
                        _raise_if_paused(model_spec)
                        pool.reload(model_spec)
                        base = pool.backend.openai_base_url(model_spec.id)
        finally:
            if seen.get("slot") is not None:
                seen["slot"].__exit__(None, None, None)
            if seen["opened"] or seen["error"]:
                _record_direct(model_spec, t0, usage=seen["usage"], timings=seen["timings"], ttft_ms=seen["ttft_ms"],
                               load_ms=seen["load_ms"], error=seen["error"])
            with ctx.active_jobs_lock:
                ctx.state["active_jobs"] = max(0, ctx.state["active_jobs"] - 1)

    def _open_stream(gen: Iterator[Any]) -> Iterator[Any]:
        """Run the stream up to the upstream's HTTP status so errors become proper HTTP errors."""
        first = next(gen)
        if first is not _OPENED:
            return itertools.chain([first], gen)
        return gen

    def _pipeline_run(
        prompt: str,
        *,
        routing_prompt: Optional[str],
        model_name: str,
        max_tokens: int,
        on_token=None,
        cancel_event: Optional[threading.Event] = None,
    ):
        ctx._ensure_external_reservation()
        explicit_roles: Optional[list[SpecialistRole]] = None
        if model_name.startswith("role:"):
            role_name = model_name.split(":", 1)[1].strip().lower()
            try:
                explicit_roles = [SpecialistRole(role_name)]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Unknown specialist role '{role_name}'.") from exc
            if explicit_roles == [SpecialistRole.EMBEDDER]:
                raise HTTPException(status_code=400, detail="The embedder does not chat: use /v1/embeddings.")
        # Single-role remote delegation runs locally on this node (no recursive re-delegation)
        active_pipeline = (
            CollaborationPipeline(ctx.registry, ctx.state["profile"], ctx.state["pool"], mesh=None,
                                  external_waiter=ctx._wait_for_external, html_smoke_test=ctx._html_smoke,
                                  metrics_hook=ctx._record_metric)
            if explicit_roles is not None
            else ctx.state["pipeline"]
        )
        with ctx.active_jobs_lock:
            ctx.state["active_jobs"] += 1
        try:
            return active_pipeline.run(
                prompt,
                routing_prompt=routing_prompt,
                explicit_roles=explicit_roles,
                max_tokens=max_tokens,
                on_token=on_token,
                cancel_event=cancel_event,
                # Delegated/IDE prompts arrive pre-built: use this node's full hand-off budget instead of
                # the 600-token default that used to truncate the instructions a peer was sent.
                token_budget=_effective_budget().handoff_token_budget,
            )
        finally:
            with ctx.active_jobs_lock:
                ctx.state["active_jobs"] = max(0, ctx.state["active_jobs"] - 1)

    def _pipeline_stream_chunks(prompt: str, *, routing_prompt: Optional[str], model_name: str, max_tokens: int) -> Iterator[dict[str, Any]]:
        """Run the multi-specialist pipeline in a worker and stream the final specialist's tokens."""
        q: "queue.Queue[Any]" = queue.Queue()
        done = object()
        streamed: list[str] = []
        cancel = threading.Event()  # set when the client disconnects (e.g. the delegating peer pressed Stop)

        def on_token(step: int, total: int, role: SpecialistRole, tok: str) -> None:
            q.put({"choices": [{"index": 0, "delta": {"content": tok}}]})

        def worker() -> None:
            try:
                res = _pipeline_run(
                    prompt,
                    routing_prompt=routing_prompt,
                    model_name=model_name,
                    max_tokens=max_tokens,
                    on_token=on_token,
                    cancel_event=cancel,
                )
                q.put(res)
            except Exception as exc:  # surfaced to the client as a stream error
                q.put(exc)
            finally:
                q.put(done)

        threading.Thread(target=worker, daemon=True).start()
        try:
            yield from _drain_pipeline_queue(q, done, streamed)
        finally:
            cancel.set()  # generator closed early -> stop the local specialists too

    def _drain_pipeline_queue(q: "queue.Queue[Any]", done: object, streamed: list[str]) -> Iterator[dict[str, Any]]:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, Exception):
                raise _UpstreamError(500, str(item))
            if isinstance(item, dict):
                streamed.append(item["choices"][0]["delta"].get("content") or "")
                yield item
                continue
            # PipelineRunResult: emit any final text that was not streamed (e.g. remote peer, appended code)
            final = item.final_answer or ""
            already = "".join(streamed)
            if final and not already:
                yield {"choices": [{"index": 0, "delta": {"content": final}}]}
            yield {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": sum(s.prompt_tokens for s in item.steps),
                    "completion_tokens": sum(s.completion_tokens for s in item.steps),
                },
                # Lets a delegating mesh node report the real remote model / speed / swap time
                "localmesh_telemetry": {
                    "steps": [
                        {"role": s.role.value, "model_id": s.model_id, "tokens_per_second": s.tokens_per_second, "ttft_ms": s.ttft_ms}
                        for s in item.steps
                    ],
                    "total_swap_time_ms": item.total_swap_time_ms,
                },
            }

    def _openai_sse(chunks: Iterator[dict[str, Any]], model_name: str, object_name: str = "chat.completion.chunk") -> Iterator[str]:
        cid = f"{'cmpl' if object_name == 'text_completion' else 'chatcmpl'}-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        try:
            for chunk in chunks:
                chunk.setdefault("id", cid)
                chunk["object"] = object_name
                chunk.setdefault("created", created)
                chunk["model"] = model_name
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except _UpstreamError as exc:
            yield f"data: {json.dumps(openai_error(exc.message, status=exc.status, err_type='server_error'))}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps(openai_error(str(exc), status=500, err_type='server_error'))}\n\n"
        yield "data: [DONE]\n\n"

    def _anthropic_sse(chunks: Iterator[dict[str, Any]], model_name: str, input_tokens: int) -> Iterator[str]:
        tr = AnthropicStreamTranslator(model=model_name, input_tokens=input_tokens)
        yield tr.start()
        try:
            for chunk in chunks:
                out = tr.feed(chunk)
                if out:
                    yield out
        except _UpstreamError as exc:
            yield sse(anthropic_error(exc.message, err_type=anthropic_error_type(exc.status)), "error")
            return
        except Exception as exc:
            yield sse(anthropic_error(str(exc), err_type="api_error"), "error")
            return
        yield tr.finish()

    _sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

    # what the rest of create_app and the other route modules use
    ctx._httpx = _httpx
    ctx._direct_role_aliases = _direct_role_aliases
    ctx._gen_timeout = _gen_timeout
    ctx._UpstreamError = _UpstreamError
    ctx._named_spec = _named_spec
    ctx._gpu_turn = _gpu_turn
    ctx._openai_upstream_response = _openai_upstream_response
    ctx._wants_pipeline = _wants_pipeline
    ctx._variant_for = _variant_for
    ctx._variant_payload = _variant_payload
    ctx._chat_scope = _chat_scope
    ctx._chat_models = _chat_models
    ctx._chat_model_ids = _chat_model_ids
    ctx._load_failures = _load_failures
    ctx._ChatModelScope = _ChatModelScope
    ctx._chat_target_tenant = _chat_target_tenant
    ctx._chat_substitute_failed = _chat_substitute_failed
    ctx._resolve_direct_model = _resolve_direct_model
    ctx._has_images = _has_images
    ctx._MEMORY_FIELDS = _MEMORY_FIELDS
    ctx._local_budget = _local_budget
    ctx._effective_budget = _effective_budget
    ctx._build_direct_payload = _build_direct_payload
    ctx._direct_completion = _direct_completion
    ctx._upstream_detail = _upstream_detail
    ctx._direct_stream = _direct_stream
    ctx._open_stream = _open_stream
    ctx._pipeline_run = _pipeline_run
    ctx._pipeline_stream_chunks = _pipeline_stream_chunks
    ctx._openai_sse = _openai_sse
    ctx._anthropic_sse = _anthropic_sse
    ctx._sse_headers = _sse_headers
