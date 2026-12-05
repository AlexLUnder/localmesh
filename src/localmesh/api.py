"""OpenAI-compatible FastAPI server + Consumer Web UI and SSE streaming for LocalMesh."""

from __future__ import annotations

import asyncio
import logging
import base64
import itertools
import hmac
import os
from contextlib import asynccontextmanager
import ipaddress
import json
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
from urllib.parse import urlparse
import uuid
from typing import Any, AsyncIterator, Callable, Iterator, Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from localmesh import __version__
from localmesh.compat import (
    AnthropicStreamTranslator,
    anthropic_error,
    anthropic_error_type,
    anthropic_parallel_tools,
    anthropic_to_openai_messages,
    anthropic_tool_choice_to_openai,
    anthropic_tools_to_openai,
    UnsupportedContent,
    aggregate_chunks,
    apply_stop_sequences,
    estimate_message_tokens,
    estimate_tokens,
    flatten_text,
    is_context_overflow,
    openai_error,
    openai_to_anthropic_response,
    sse,
)
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.mcp.client import MCPClientManager
from localmesh.mcp.server import LocalMeshMCPServer
from localmesh.mesh.advisor import recommend_mesh_setup
from localmesh.mesh.coordinator import HOP_HEADER, MeshCoordinator, MeshPeer, is_self_url, local_addresses
from localmesh.mesh.discovery import LANDiscoveryResponder, PairingManager, discover_all_peers
from localmesh.orchestrator.artifacts import UIArtifact, extract_artifacts_from_run
from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.orchestrator.handoff import StepResult
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.orchestrator.profiles import WORK_PROFILES, get_work_profile
from localmesh.orchestrator.web_search import format_search_context, search_web_local
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.responses_api import (
    ResponsesInputError,
    ResponsesStreamTranslator,
    ResponseStore,
    chat_to_response,
    input_to_messages,
    response_to_messages,
    text_format_to_chat,
    tool_choice_to_chat,
    tools_to_chat,
)
from localmesh.runtime.media import ImageWorker, MediaError, SpeechService, fit_size, parse_multipart
from localmesh.runtime.backend import InferenceBackend, LlamaServerBackend, MockBackend
from localmesh.runtime.blender_exec import find_blender_binary, run_blender_script
from localmesh.runtime.downloader import DownloadCancelled, default_bin_dir, default_localmesh_dir, default_models_dir, download_model, find_llama_server, find_rpc_server, install_llama_server
from localmesh.runtime.mlx_backend import HybridAppleBackend, MLXBackend, is_mlx_available
from localmesh.runtime.pool import ModelPoolManager
from localmesh.runtime.tuner import RuntimeTuner
from localmesh.storage.db import SessionStore
from localmesh.storage.knowledge import KnowledgeBase
from localmesh.updater import apply_app_update, check_app_update


class ChatMessage(BaseModel):
    """OpenAI chat message: string or multi-part content, tool calls and tool results are preserved."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Optional[Union[str, list[Any]]] = None


#: OpenAI / llama-server request fields the direct /v1 path forwards untouched (structured output, sampling)
_DIRECT_PASSTHROUGH = (
    "response_format", "json_schema", "grammar", "seed", "top_p", "top_k", "min_p", "presence_penalty",
    "frequency_penalty", "repeat_penalty", "logit_bias", "logprobs", "top_logprobs", "parallel_tool_calls",
    "cache_prompt",
)

_log = logging.getLogger("localmesh.api")

#: reasoning_effort values that turn the model's thinking phase off
_REASONING_OFF = {"none", "off", "disabled", "false", "0"}
#: length of a GPU neighbour's turn (the FLUX worker's default: 10 min per side), for Retry-After estimates
_NEIGHBOR_TURN_S = 600


def client_thinking(extra: Optional[dict[str, Any]]) -> Optional[bool]:
    """Whether the client asked for the reasoning phase, or None when it did not say.

    Accepted, in order: chat_template_kwargs.enable_thinking (llama-server), think (Ollama),
    reasoning_effort (OpenAI: none/off -> off, low/medium/high/xhigh -> on)."""
    extra = extra or {}
    kwargs = extra.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
        return kwargs["enable_thinking"]
    if isinstance(extra.get("think"), bool):
        return extra["think"]
    effort = extra.get("reasoning_effort")
    if effort is None:
        return None
    return str(effort).strip().lower() not in _REASONING_OFF


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-auto"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = None  # unset: the model's own sampling decides (see _build_direct_payload)
    stream: bool = False
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Union[str, dict[str, Any]]] = None
    stop: Optional[Union[str, list[str]]] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-coder"
    prompt: Union[str, list[Any]]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = None
    stream: bool = False
    stop: Optional[Union[str, list[str]]] = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-coder"
    input: Union[str, list[Any]]
    instructions: Optional[str] = None
    previous_response_id: Optional[str] = None
    tools: Optional[list[Any]] = None
    tool_choice: Optional[Union[str, dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    reasoning: Optional[dict[str, Any]] = None
    text: Optional[dict[str, Any]] = None
    stream: bool = False
    store: bool = True
    metadata: Optional[dict[str, Any]] = None


class ImagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: str = Field(min_length=1, max_length=12000)
    model: Optional[str] = None
    n: int = Field(default=1, ge=1, le=4)
    size: Optional[str] = None
    quality: Optional[str] = None
    response_format: Optional[str] = "b64_json"
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    steps: Optional[int] = Field(default=None, ge=1, le=32)
    guidance_scale: Optional[float] = Field(default=None, ge=0, le=8)
    reference_images_base64: Optional[list[str]] = Field(default=None, max_length=3)


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: str = Field(min_length=1, max_length=8000)
    model: Optional[str] = None
    voice: Optional[str] = None
    response_format: Optional[str] = None
    speed: Optional[float] = None


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: str = Field(min_length=1, max_length=4000)
    model: Optional[str] = None
    seconds: Union[int, str] = 5
    size: Optional[str] = None
    quality: Optional[str] = None
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    input_reference_base64: Optional[str] = None


class CadJobRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # session_id: the chat the part belongs to (library)

    prompt: str = Field(default="", max_length=8000)
    code: Optional[str] = Field(default=None, max_length=60000)
    check_size: bool = True
    max_rounds: int = Field(default=5, ge=1, le=10)


class AgentRunRequest(BaseModel):
    folder: str = Field(min_length=1)
    task: str = Field(min_length=1, max_length=20000)
    max_steps: int = Field(default=30, ge=1, le=100)
    max_minutes: float = Field(default=30.0, gt=0, le=120)


class EmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-embed"
    input: Union[str, list[Any]]
    dimensions: Optional[int] = Field(default=None, ge=16, le=4096)
    encoding_format: Optional[str] = None
    #: "query" for search queries (adds the model's instruction), "document" (default) for passages
    input_type: Optional[str] = None


class DeviceAddRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class StreamRunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    session_id: Optional[str] = None
    profile: str = "general"
    roles: Optional[list[str]] = None
    use_router_model: bool = False
    web_search: bool = False
    use_kb: bool = False
    think_mode: Literal["fast", "deep"] = "fast"
    max_tokens: Optional[int] = None


class BenchRunRequest(BaseModel):
    #: catalog model ids to measure; default: every usable text model (one run per weights file)
    model_ids: Optional[list[str]] = None


class UploadDocumentRequest(BaseModel):
    session_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    content: str = Field(min_length=1)


class UploadBinaryRequest(BaseModel):
    session_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    content_base64: str = Field(min_length=1)


class SessionResetRequest(BaseModel):
    session_id: str = Field(min_length=1)


class TierSwitchRequest(BaseModel):
    tier: Optional[int] = Field(default=None, ge=0, le=3)


class ContextConfigRequest(BaseModel):
    preset: Literal["compact", "auto", "extended"] = "auto"


class CustomModelInspectRequest(BaseModel):
    #: "owner/repo" or a https://huggingface.co link (repository or .gguf file)
    source: str = Field(min_length=3, max_length=400)


class CustomModelAddRequest(BaseModel):
    source: str = Field(min_length=3, max_length=400)
    #: path of the .gguf inside the repository (first part for split files); optional when `source` is a file link
    path: Optional[str] = Field(default=None, max_length=300)
    roles: list[str] = Field(min_length=1, max_length=3)


class PullModelRequest(BaseModel):
    model_id: str = Field(min_length=1)


class AddMeshPeerRequest(BaseModel):
    name: str = Field(min_length=1)
    url: str = Field(min_length=1)
    engine: Literal["localmesh", "openai"] = "localmesh"
    tier: int = Field(default=2, ge=0, le=3)
    roles: Optional[list[str]] = None
    model_map: dict[str, str] = Field(default_factory=dict)
    api_key: Optional[str] = None


class RpcWorkersRequest(BaseModel):
    """Configure optional llama.cpp RPC workers (LAN VRAM pooling)."""

    workers: list[str] = Field(default_factory=list)


class MeshPreferenceRequest(BaseModel):
    """Set preferred execution target: 'auto', 'local', or a specific peer name."""

    preferred_node: str = Field(default="auto", min_length=1)


class BlenderRunRequest(BaseModel):
    """Explicit user-triggered execution of a Blender Python (bpy) script."""

    code: str = Field(min_length=5)
    filename: str = "scene.glb"


class PairConfirmRequest(BaseModel):
    pin: str = Field(min_length=4, max_length=12)
    name: Optional[str] = Field(default=None, max_length=80)  # the joining node, to name its peer token


class PairJoinRequest(BaseModel):
    url: str = Field(min_length=1, max_length=512)
    pin: str = Field(min_length=4, max_length=12)
    name: Optional[str] = Field(default=None, max_length=64)
    tier: int = Field(default=2, ge=0, le=3)


class MCPToolCallRequest(BaseModel):
    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class KBIndexRequest(BaseModel):
    path: str = Field(min_length=1)


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: Union[str, list[dict[str, Any]]]


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-auto"
    messages: list[AnthropicMessage] = Field(min_length=1)
    system: Optional[Union[str, list[dict[str, Any]]]] = None
    max_tokens: int = 1024
    temperature: Optional[float] = None  # Claude Code sends none
    stream: bool = False
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[dict[str, Any]] = None
    stop_sequences: Optional[list[str]] = None
    thinking: Optional[dict[str, Any]] = None


class AnthropicCountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "localmesh-auto"
    messages: list[AnthropicMessage] = Field(default_factory=list)
    system: Optional[Union[str, list[dict[str, Any]]]] = None
    tools: Optional[list[dict[str, Any]]] = None


def _flatten_anthropic_content(content: Union[str, list[dict[str, Any]]]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
            parts.append(str(block["text"]))
    return "\n".join(parts).strip()


def _ui_dir() -> Path:
    return Path(__file__).resolve().parent / "ui"


def _ui_index_path() -> Path:
    return _ui_dir() / "index.html"


_ALLOWED_UI_ASSETS = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "api.js": "application/javascript; charset=utf-8",
    "i18n.js": "application/javascript; charset=utf-8",
    "onboarding.js": "application/javascript; charset=utf-8",
    # Mermaid 11.4.1 UMD build (MIT, https://github.com/mermaid-js/mermaid), bundled for offline diagrams
    "mermaid.min.js": "application/javascript; charset=utf-8",
    "canvas.js": "application/javascript; charset=utf-8",
    "visuals.js": "application/javascript; charset=utf-8",
    "icons.js": "application/javascript; charset=utf-8",
    "ondevice.js": "application/javascript; charset=utf-8",
    "hub.js": "application/javascript; charset=utf-8",
    "qrcode.js": "application/javascript; charset=utf-8",
    "marked.min.js": "application/javascript; charset=utf-8",
    "purify.min.js": "application/javascript; charset=utf-8",
    "highlight.min.js": "application/javascript; charset=utf-8",
    "icon.svg": "image/svg+xml",
    "icon-192.png": "image/png",
    "icon-512.png": "image/png",
    "manifest.json": "application/manifest+json; charset=utf-8",
    "sw.js": "application/javascript; charset=utf-8",
}


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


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
) -> Iterator[str]:
    """Run CollaborationPipeline in a worker thread and yield SSE-formatted events."""
    work_profile = get_work_profile(req.profile)
    explicit_roles: Optional[list[SpecialistRole]] = None
    if req.roles:
        try:
            explicit_roles = [SpecialistRole(r.strip().lower()) for r in req.roles if r.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid specialist role: {exc}") from exc
    elif work_profile.preferred_roles:
        explicit_roles = list(work_profile.preferred_roles)

    base_prompt = f"{work_profile.guidance}\n\n{req.prompt}" if work_profile.guidance else req.prompt
    if req.web_search:
        web_results = search_web_local(req.prompt, max_results=5)
        web_ctx = format_search_context(web_results)
        if web_ctx:
            base_prompt = f"{base_prompt}\n\n{web_ctx}"
    if req.use_kb and kb is not None:
        kb_ctx = kb.format_context(req.prompt, top_k=4)
        if kb_ctx:
            base_prompt = f"{base_prompt}\n\n{kb_ctx}"
    enriched_prompt = (
        memory.build_enriched_prompt(req.session_id, base_prompt)
        if memory is not None and req.session_id
        else base_prompt
    )
    event_queue: queue.Queue[Optional[str]] = queue.Queue()

    def _update_run_state(updates: dict[str, Any]) -> None:
        if run_state is None:
            return
        if run_state_lock is not None:
            with run_state_lock:
                run_state.update(updates)
        else:
            run_state.update(updates)

    def worker() -> None:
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
            )

            if cancel_event is not None and cancel_event.is_set():
                _update_run_state({"status": "cancelled"})
                event_queue.put(_format_sse("cancelled", {"message": "Generation cancelled by user."}))
                return

            if memory is not None and req.session_id:
                memory.record_turn(req.session_id, req.prompt, res.final_answer)

            compaction = memory.compaction_info(req.session_id) if memory is not None else {
                "compacted_turns": 0,
                "compacted_summary": "",
                "context_pct": 0,
            }

            ui_artifacts = extract_artifacts_from_run(
                final_answer=res.final_answer,
                step_outputs=[s.output for s in res.steps],
                handoff_artifacts=res.handoff.artifacts,
            )
            ui_artifacts_dicts = [a.model_dump() for a in ui_artifacts]

            telemetry_payload = {
                "plan_steps": [r.value for r in res.plan.steps],
                "total_generation_time_ms": res.total_generation_time_ms,
                "total_swap_time_ms": res.total_swap_time_ms,
                "peak_memory_gb": res.pool_stats.peak_memory_gb,
                "memory_budget_gb": res.pool_stats.memory_budget_gb,
                "swap_count": res.pool_stats.swap_count,
                "notices": [s.notice for s in res.steps if s.notice],
            }

            if store is not None and req.session_id:
                try:
                    store.upsert_session(
                        req.session_id,
                        title=req.prompt,
                        profile=work_profile.id,
                        compacted_turns=compaction["compacted_turns"],
                        compacted_summary=compaction["compacted_summary"],
                    )
                    store.append_message(req.session_id, "user", req.prompt)
                    store.append_message(
                        req.session_id,
                        "assistant",
                        res.final_answer,
                        telemetry=telemetry_payload,
                        artifacts=ui_artifacts_dicts,
                    )
                except Exception:
                    _log.exception("could not save the chat turn to the session store")

            _update_run_state(
                {
                    "status": "done",
                    "final_answer": res.final_answer,
                    "ui_artifacts": ui_artifacts_dicts,
                    "telemetry": telemetry_payload,
                    "compaction": compaction,
                    "compressed_context": res.handoff.compressed_context,
                }
            )
            event_queue.put(
                _format_sse(
                    "done",
                    {
                        "final_answer": res.final_answer,
                        "plan_steps": [r.value for r in res.plan.steps],
                        "rationale": res.plan.rationale,
                        "compressed_context": res.handoff.compressed_context,
                        "artifacts": res.handoff.artifacts,
                        "ui_artifacts": ui_artifacts_dicts,
                        "compaction": compaction,
                        "total_generation_time_ms": res.total_generation_time_ms,
                        "total_swap_time_ms": res.total_swap_time_ms,
                        "peak_memory_gb": res.pool_stats.peak_memory_gb,
                        "memory_budget_gb": res.pool_stats.memory_budget_gb,
                        "swap_count": res.pool_stats.swap_count,
                    },
                )
            )
        except Exception as exc:
            _update_run_state({"status": "error", "error": str(exc)})
            event_queue.put(_format_sse("error", {"message": str(exc)}))
        finally:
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


def _extract_hostname(host_or_netloc: Optional[str]) -> str:
    """Extract lowercase hostname without port or IPv6 brackets."""
    raw = (host_or_netloc or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


# Private-use suffixes that public DNS (and therefore a rebinding attacker) cannot serve.
_LOCAL_HOST_SUFFIXES = (".ts.net", ".local", ".lan", ".home.arpa", ".internal", ".localhost")


def _extra_allowed_hosts() -> set[str]:
    raw = os.environ.get("LOCALMESH_ALLOWED_HOSTS", "")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def _extract_port(host_header: Optional[str]) -> Optional[int]:
    raw = (host_header or "").strip()
    if raw.startswith("["):
        end = raw.find("]")
        rest = raw[end + 1 :] if end != -1 else ""
        port_str = rest[1:] if rest.startswith(":") else ""
    else:
        port_str = raw.split(":", 1)[1] if ":" in raw else ""
    return int(port_str) if port_str.isdigit() else None


def is_host_allowed(host_header: Optional[str]) -> bool:
    """Reject arbitrary external Host headers to mitigate DNS rebinding attacks.

    Allowed: IP literals, localhost, single-label LAN/MagicDNS names (``gpu-pc``), private-use suffixes,
    and anything listed in ``LOCALMESH_ALLOWED_HOSTS`` (comma-separated).
    """
    hostname = _extract_hostname(host_header)
    if not hostname:
        return True
    if hostname in {"localhost", "testserver"} or hostname.endswith(_LOCAL_HOST_SUFFIXES):
        return True
    if "." not in hostname:
        return True
    if hostname in _extra_allowed_hosts():
        return True
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def is_origin_allowed(origin_header: Optional[str], host_header: Optional[str]) -> bool:
    """Require browser Origin header (when present) to match the server Host (anti-CSRF)."""
    origin = (origin_header or "").strip()
    if not origin:
        return True
    if origin.lower() == "null":
        return False
    parsed = urlparse(origin)
    origin_host = (parsed.hostname or "").lower()
    req_host = _extract_hostname(host_header)
    if not origin_host or not req_host:
        return False
    if origin_host != req_host:
        return False
    # Compare ports too (localhost:3000 must not be able to POST to localhost:8000).
    req_port = _extract_port(host_header)
    if req_port is None:
        return True  # Host without port (e.g. behind a TLS proxy): scheme default unknown server-side.
    try:
        origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    return origin_port == req_port


#: reachable without a token: the app shell (it asks for the token itself), liveness, and pairing confirm (the
#: joining node has no token yet; it is protected by the short-lived PIN, which burns after a few wrong tries)
_PUBLIC_PATHS = {"/", "/manifest.json", "/sw.js", "/health", "/api/mesh/pair/confirm"}


def _is_public_path(path: str) -> bool:
    return path in _PUBLIC_PATHS or path.startswith("/assets/")


_OLLAMA_PATHS = {"/api/tags", "/api/chat", "/api/show", "/api/version", "/api/generate", "/api/embed", "/api/ps",
                 "/api/pull", "/api/delete"}


def _scope_allows(scope: str, method: str, path: str) -> bool:
    """What a device token of each scope may call (see localmesh.devices.SCOPES)."""
    if scope == "full":
        return True
    if path.startswith("/v1/") or path == "/v1":
        return True  # the model APIs: every scope
    if scope == "api":  # the model APIs: OpenAI (/v1), the image worker (/flux), Ollama's chat endpoints
        return path.startswith("/flux/") or path in _OLLAMA_PATHS
    if scope == "peer":  # what another LocalMesh node calls: status, diagnostics, delegated Blender runs
        return (method == "GET" and path in {"/api/system", "/api/diagnostics", "/api/tools/blender"}) or (
            method == "POST" and path == "/api/tools/blender/run")
    return False


def is_request_authorized(request: Request, expected_token: Optional[str], devices=None) -> bool:
    """Validate optional Bearer / X-LocalMesh-Token / x-api-key / ?token= auth for /api/* and /v1/* routes.

    The server's main token marks the caller as the owner (request.state.auth = "owner"); a device token
    (localmesh.devices) as that device ("device", request.state.device)."""
    if not expected_token:
        return True
    path = request.url.path
    if _is_public_path(path):
        return True  # everything else needs a token (default deny: /flux, /docs and future routes included)
    auth_header = request.headers.get("authorization", "")
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    x_tok = request.headers.get("x-localmesh-token", "").strip()
    x_api_key = request.headers.get("x-api-key", "").strip()
    # no ?token= on API routes: URLs end up in access logs and browser history (the login link opens "/",
    # which stores the token and strips it from the address bar)
    expected = expected_token.encode("utf-8")
    candidates = [c for c in (bearer, x_tok, x_api_key) if c]
    if any(hmac.compare_digest(c.encode("utf-8"), expected) for c in candidates):
        request.state.auth = "owner"
        return True
    if devices is not None:
        for c in candidates:
            device = devices.match(c)
            if device is not None:
                request.state.auth = "device"
                request.state.device = device
                return True
    return False


def _is_proxied(request: Request) -> bool:
    """A local reverse proxy (tailscale serve, nginx) makes every remote client look like 127.0.0.1."""
    return any(h in request.headers for h in ("x-forwarded-for", "forwarded", "x-real-ip", "tailscale-user-login"))


def _is_loopback_client(request: Request) -> bool:
    host = request.client.host if request.client else ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in {"localhost", "testclient", "testserver"}


def create_app(
    *,
    mock: bool = True,
    override_tier: Optional[HardwareTier] = None,
    models_dir: Optional[Path] = None,
    bin_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    speculative: bool = False,
    mesh: Optional[MeshCoordinator] = None,
    auth_token: Optional[str] = None,
    enable_lan_discovery: bool = False,
    advertise_port: int = 8000,
    mcp_client: Optional[MCPClientManager] = None,
    backend_engine: Literal["auto", "llama", "mlx"] = "auto",
    allow_code_exec: bool = False,
    rpc_workers: Optional[list[str]] = None,
    external_servers: Optional[list[str]] = None,
    external_pause_file: Optional[Path] = None,
    external_wait_s: float = 1200.0,
    gpu_neighbors: Optional[list[str]] = None,
    devices_path: Optional[Path] = None,
    chat_priority: bool = False,
    allow_blender: bool = False,
    agent_model: str = "local",
    agent_chat=None,
    workspaces_dir: Optional[Path] = None,
    image_worker: Optional[str] = None,
    image_worker_token: Optional[str] = None,
    speech_url: Optional[str] = None,
    speech_api_key: Optional[str] = None,
    speech_voice: Optional[str] = None,
    gpu_governor: bool = False,
    gpu_llm_stop_cmd: Optional[str] = None,
    gpu_llm_start_cmd: Optional[str] = None,
    gpu_ollama: Optional[list[str]] = None,
    governor=None,
    video_python: Optional[str] = None,
    video_model: Optional[str] = None,
    gpu_lock_path: Optional[str] = None,
    gpu_alt: Optional[str] = None,
    gpu_alt_cmd: Optional[str] = None,
) -> FastAPI:
    """Create a configured LocalMesh FastAPI app with OpenAI/Anthropic/MCP API + Consumer Web UI."""
    if not mock:
        # Kill llama-servers orphaned by a previous LocalMesh killed hard: they would hold VRAM and make the
        # hardware probe below size every model to the leftover memory (seen on Windows after Stop-Process).
        from localmesh.runtime.backend import terminate_orphan_servers

        orphans = terminate_orphan_servers(bin_dir or default_bin_dir())
        if orphans:
            time.sleep(1.5)  # let the driver release the VRAM before measuring it
    profile = HardwareProfiler.detect(override_tier=override_tier)
    registry = ModelRegistry.load_default()
    resolved_models_dir = models_dir or default_models_dir()
    if not mock:

        from localmesh.runtime.local_import import model_files_present as _model_files_present

        def _model_on_disk(m) -> bool:
            return _model_files_present(resolved_models_dir, m)

        registry.availability = _model_on_disk
    from localmesh.runtime.external import parse_external_specs

    external_map = (
        parse_external_specs(external_servers or [], registry, pause_file=external_pause_file) if not mock else {}
    )
    if external_map:
        from localmesh.runtime.external import external_for as _external_for

        def _external_ok(m) -> bool:
            return _external_for(m, external_map) is not None

        _disk_check = registry.availability

        def _available(m) -> bool:
            # the alternate chat model is started on demand by the GPU governor
            return _external_ok(m) or m.filename in alt_filenames or bool(_disk_check and _disk_check(m))

        registry.served_externally = _external_ok
        registry.availability = _available
    resolved_bin_dir = bin_dir or default_bin_dir()

    #: GPU memory kept free on top of the external server's model (driver, desktop, fragmentation)
    _EXTERNAL_MARGIN_GB = 1.5

    def _reserve_for_external(p):
        """Cap the model budget so LocalMesh never loads its own models into the VRAM that an external
        server on this machine needs, even while that server has not (re)loaded its weights yet."""
        if mock or not external_map or not p.use_gpu or p.primary_gpu is None:
            return p
        from localmesh.runtime.external import local_reservation_gb

        reserve = local_reservation_gb(external_map, registry, local_addresses())
        if reserve <= 0:
            return p
        cap = max(1.5, round(p.primary_gpu.vram_total_gb - reserve - _EXTERNAL_MARGIN_GB, 2))
        return p if p.safe_memory_budget_gb <= cap else p.model_copy(update={"safe_memory_budget_gb": cap})

    profile = _reserve_for_external(profile)

    def _context_budget_for(profile, preset: str):
        """Prompt/output budgets. Local VRAM only limits models LocalMesh loads itself: when an external
        llama-server (--external) answers, its model is not squeezed into the VRAM left next to it."""
        # a paused server (GPU turn, still loading) is coming back: size the reply for it, not for the tiny fallback
        up = [srv for srv in set(external_map.values()) if srv.healthy() or srv.paused()]
        budget = RuntimeTuner.context_budget(
            profile.tier,
            preset,
            safe_memory_budget_gb=None if up else profile.safe_memory_budget_gb,
        )
        if up:
            # a long-context external server (Qwen4 at 64K) can write whole apps: a quarter of its window
            scale = {"compact": 0.6, "auto": 1.0, "extended": 1.5}.get(budget.preset, 1.0)
            ext_ctx = min(srv.ctx_size() for srv in up)
            ext_out = int(ext_ctx // 4 * scale)
            out = max(budget.max_output_tokens, min(RuntimeTuner.max_output_cap(ext_ctx), ext_out))
            budget = budget.model_copy(update={"max_output_tokens": out})
        return budget

    from localmesh.runtime.html_smoke import html_smoke_available, smoke_test_html

    # generated web apps get a short real run in headless Chromium (optional: playwright + its chromium)
    _html_smoke = smoke_test_html if (not mock and html_smoke_available()) else None

    from localmesh.runtime.gpu_status import gpu_status as _gpu_status, parse_gpu_neighbors

    gpu_neighbor_list = parse_gpu_neighbors(gpu_neighbors) if not mock else []

    def _gpu_status_payload() -> Optional[dict]:
        return _gpu_status(external_map.values(), gpu_neighbor_list)

    # -- GPU governor (serve --gpu-governor): LocalMesh decides who holds the card ---------------
    from localmesh.runtime import gpu_governor as _gg

    gov = governor
    alt_filenames: set[str] = set()  # GGUFs of the alternate chat model (llm-alt tenant)
    #: "alt" makes the alternate model answer every API request for the main chat model (LOCALMESH_GPU_ALT_DEFAULT=1
    #: or POST /api/gpu/variant); the web app's multi-step chat keeps the main model
    alt_default = {"on": os.environ.get("LOCALMESH_GPU_ALT_DEFAULT", "").lower() in {"1", "true", "yes", "alt"}}
    if gov is None and gpu_governor and not mock:
        if not external_map or not (gpu_llm_stop_cmd and gpu_llm_start_cmd):
            raise ValueError("--gpu-governor needs --external (the chat model server) and the commands that stop "
                             "and start it (LOCALMESH_GPU_LLM_STOP_CMD / LOCALMESH_GPU_LLM_START_CMD).")
        _srv = next(iter(external_map.values()))
        _tenants: dict[str, Any] = {"llm": _gg.ExternalLlmTenant(_srv.label, _srv.base_url, stop_cmd=gpu_llm_stop_cmd,
                                                                start_cmd=gpu_llm_start_cmd)}
        if image_worker:
            _tenants["flux"] = _gg.FluxTenant("flux", image_worker, token=image_worker_token)
        if video_python and video_model:
            _tenants["video"] = _gg.VideoTenant("video", video_python, video_model, lock_path=gpu_lock_path)
        if gpu_alt and gpu_alt_cmd:
            # a second chat model for the same GPU slot (LOCALMESH_GPU_ALT="qwen4-abliterated=http://127.0.0.1:11460"):
            # served only when a request names it, swapped in by the governor, handed back when idle
            from localmesh.logs import logs_dir
            from localmesh.runtime.external import parse_external_specs as _pes

            _alt_map = _pes([gpu_alt], registry)
            _alt_srv = next(iter(_alt_map.values()))
            _tenants["llm-alt"] = _gg.ProcessLlmTenant(_alt_srv.label, _alt_srv.base_url, gpu_alt_cmd,
                                                       log_path=str(logs_dir() / "engine-gpu-alt.log"))
            for _fname, _srv2 in _alt_map.items():
                external_map.setdefault(_fname, _srv2)
                alt_filenames.add(_fname)
        if gpu_ollama:
            # models apps pick on Ollama, forwarded by LocalMesh's Ollama API, take the card like any other job
            _tenants["ollama"] = _gg.OllamaTenant("ollama", gpu_ollama[0])
        gov = _gg.GpuGovernor(_tenants, "llm", janitor=_gg.OllamaJanitor(gpu_ollama) if gpu_ollama else None,
                              lock_path=gpu_lock_path)

    class _GovernorGate:
        """Pool hook: a generation on the external chat model holds an "llm" lease for its whole run."""

        def _tenant(self, model) -> Optional[str]:
            if gov is None or model is None or model.filename not in external_map:
                return None
            return "llm-alt" if model.filename in alt_filenames else "llm"

        def acquire(self, model) -> bool:
            tenant = self._tenant(model)
            if tenant is None:
                return False
            gov.acquire(tenant)
            return True

        def release(self, model_id: str) -> None:
            try:
                model = registry.get(model_id)
            except KeyError:
                return
            tenant = self._tenant(model)
            if tenant is not None:
                gov.release(tenant)

    _governor_gate = _GovernorGate() if gov is not None else None

    def _governor_bring_llm(notify=None, cancel=None) -> None:
        """Make sure the chat model holds the card before a model is picked (it may be stopped for a turn)."""
        if gov is None or gov.holder == "llm" and not gov.switching:
            return
        gov.acquire("llm", cancel=cancel, notify=notify)
        gov.release("llm")

    def _wait_for_external(role, cancel_event, notify) -> None:
        """Hold a step while the external server for its role is paused (e.g. Qwen4 stopped for a FLUX turn)."""
        if not external_map:
            return
        if gov is not None:
            _governor_bring_llm(notify, cancel_event)
            return
        from localmesh.runtime.external import paused_server_for_role

        found = paused_server_for_role(role, registry, external_map)
        if found is None:
            return
        srv, model = found
        who = ""
        status = _gpu_status_payload() or {}
        if status.get("holder_kind") == "neighbor" and status.get("holder"):
            mins = (status.get("since_s") or 0) // 60
            who = f" ({status['holder']} is using it" + (f", {mins} min so far)" if mins else ")")
        freed = _claim_gpu_for_chat()
        if freed:
            notify(f"{model.id} · asked {freed} to free the GPU, waiting for the model to restart")
        else:
            notify(f"{model.id} · waiting for the GPU to be free{who}")
        srv.wait_until_ready(external_wait_s, cancel_event)

    #: after a neighbour unloaded for a chat, longest wait for the LLM server to be back (restart ~30-60 s)
    _CLAIM_WAIT_S = 150.0

    def _claim_gpu_for_chat() -> Optional[str]:
        """Chat priority (serve --chat-priority): free a neighbour that holds the GPU warm but idle."""
        if not chat_priority or not gpu_neighbor_list or gov is not None:
            return None
        from localmesh.runtime.gpu_status import claim_gpu_for_chat

        name = claim_gpu_for_chat(gpu_neighbor_list)
        if name and _record_metric is not None:
            _record_metric(model_id=name, role="gpu-neighbor", source="neighbor", notice=f"chat priority: asked {name} to unload")
        return name

    use_mlx = (
        not mock
        and (
            backend_engine == "mlx"
            or (
                backend_engine == "auto"
                and profile.os_name.lower() == "darwin"
                and profile.cpu_arch.lower() in {"arm64", "aarch64"}
                and is_mlx_available()
            )
        )
    )
    backend: InferenceBackend = (
        MockBackend()
        if mock
        else (
            (MLXBackend() if backend_engine == "mlx" else HybridAppleBackend(MLXBackend(), LlamaServerBackend(
                models_dir=resolved_models_dir,
                bin_dir=resolved_bin_dir,
                registry=registry,
                enable_speculative=speculative,
                rpc_workers=rpc_workers,
                external_servers=external_map,
            )))
            if use_mlx
            else LlamaServerBackend(
                models_dir=resolved_models_dir,
                bin_dir=resolved_bin_dir,
                registry=registry,
                enable_speculative=speculative,
                rpc_workers=rpc_workers,
                external_servers=external_map,
            )
        )
    )
    initial_budget = _context_budget_for(profile, "auto")
    mesh_coord = mesh if mesh is not None else MeshCoordinator(peers=[])
    mesh_state_path = (db_path.parent / "mesh_state.json") if db_path is not None else (default_models_dir().parent / "mesh_state.json")
    if mesh is None:
        try:
            mesh_coord.load_state(mesh_state_path)
        except Exception:
            _log.exception("could not load the mesh state")
    # Drop peers that are actually this node (saved by older versions after a LAN scan).
    _mine = local_addresses()
    _self_peers = [p.name for p in mesh_coord.peers if is_self_url(p.base_url, advertise_port, addresses=_mine)]
    for _name in _self_peers:
        mesh_coord.remove_peer(_name)
    if _self_peers and mesh is None:
        try:
            mesh_coord.save_state(mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
    mcp_mgr = mcp_client if mcp_client is not None else MCPClientManager.load_default()
    def _issue_peer_token(joiner: Optional[str]) -> Optional[str]:
        """A paired node gets its own revocable token with the peer scope, never the owner's main token."""
        if not auth_token or device_tokens is None:
            return None  # no token configured: nothing to hand out
        base = re.sub(r"[^\w .,'()+-]", "-", (joiner or "node").strip())[:30] or "node"
        name = f"peer {base} {time.strftime('%Y-%m-%d %H-%M-%S')}"
        _device, token = device_tokens.add(name, "peer")
        return token

    pairing_mgr = PairingManager(auth_token=auth_token, issue_token=_issue_peer_token)
    active_jobs_lock = threading.Lock()
    from localmesh.storage.metrics import MetricsStore

    _local_engine: dict[str, Any] = {"key": None, "build": ""}

    def _engine_for(model_id: str, source: str) -> str:
        """The engine build that served a generation, so a slowdown after an engine update can be spotted."""
        if source == "external":
            try:
                spec = registry.get(model_id)
            except KeyError:
                return ""
            srv = external_map.get(spec.filename) if external_map else None
            return srv.build_info() if srv is not None else ""
        if source != "local":
            return ""
        binary = find_llama_server(resolved_bin_dir)
        if binary is None:
            return ""
        try:
            key = (str(binary), Path(binary).stat().st_mtime)
        except OSError:
            return ""
        if _local_engine["key"] != key:
            import re
            import subprocess

            build = ""
            try:
                res = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=15)
                m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", (res.stdout or "") + (res.stderr or ""))
                build = f"b{m.group(1)}-{m.group(2)}" if m else ""
            except (OSError, subprocess.SubprocessError):
                build = ""
            _local_engine.update(key=key, build=build)
        return _local_engine["build"]

    metrics: Optional[MetricsStore] = None
    try:
        metrics = MetricsStore((db_path.parent / "metrics.db") if db_path is not None else None,
                               engine_for=None if mock else _engine_for)
    except Exception:
        metrics = None  # read-only home: run without metrics
    _record_metric = metrics.record if metrics is not None else None

    from localmesh.benchmark.model_bench import BenchStore, bench_candidates, bench_model

    bench_store = BenchStore((db_path.parent / "model_bench.json") if db_path is not None else None)
    if not mock:
        registry.measured = bench_store.get  # model selection prefers what was measured to be better here
    bench_job: dict[str, Any] = {"running": False, "progress": "", "done": 0, "total": 0, "error": "", "cancel": None}
    bench_lock = threading.Lock()

    def _new_pool(pool_profile) -> ModelPoolManager:
        pool = ModelPoolManager(backend, pool_profile)
        pool.on_generation = _record_metric
        pool.gpu_gate = _governor_gate
        return pool

    state: dict = {
        "profile": profile,
        "pool": _new_pool(profile),
        "context_preset": "auto",
        "context_budget": initial_budget,
        "mesh": mesh_coord,
        "active_jobs": 0,
    }
    state["pipeline"] = CollaborationPipeline(
        registry,
        profile,
        state["pool"],
        mesh=mesh_coord,
        mcp_client=mcp_mgr,
        allow_code_exec=allow_code_exec,
        external_waiter=_wait_for_external,
        html_smoke_test=_html_smoke,
        metrics_hook=_record_metric,
    )
    lan_responder: Optional[LANDiscoveryResponder] = None
    if enable_lan_discovery:
        lan_responder = LANDiscoveryResponder(
            http_port=advertise_port,
            tier=int(profile.tier),
            tier_label=profile.tier.label,
            requires_token=bool(auth_token),
        )
    memory = ConversationMemory(
        max_turns=initial_budget.max_turns,
        max_history_chars=initial_budget.max_history_chars,
        max_doc_chars=initial_budget.max_doc_chars,
    )
    store: Optional[SessionStore] = None
    try:
        store = SessionStore(db_path=db_path)
    except Exception:
        # In restricted sandboxes where ~/.localmesh is read-only, run with in-memory sessions only
        store = None

    from localmesh.runtime.embedder import Embedder, EmbedderUnavailable

    # text embeddings on the CPU (no VRAM, works during GPU turns); none in mock mode
    embedder = None if mock else Embedder(registry, resolved_models_dir, bin_dir or default_bin_dir())

    def _kb_embed(texts: list[str], query: bool = False) -> list[list[float]]:
        return embedder.embed(texts, query=query)[0]

    kb: Optional[KnowledgeBase] = None
    try:
        kb_path = (db_path.parent / "knowledge.db") if db_path is not None else None
        kb = KnowledgeBase(db_path=kb_path, embed=_kb_embed if embedder is not None else None,
                           embed_ready=(embedder.available if embedder is not None else None))
    except Exception:
        kb = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        from localmesh.security import install_access_log_redaction

        install_access_log_redaction()  # after uvicorn configured its loggers
        if lan_responder is not None:
            lan_responder.start()
        try:
            yield
        finally:
            if lan_responder is not None:
                lan_responder.stop()
            state["pool"].close()

    app = FastAPI(title="LocalMesh API & UI", version=__version__, lifespan=lifespan)
    active_cancels: dict[str, threading.Event] = {}
    active_runs: dict[str, dict[str, Any]] = {}
    active_runs_lock = threading.Lock()

    @app.middleware("http")
    async def _security_origin_and_host_middleware(request: Request, call_next):
        host_hdr = request.headers.get("host")
        if not is_host_allowed(host_hdr):
            return JSONResponse(status_code=403, content={"detail": "Disallowed Host header (DNS rebinding protection)."})
        if request.method.upper() in {"POST", "PUT", "DELETE", "PATCH"}:
            origin_hdr = request.headers.get("origin")
            if not is_origin_allowed(origin_hdr, host_hdr):
                return JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked (CSRF protection)."})
        return await call_next(request)

    from localmesh.devices import DeviceTokens

    device_tokens = DeviceTokens(devices_path) if auth_token else None

    if auth_token:
        @app.middleware("http")
        async def _token_auth_middleware(request: Request, call_next):
            if not is_request_authorized(request, auth_token, device_tokens):
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing token."})
            device = getattr(request.state, "device", None)
            if device is not None and not _scope_allows(device.get("scope", "full"), request.method, request.url.path):
                return JSONResponse(status_code=403, content={
                    "detail": f"The device token '{device.get('name')}' has scope '{device.get('scope')}', which does "
                              "not allow this. The owner can widen it: localmesh devices scope <id> --scope full"})
            return await call_next(request)

    def _require_admin(request: Request = None) -> None:
        """Dangerous actions (code exec, deletes, updates, file indexing) need an authenticated or local caller.

        With a token configured, the auth middleware has already authenticated the caller. Without one
        (only possible on loopback, or with --no-auth), remote network clients are refused.
        """
        if request is None or auth_token or (_is_loopback_client(request) and not _is_proxied(request)):
            return  # request is None only for direct in-process calls (tests, embedding)
        raise HTTPException(
            status_code=403,
            detail="This action is only allowed from this machine or with an access token (start the server with --token).",
        )

    def _require_owner(request: Optional[Request]) -> None:
        """The owner's actions (device tokens, pairing, peers, updates): the main token or this machine, never a
        device token."""
        if request is None:
            return  # direct in-process calls (tests, embedding)
        if getattr(request.state, "auth", None) == "owner":
            return
        if _is_loopback_client(request) and not _is_proxied(request) and getattr(request.state, "auth", None) != "device":
            return
        if not auth_token and getattr(request.state, "auth", None) != "device":
            # no token at all (loopback bind or --no-auth): the old rule, any caller but a proxied one
            if not _is_proxied(request):
                return
        raise HTTPException(status_code=403, detail="Only the owner (main access token or this machine) can do this: "
                                                    "devices, pairing, peers and updates.")

    @app.get("/api/devices")
    def list_devices(request: Request) -> dict:
        _require_owner(request)
        if device_tokens is None:
            return {"enabled": False, "devices": []}
        return {"enabled": True, "devices": device_tokens.list()}

    @app.post("/api/devices")
    def add_device(req: DeviceAddRequest, request: Request) -> dict:
        _require_owner(request)
        if device_tokens is None:
            raise HTTPException(status_code=400, detail="This server runs without an access token, so there is nothing to revoke per device.")
        try:
            device, token = device_tokens.add(req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        base = str(request.base_url).rstrip("/")
        # shown once: the server keeps only a hash of the token
        return {"device": device, "token": token, "link": f"{base}/?token={token}", "devices": device_tokens.list()}

    @app.delete("/api/devices/{device_id}")
    def revoke_device(device_id: str, request: Request) -> dict:
        _require_owner(request)
        if device_tokens is None or not device_tokens.revoke(device_id):
            raise HTTPException(status_code=404, detail="No such device.")
        return {"devices": device_tokens.list()}

    from localmesh.runtime.code_exec import sandbox_status

    _code_isolation = sandbox_status() if allow_code_exec else "disabled"

    def _gpu_busy_payload(cur_profile) -> Optional[dict]:
        """Other apps held a large share of the GPU when the model budget was measured (see /api/tier)."""
        if mock:
            return None
        # The card is held by a service LocalMesh itself uses (--external) or by a known neighbour's turn:
        # that is the normal setup, not "smaller models because other apps took the GPU".
        status = _gpu_status_payload()
        if status and status.get("holder_kind") in {"llm", "neighbor"}:
            return None
        info = HardwareProfiler.gpu_contention(cur_profile)
        if info is None:
            return None
        own = {srv.process.pid for srv in getattr(backend, "_servers", {}).values()}
        procs = [p for p in HardwareProfiler.gpu_processes() if p["pid"] not in own]
        info["processes"] = [{"name": p["name"], "path": p["path"], "used_gb": p["used_gb"]} for p in procs[:6]]
        return info

    def _bench_summary(res) -> Optional[dict]:
        if res is None or res.error:
            return None
        return {
            "tasks_passed": res.tasks_passed, "tasks_total": res.tasks_total, "write_tok_s": res.write_tok_s,
            "ttft_ms": res.ttft_ms, "read_tok_s": res.read_tok_s, "needle_ok": res.needle_ok,
            "timestamp_utc": res.timestamp_utc, "source": res.source,
        }

    def _bench_available(model) -> bool:
        avail = registry.availability
        return bool(avail(model)) if avail is not None else True

    def _bench_fits(model) -> bool:
        # a model another service serves costs nothing here; one LocalMesh must load has to fit the budget
        if bool(getattr(backend, "serves_externally", lambda m: False)(model)):
            return True
        cur = state["profile"]
        return model.estimated_memory_gb(cur.use_gpu) <= cur.safe_memory_budget_gb

    def _bench_worker(models: list, cancel: threading.Event) -> None:
        try:
            for i, model in enumerate(models):
                if cancel.is_set():
                    break
                with bench_lock:
                    bench_job.update(done=i, progress=f"{model.id}: starting")
                res = bench_model(state["pool"], model, cancel_event=cancel,
                                  on_progress=lambda text: bench_job.update(progress=text))
                if res.error != "cancelled":
                    bench_store.save(res)
            with bench_lock:
                bench_job.update(done=len(models) if not cancel.is_set() else bench_job["done"])
        except Exception as exc:
            with bench_lock:
                bench_job["error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            with bench_lock:
                bench_job.update(running=False, progress="", cancel=None)

    def _bench_payload() -> dict:
        with bench_lock:
            job = {k: bench_job[k] for k in ("running", "progress", "done", "total", "error")}
        return {"job": job, "results": {k: v.model_dump() for k, v in bench_store.all().items()}}

    @app.get("/api/bench")
    def bench_status() -> dict:
        """Model benchmark results of this machine and the state of a running measurement."""
        return _bench_payload()

    @app.post("/api/bench/run")
    def bench_run(req: BenchRunRequest, request: Request = None) -> dict:
        """Measure the usable text models (or the ones named) in the background, queued with normal requests."""
        _require_admin(request)
        _ensure_external_reservation()
        models = bench_candidates(registry, _bench_available, model_ids=req.model_ids, fits=_bench_fits)
        if not models:
            raise HTTPException(
                status_code=400,
                detail="No model to measure: nothing is downloaded or served externally, or it does not fit the memory free now.",
            )
        with bench_lock:
            if bench_job["running"]:
                raise HTTPException(status_code=409, detail="A measurement is already running.")
            cancel = threading.Event()
            bench_job.update(running=True, progress="starting", done=0, total=len(models), error="", cancel=cancel)
        threading.Thread(target=_bench_worker, args=(models, cancel), daemon=True, name="localmesh-bench").start()
        return _bench_payload()

    @app.post("/api/bench/cancel")
    def bench_cancel(request: Request = None) -> dict:
        _require_admin(request)
        with bench_lock:
            if bench_job["cancel"] is not None:
                bench_job["cancel"].set()
        return _bench_payload()

    def _build_system_payload() -> dict:
        _ensure_external_reservation()
        cur_profile = state["profile"]
        lineup = registry.recommend_for_profile(cur_profile)
        try:
            engine = find_llama_server(resolved_bin_dir)
        except OSError:
            engine = None

        from localmesh.runtime.local_import import model_files_present, model_version_status

        from localmesh.runtime.external import external_for

        bench_results = bench_store.all()
        specialists = []
        for role, model in list(lineup.items()):
            # a role your own model server covers (--external) is shown as that model even while it is paused
            # for a GPU turn: suggesting a small download because the GPU looks full would be wrong
            configured = next((m for m in registry.by_role(role) if external_map and m.filename in external_map
                               and (not m.mmproj_filename or external_map[m.filename].vision(
                                   cached_only=not external_map[m.filename].healthy()))), None)
            if configured is not None:
                model = configured
            else:
                try:  # otherwise what is already on disk beats a download suggestion sized to the free VRAM
                    model = registry.select_best_model(role, cur_profile, prefer_available=True)
                except (RuntimeError, ValueError):
                    pass
            lineup[role] = model
            ext = external_map.get(model.filename) if configured is not None else (
                external_for(model, external_map) if external_map else None)
            served_by = ext.base_url if ext is not None else None
            downloaded = bool(served_by) or model_files_present(resolved_models_dir, model)
            version_status = model_version_status(resolved_models_dir, model) if downloaded and not served_by else None
            # the model a request really uses now: the best downloaded one, or the one measured to be better here
            try:
                in_use, in_use_reason = registry._select_with_reason(role, cur_profile, prefer_available=True)
            except (RuntimeError, ValueError):
                in_use, in_use_reason = model, None
            specialists.append(
                {
                    "role": role.value,
                    "model_id": model.id,
                    "name": model.name,
                    "params_b": model.params_b,
                    "quantization": model.quantization,
                    "est_memory_gb": model.estimated_memory_gb(cur_profile.use_gpu),
                    "ctx_size": model.ctx_size,
                    "downloaded": downloaded,
                    "filename": model.filename,
                    "parts": len(model.part_filenames()),
                    # set when another service keeps this model loaded (--external): LocalMesh sends requests there
                    "served_by": served_by,
                    # "outdated": the local file is an older upload than the version LocalMesh was tested with
                    "version_status": version_status,
                    "has_mmproj": bool(model.mmproj_filename),
                    # approximate download size (weights + projector) for the first-run wizard
                    "download_gb": round(float(model.est_ram_gb), 1),
                    # the specialists needed for everyday use; router/summarizer/vision are optional
                    "essential": role.value in {"coder", "reasoner", "writer"},
                    # measured on this machine by the model benchmark (None until it has run)
                    "bench": _bench_summary(bench_results.get(model.filename)),
                    "in_use_model_id": in_use.id,
                    "in_use_name": in_use.name,
                    "in_use_reason": in_use_reason,
                }
            )

        try:
            import shutil as _shutil

            resolved_models_dir.mkdir(parents=True, exist_ok=True)
            disk_free_gb = round(_shutil.disk_usage(resolved_models_dir).free / (1024**3), 1)
        except OSError:
            disk_free_gb = None

        return {
            "disk_free_gb": disk_free_gb,
            "models_dir": str(resolved_models_dir),
            "mode": "mock" if mock else "real",
            "backend": backend.__class__.__name__,
            "engine_installed": engine is not None,
            "engine_path": str(engine) if engine else None,
            "hardware": {
                "os_name": cur_profile.os_name,
                "cpu_arch": cur_profile.cpu_arch,
                "cpu_cores_physical": cur_profile.cpu_cores_physical,
                "cpu_cores_logical": cur_profile.cpu_cores_logical,
                "ram_total_gb": cur_profile.ram_total_gb,
                "ram_available_gb": cur_profile.ram_available_gb,
                "gpus": [g.model_dump() for g in cur_profile.gpus],
                "tier": int(cur_profile.tier),
                "tier_label": cur_profile.tier.label,
                "use_gpu": cur_profile.use_gpu,
                "safe_memory_budget_gb": cur_profile.safe_memory_budget_gb,
                "max_concurrent_models": cur_profile.recommended_max_concurrent_models,
            },
            "gpu_busy": _gpu_busy_payload(cur_profile),
            "gpu_status": None if mock else _gpu_status_payload(),
            "context_preset": state["context_preset"],
            "context_budget": state["context_budget"].model_dump(),
            "rpc_workers": list(getattr(backend, "rpc_workers", [])),
            "security": {
                "auth_enabled": bool(auth_token),
                "code_exec_enabled": allow_code_exec,
                "code_exec_isolation": _code_isolation,
                "origin_protection": True,
            },
            "specialists": specialists,
        }

    @app.get("/", response_class=HTMLResponse)
    def ui_home() -> HTMLResponse:
        index_file = _ui_index_path()
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))

    @app.get("/manifest.json")
    def pwa_manifest() -> Response:
        p = _ui_dir() / "manifest.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="manifest.json not found.")
        return Response(content=p.read_text(encoding="utf-8"), media_type="application/manifest+json; charset=utf-8")

    @app.get("/sw.js")
    def pwa_sw() -> Response:
        p = _ui_dir() / "sw.js"
        if not p.exists():
            raise HTTPException(status_code=404, detail="sw.js not found.")
        return Response(content=p.read_text(encoding="utf-8"), media_type="application/javascript; charset=utf-8")

    @app.get("/assets/{filename}")
    def ui_asset(filename: str) -> Response:
        if filename not in _ALLOWED_UI_ASSETS:
            raise HTTPException(status_code=404, detail="Asset not found.")
        asset_path = _ui_dir() / filename
        if not asset_path.exists():
            raise HTTPException(status_code=404, detail="Asset not found.")
        media_type = _ALLOWED_UI_ASSETS[filename]
        if media_type.startswith("image/png"):
            return Response(content=asset_path.read_bytes(), media_type=media_type)
        return Response(content=asset_path.read_text(encoding="utf-8"), media_type=media_type)

    @app.get("/health")
    def health() -> dict:
        cur_profile = state["profile"]
        pool_stats = state["pool"].stats()
        loaded_ids = list(pool_stats.loaded_model_ids)
        loaded_roles: list[str] = []
        for mid in loaded_ids:
            try:
                role_val = registry.get(mid).role.value
                if role_val not in loaded_roles:
                    loaded_roles.append(role_val)
            except KeyError:
                continue
        live = HardwareProfiler.live_telemetry()
        gpu_util = live.gpus[0].util_pct if live.gpus else live.cpu_pct
        vram_free = (
            round(max(0.0, live.gpus[0].vram_total_gb - live.gpus[0].vram_used_gb), 2)
            if live.gpus
            else round(max(0.0, pool_stats.memory_budget_gb - pool_stats.used_memory_gb), 2)
        )
        with active_jobs_lock:
            cur_jobs = int(state["active_jobs"])
        return {
            "status": "ok",
            "tier": cur_profile.tier.label,
            "tier_level": int(cur_profile.tier),
            "safe_memory_budget_gb": cur_profile.safe_memory_budget_gb,
            "use_gpu": cur_profile.use_gpu,
            "backend": backend.__class__.__name__,
            "mock": mock,
            "loaded_models": loaded_ids,
            "loaded_roles": loaded_roles,
            "active_jobs": cur_jobs,
            "queued_requests": sum(q["waiting"] for q in state["pool"].queue_depth().values()),
            "gpu_util_pct": gpu_util,
            "vram_free_gb": vram_free,
            # who holds the shared GPU: the external LLM's label, a neighbour's name (e.g. "flux"), or None
            "turn": (_gpu_status_payload() or {}).get("holder"),
            # brokered services: /v1/images/generations (FLUX worker) and /v1/audio/* (Speaches)
            "variant": {"available": bool(alt_filenames), "default": "alt" if alt_default["on"] and alt_filenames else "main"},
            "media": {"images": images is not None, "speech": speech is not None,
                      "video": gov is not None and "video" in gov.tenants},
        }

    @app.get("/api/metrics/dashboard")
    def metrics_dashboard(hours: float = 24.0) -> dict:
        """Everything the dashboard draws: per-model summary, speed over time, and slowdowns after engine updates."""
        hours = max(1.0, min(hours, 24.0 * 30))
        if metrics is None:
            return {"available": False, "hours": hours, "models": [], "series": [], "alerts": [], "problems": []}
        summary = metrics.summary(hours=hours)
        ts = metrics.timeseries(hours=hours, buckets=24)
        return {**summary, "available": True, "series": ts["series"], "start": ts["start"],
                "alerts": metrics.speed_alerts()}

    @app.get("/api/metrics")
    def metrics_summary(hours: float = 24.0) -> dict:
        """Per-model speed, waits, errors and notices over the last `hours` (max 90 days)."""
        if metrics is None:
            return {"hours": hours, "generations": 0, "models": [], "problems": [], "available": False}
        return {**metrics.summary(hours=max(0.1, min(hours, 24.0 * 90))), "available": True}

    @app.get("/api/system")
    def system_info() -> dict:
        from localmesh import build_info

        return {**_build_system_payload(), "build": build_info()}

    @app.post("/api/models/import-local")
    def import_local_models() -> dict:
        from localmesh.runtime.local_import import discover_and_link_local_models

        report = discover_and_link_local_models(registry, models_dir=resolved_models_dir)
        return {
            "report": report,
            "system": _build_system_payload(),
        }

    # ---- Custom models: any public GGUF from Hugging Face, added next to the bundled catalog ----
    from localmesh.registry import custom as custom_mod

    def _custom_payload() -> dict:
        from localmesh.runtime.local_import import model_files_present

        results = bench_store.all()
        cur = state["profile"]
        items = []
        for m in registry.models:
            if m.family != custom_mod.CUSTOM_FAMILY:
                continue
            items.append(
                {
                    "model_id": m.id, "name": m.name, "role": m.role.value, "hf_repo": m.hf_repo, "filename": m.filename,
                    "parts": len(m.part_filenames()), "quantization": m.quantization, "params_b": m.params_b,
                    "est_memory_gb": m.estimated_memory_gb(cur.use_gpu),
                    "fits": m.estimated_memory_gb(cur.use_gpu) <= cur.safe_memory_budget_gb,
                    "downloaded": (not mock) and model_files_present(resolved_models_dir, m),
                    "bench": _bench_summary(results.get(m.filename)),
                }
            )
        return {"models": items, "roles": list(custom_mod.CUSTOM_ROLES)}

    def _hf_files(source: str) -> tuple[str, Optional[str], list[dict]]:
        try:
            repo, path = custom_mod.parse_hf_source(source)
            return repo, path, custom_mod.list_repo_ggufs(repo)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except _httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face: {exc}") from exc

    @app.get("/api/models/custom")
    def custom_models_list() -> dict:
        return _custom_payload()

    @app.post("/api/models/custom/inspect")
    def custom_models_inspect(req: CustomModelInspectRequest, request: Request = None) -> dict:
        """List the GGUF files of a Hugging Face repository with size and whether each fits this machine."""
        _require_admin(request)
        repo, path, files = _hf_files(req.source)
        cur = state["profile"]
        out = []
        for f in files:
            size_gb = f["size_bytes"] / (1024**3)
            est = round(size_gb * 1.05 + 1.5, 1)
            out.append({"path": f["path"], "size_gb": round(size_gb, 2), "parts": f["parts"], "est_memory_gb": est,
                        "fits": est <= cur.safe_memory_budget_gb, "selected": path is not None and f["path"] == path})
        fitting = [f for f in out if f["fits"]]
        if fitting and not any(f["selected"] for f in out):
            # suggest the usual balance: Q4_K_M when it fits, else the largest file that fits. When nothing fits
            # nothing is suggested: the smallest file of a repository is often a helper, not a model.
            pick = next((f for f in fitting if "q4_k_m" in f["path"].lower()), None) or fitting[-1]
            pick["selected"] = True
        return {"repo": repo, "files": out, "budget_gb": cur.safe_memory_budget_gb}

    @app.post("/api/models/custom")
    def custom_models_add(req: CustomModelAddRequest, request: Request = None) -> dict:
        """Add a GGUF from Hugging Face as an opt-in model for the given roles (download it afterwards as usual)."""
        _require_admin(request)
        repo, link_path, files = _hf_files(req.source)
        path = (req.path or link_path or "").strip()
        match = next((f for f in files if f["path"] == path), None)
        if match is None:
            raise HTTPException(status_code=400, detail="That file is not a GGUF model of the repository.")
        try:
            specs = custom_mod.build_custom_specs(repo, match["path"], match["size_bytes"], req.roles, registry)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        added = [s for s in specs if registry.add_model(s)]
        if added and not mock:
            custom_mod.save_custom_specs([m for m in registry.models if m.family == custom_mod.CUSTOM_FAMILY])
        return {**_custom_payload(), "added": [s.id for s in added]}

    @app.delete("/api/models/custom/{model_id}")
    def custom_models_remove(model_id: str, request: Request = None) -> dict:
        """Remove a custom model from the catalog (its file stays on disk until deleted from the disk list)."""
        _require_admin(request)
        try:
            spec = registry.get(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}") from exc
        if spec.family != custom_mod.CUSTOM_FAMILY:
            raise HTTPException(status_code=400, detail="Only custom models can be removed.")
        if model_id in state["pool"].stats().loaded_model_ids:
            state["pool"]._evict_stale(model_id)
        registry.remove_model(model_id)
        if not mock:
            custom_mod.save_custom_specs([m for m in registry.models if m.family == custom_mod.CUSTOM_FAMILY])
        return _custom_payload()

    @app.get("/api/models/disk")
    def list_disk_models() -> dict:
        catalog_files: dict[str, list[str]] = {}
        for m in registry.models:
            for part in m.part_filenames():  # every part of a split GGUF belongs to the model, not just the first
                catalog_files.setdefault(part, []).append(m.id)
            local_mm = m.local_mmproj_filename()
            if local_mm:
                catalog_files.setdefault(local_mm, []).append(m.id)

        items: list[dict[str, Any]] = []
        total_bytes = 0
        if resolved_models_dir.exists():
            for p in sorted(resolved_models_dir.iterdir(), key=lambda x: x.name.lower()):
                if not p.is_file():
                    continue
                if not (p.name.endswith(".gguf") or p.name.endswith(".part")):
                    continue
                sz = p.stat().st_size
                total_bytes += sz
                linked_ids = catalog_files.get(p.name, [])
                items.append(
                    {
                        "filename": p.name,
                        "size_gb": round(sz / (1024**3), 2),
                        "size_mb": round(sz / (1024**2), 1),
                        "in_catalog": bool(linked_ids),
                        "model_ids": linked_ids,
                    }
                )
        items.sort(key=lambda x: (x["in_catalog"], -x["size_mb"]))
        return {
            "models_dir": str(resolved_models_dir),
            "total_gb": round(total_bytes / (1024**3), 2),
            "files": items,
        }

    @app.delete("/api/models/disk/{filename}")
    def delete_disk_model(filename: str, request: Request = None) -> dict:
        _require_admin(request)
        if not filename or Path(filename).name != filename or ".." in filename or "/" in filename or "\\" in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        if not (filename.endswith(".gguf") or filename.endswith(".part")):
            raise HTTPException(status_code=400, detail="Only .gguf and .part model files can be deleted.")
        target = resolved_models_dir / filename
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Model file '{filename}' not found.")

        # Unload any active model in VRAM before deleting to avoid file locks on Windows
        state["pool"].unload_all()
        from localmesh.runtime.gguf_meta import sha256_sidecar, split_part_names

        # a split GGUF is one model: deleting any part removes all of them
        names = split_part_names(filename) if filename.endswith(".gguf") else [filename]
        size_bytes = 0
        for name in names:
            part = resolved_models_dir / name
            if part.is_file():
                size_bytes += part.stat().st_size
                part.unlink()
            sha256_sidecar(part).unlink(missing_ok=True)
        return {
            "status": "deleted",
            "filename": filename,
            "freed_gb": round(size_bytes / (1024**3), 2),
        }

    @app.post("/api/tier")
    def switch_tier(req: TierSwitchRequest) -> dict:
        new_tier = HardwareTier(req.tier) if req.tier is not None else None
        # Unload our own models first: the budget follows the VRAM that is free once they are gone.
        state["pool"].unload_all()
        if not mock:
            time.sleep(1.0)
        _install_profile(_reserve_for_external(HardwareProfiler.detect(override_tier=new_tier)))
        return _build_system_payload()

    def _install_profile(new_profile) -> None:
        state["profile"] = new_profile
        state["pool"] = _new_pool(new_profile)
        state["pipeline"] = CollaborationPipeline(
            registry,
            new_profile,
            state["pool"],
            mesh=state["mesh"],
            mcp_client=mcp_mgr,
            allow_code_exec=allow_code_exec,
            external_waiter=_wait_for_external,
            html_smoke_test=_html_smoke,
            metrics_hook=_record_metric,
        )
        new_budget = _context_budget_for(new_profile, state["context_preset"])
        state["context_budget"] = new_budget
        memory.apply_budget(
            max_turns=new_budget.max_turns,
            max_history_chars=new_budget.max_history_chars,
            max_doc_chars=new_budget.max_doc_chars,
        )

    def _ensure_external_reservation() -> None:
        """The external server came (back) up after the budget was measured: shrink the budget and unload our
        own models, which would otherwise share its VRAM. Skipped while a request is running."""
        cur = state["profile"]
        fixed = _reserve_for_external(cur)
        if fixed is cur:
            return
        with active_jobs_lock:
            if state["active_jobs"] > 0:
                return
        state["pool"].unload_all()
        _install_profile(fixed)

    @app.post("/api/context")
    def switch_context_preset(req: ContextConfigRequest) -> dict:
        state["context_preset"] = req.preset
        if hasattr(backend, "context_preset"):
            backend.context_preset = req.preset
        state["pool"].unload_all()
        new_budget = _context_budget_for(state["profile"], req.preset)
        state["context_budget"] = new_budget
        memory.apply_budget(
            max_turns=new_budget.max_turns,
            max_history_chars=new_budget.max_history_chars,
            max_doc_chars=new_budget.max_doc_chars,
        )
        return _build_system_payload()

    # ---- Download manager: one job per GGUF file, survives page reloads, resumable, cancellable ----
    download_jobs: dict[str, dict[str, Any]] = {}
    download_jobs_lock = threading.Lock()

    def _job_view(job: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in job.items() if k not in {"cancel", "thread", "_samples"}}

    def _start_download_job(model) -> dict[str, Any]:
        key = model.filename  # roles sharing a GGUF share the job (and the .part file)
        with download_jobs_lock:
            job = download_jobs.get(key)
            if job is not None and job["status"] == "running":
                job["model_ids"] = sorted(set(job["model_ids"]) | {model.id})
                return job
            job = {
                "key": key,
                "model_id": model.id,
                "model_ids": [model.id],
                "status": "running",
                "bytes_done": 0,
                "bytes_total": 0,
                "speed_bps": 0.0,
                "eta_s": None,
                "error": None,
                "started_at": time.time(),
                "updated_at": time.time(),
                "cancel": threading.Event(),
                "_samples": [],
            }
            download_jobs[key] = job

        def _progress(done: int, total: int) -> None:
            now = time.time()
            samples = job["_samples"]
            samples.append((now, done))
            while samples and now - samples[0][0] > 5.0:  # 5 s sliding window for a stable speed
                samples.pop(0)
            if len(samples) >= 2 and samples[-1][0] > samples[0][0]:
                job["speed_bps"] = round((samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]), 1)
            job["bytes_done"], job["bytes_total"], job["updated_at"] = done, total, now
            if job["speed_bps"] > 0 and total > done:
                job["eta_s"] = round((total - done) / job["speed_bps"])

        def _run() -> None:
            try:
                dl = download_model(model, models_dir=resolved_models_dir, progress_callback=_progress, cancel_event=job["cancel"])
                job["status"] = "done"
                job["already_downloaded"] = dl.already_downloaded
                job["size_mb"] = round(dl.size_bytes / (1024**2), 1)
            except DownloadCancelled:
                job["status"] = "cancelled"
            except Exception as exc:
                job["status"] = "error"
                job["error"] = str(exc)
            finally:
                job["updated_at"] = time.time()
                job["eta_s"] = None

        job["thread"] = threading.Thread(target=_run, daemon=True)
        job["thread"].start()
        return job

    @app.get("/api/models/downloads")
    def list_downloads() -> dict:
        """Running and recent downloads (the UI re-attaches to these after a reload)."""
        with download_jobs_lock:
            return {"downloads": [_job_view(j) for j in download_jobs.values()]}

    @app.post("/api/models/downloads/{model_id}/cancel")
    def cancel_download(model_id: str, request: Request = None) -> dict:
        _require_admin(request)
        with download_jobs_lock:
            jobs = [j for j in download_jobs.values() if model_id in j["model_ids"] and j["status"] == "running"]
        for j in jobs:
            j["cancel"].set()
        return {"status": "ok", "cancelled": len(jobs)}

    @app.post("/api/models/pull")
    def pull_model_stream(req: PullModelRequest, request: Request = None) -> StreamingResponse:
        """Start (or attach to) the download of a model and stream its progress as SSE."""
        _require_admin(request)
        try:
            model = registry.get(req.model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown model: {req.model_id}") from exc
        job = _start_download_job(model)

        def _gen() -> Iterator[str]:
            last = None
            while True:
                status = job["status"]
                done, total = job["bytes_done"], job["bytes_total"]
                pct = int(done * 100 / total) if total else 0
                snapshot = (status, pct, int(done / (1024**2)))
                if status == "running" and snapshot != last:
                    last = snapshot
                    yield _format_sse(
                        "progress",
                        {
                            "model_id": model.id,
                            "percent": pct,
                            "mb_done": round(done / (1024**2), 1),
                            "mb_total": round(total / (1024**2), 1),
                            "speed_mbps": round(job["speed_bps"] / (1024**2), 2),
                            "eta_s": job["eta_s"],
                        },
                    )
                if status == "done":
                    yield _format_sse(
                        "done",
                        {"model_id": model.id, "already_downloaded": job.get("already_downloaded", False), "size_mb": job.get("size_mb", 0)},
                    )
                    return
                if status in {"error", "cancelled"}:
                    msg = job["error"] or "Download cancelled (it will resume where it stopped)."
                    yield _format_sse("error", {"model_id": model.id, "message": msg, "cancelled": status == "cancelled"})
                    return
                if status == "running" and snapshot == last:
                    yield ": keepalive\n\n" if int(time.time()) % 5 == 0 else ""
                time.sleep(0.5)

        return StreamingResponse((c for c in _gen() if c), media_type="text/event-stream")

    @app.get("/api/mesh")
    def mesh_status() -> dict:
        coord: MeshCoordinator = state["mesh"]
        probed = coord.probe_all() if coord.peers else []
        rpc_workers_cur = list(getattr(backend, "rpc_workers", []))
        rpc_sup = bool(backend.supports_rpc()) if hasattr(backend, "supports_rpc") else False
        advice = recommend_mesh_setup(
            state["profile"],
            probed,
            rpc_workers=rpc_workers_cur,
            rpc_supported=rpc_sup,
            registry=registry,
        )
        return {
            "enabled": bool(coord.peers),
            "preferred_node": coord.preferred_node,
            "peers": [p.model_dump() for p in probed],
            "advice": advice.model_dump(),
        }

    @app.get("/api/mesh/advice")
    def mesh_advice() -> dict:
        coord: MeshCoordinator = state["mesh"]
        probed = coord.probe_all() if coord.peers else []
        rpc_workers_cur = list(getattr(backend, "rpc_workers", []))
        rpc_sup = bool(backend.supports_rpc()) if hasattr(backend, "supports_rpc") else False
        return recommend_mesh_setup(
            state["profile"],
            probed,
            rpc_workers=rpc_workers_cur,
            rpc_supported=rpc_sup,
            registry=registry,
        ).model_dump()

    @app.get("/api/mesh/discover")
    def mesh_discover() -> dict:
        found = discover_all_peers(timeout_s=1.2)
        mine = local_addresses()
        # never offer this very node as a peer (LAN scan also hears our own announcement)
        found = [p for p in found if not is_self_url(f"http://{p.host}:{p.port}", advertise_port, addresses=mine)]
        return {"discovered": [p.model_dump() for p in found]}

    @app.post("/api/mesh/peers")
    def mesh_add_peer(req: AddMeshPeerRequest, request: Request = None) -> dict:
        _require_owner(request)
        if is_self_url(req.url.strip(), advertise_port):
            raise HTTPException(status_code=400, detail="That address is this LocalMesh node itself, not another machine.")
        roles = [SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER]
        if req.roles:
            try:
                roles = [SpecialistRole(r.strip().lower()) for r in req.roles if r.strip()]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid specialist role: {exc}") from exc
        peer_obj = MeshPeer(
            name=req.name.strip(),
            url=req.url.strip(),
            engine=req.engine,
            tier=req.tier,
            roles=roles,
            model_map=req.model_map,
            api_key=req.api_key,
            enabled=True,
        )
        coord: MeshCoordinator = state["mesh"]
        coord.add_peer(peer_obj)
        try:
            coord.save_state(mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        health_res = coord.probe_peer(peer_obj)
        return {"status": "ok", "peer": health_res.model_dump()}

    @app.post("/api/mesh/preference")
    def mesh_set_preference(req: MeshPreferenceRequest, request: Request = None) -> dict:
        _require_admin(request)
        coord: MeshCoordinator = state["mesh"]
        pref = coord.set_preferred_node(req.preferred_node)
        try:
            coord.save_state(mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        return {"status": "ok", "preferred_node": pref}

    @app.get("/api/mesh/rpc")
    def mesh_rpc_status() -> dict:
        workers = list(getattr(backend, "rpc_workers", []))
        supported = bool(backend.supports_rpc()) if hasattr(backend, "supports_rpc") else False
        try:
            rpc_bin = find_rpc_server(resolved_bin_dir)
        except OSError:
            rpc_bin = None
        return {
            "workers": workers,
            "supported": supported,
            "rpc_server_installed": rpc_bin is not None,
        }

    @app.post("/api/mesh/rpc")
    def mesh_set_rpc_workers(req: RpcWorkersRequest, request: Request = None) -> dict:
        _require_owner(request)
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in req.workers:
            w = LlamaServerBackend.normalize_rpc_worker(raw) if raw and raw.strip() else ""
            if w and w not in seen:
                seen.add(w)
                cleaned.append(w)
        if hasattr(backend, "rpc_workers"):
            backend.rpc_workers = cleaned
            state["pool"].unload_all()
        supported = bool(backend.supports_rpc()) if hasattr(backend, "supports_rpc") else False
        return {"status": "ok", "workers": cleaned, "supported": supported}

    @app.delete("/api/mesh/peers/{peer_name}")
    def mesh_remove_peer(peer_name: str, request: Request = None) -> dict:
        _require_owner(request)
        coord: MeshCoordinator = state["mesh"]
        removed = coord.remove_peer(peer_name)
        if removed:
            try:
                coord.save_state(mesh_state_path)
            except Exception:
                _log.exception("could not save the mesh state")
        return {"status": "ok", "removed": removed, "preferred_node": coord.preferred_node}

    @app.post("/api/mesh/pair/start")
    def mesh_pair_start(request: Request = None) -> dict:
        _require_owner(request)  # a device token must not be able to mint itself a peer (or the owner's) token
        session = pairing_mgr.start_pairing()
        return session.model_dump()

    @app.post("/api/mesh/pair/confirm")
    def mesh_pair_confirm(req: PairConfirmRequest) -> dict:
        res = pairing_mgr.confirm_pin(req.pin, joiner=req.name)
        if res is None:
            raise HTTPException(status_code=401, detail="Invalid or expired pairing PIN.")
        return res

    @app.post("/api/mesh/pair/join")
    def mesh_pair_join(req: PairJoinRequest, request: Request = None) -> dict:
        """Joining side of PIN pairing: redeem the PIN shown on the remote node and store its token."""
        _require_owner(request)
        import httpx as _httpx

        base = req.url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        if is_self_url(base, advertise_port):
            raise HTTPException(status_code=400, detail="That address is this LocalMesh node itself, not another machine.")
        try:
            r = _httpx.post(f"{base}/api/mesh/pair/confirm", json={"pin": req.pin.strip(), "name": pairing_mgr.node_name},
                            timeout=6.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach {base}: {exc}") from exc
        if r.status_code != 200:
            detail = "Wrong or expired PIN." if r.status_code == 401 else f"Remote node answered HTTP {r.status_code}."
            raise HTTPException(status_code=400, detail=detail)
        data = r.json()
        name = (req.name or str(data.get("node_name") or "") or urlparse(base).hostname or "mesh-peer").strip()
        peer_obj = MeshPeer(
            name=name,
            url=base,
            engine="localmesh",
            tier=req.tier,
            api_key=data.get("token") or None,
            enabled=True,
        )
        coord: MeshCoordinator = state["mesh"]
        coord.add_peer(peer_obj)
        try:
            coord.save_state(mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        health_res = coord.probe_peer(peer_obj)
        return {"status": "ok", "peer": health_res.model_dump(), "authenticated": bool(peer_obj.api_key)}

    @app.get("/api/diagnostics")
    def diagnostics(request: Request = None) -> dict:
        live = HardwareProfiler.live_telemetry()
        pool_stats = state["pool"].stats()
        coord: MeshCoordinator = state["mesh"]
        local_entry = {
            "name": f"{live.hostname} (This Device)",
            "url": "local",
            "is_local": True,
            "online": True,
            "engine": backend.__class__.__name__,
            "latency_ms": 0.0,
            "hostname": live.hostname,
            "tier": int(state["profile"].tier),
            "tier_label": state["profile"].tier.label,
            "cpu_pct": live.cpu_pct,
            "ram_used_gb": live.ram_used_gb,
            "ram_total_gb": live.ram_total_gb,
            "disk_free_gb": live.disk_free_gb,
            "gpus": [g.model_dump() for g in live.gpus],
            "loaded_models": pool_stats.loaded_model_ids,
        }
        # A peer asking for our diagnostics must not trigger us to ask our peers (A<->B infinite recursion).
        is_peer_hop = bool(request is not None and request.headers.get(HOP_HEADER))
        remote_entries = coord.probe_all_diagnostics(timeout_s=2.0) if coord.peers and not is_peer_hop else []
        mesh_nodes = [local_entry, *remote_entries]
        online_nodes = [n for n in mesh_nodes if n.get("online")]
        total_ram = round(sum(float(n.get("ram_total_gb") or 0.0) for n in online_nodes), 1)
        total_vram = round(
            sum(float(g.get("vram_total_gb") or 0.0) for n in online_nodes for g in (n.get("gpus") or [])),
            1,
        )
        used_vram = round(
            sum(float(g.get("vram_used_gb") or 0.0) for n in online_nodes for g in (n.get("gpus") or [])),
            1,
        )
        return {
            "node": live.model_dump(),
            "loaded_models": pool_stats.loaded_model_ids,
            "pool_used_gb": pool_stats.used_memory_gb,
            "pool_budget_gb": pool_stats.memory_budget_gb,
            "mesh_nodes": mesh_nodes,
            "mesh_summary": {
                "online_nodes": len(online_nodes),
                "total_nodes": len(mesh_nodes),
                "total_ram_gb": total_ram,
                "total_vram_gb": total_vram,
                "used_vram_gb": used_vram,
                "preferred_node": coord.preferred_node,
            },
        }

    @app.post("/api/pool/unload")
    def unload_pool() -> dict:
        state["pool"].unload_all()
        return {"status": "ok", "loaded_models": [], "used_memory_gb": 0.0}

    @app.get("/api/app/update")
    def app_update_check() -> dict:
        return check_app_update().model_dump()

    @app.post("/api/app/update")
    def app_update_apply(request: Request = None) -> dict:
        _require_owner(request)
        res = apply_app_update()
        if not res.updated and "Could not" in res.message:
            raise HTTPException(status_code=500, detail=res.message)
        return res.model_dump()

    @app.get("/api/tools/blender")
    def blender_tool_status() -> dict:
        b = find_blender_binary()
        # "installed" means usable here: a node that does not allow Blender is skipped by peers looking for one
        return {"installed": b is not None and allow_blender, "found": b is not None, "allowed": allow_blender,
                "path": str(b) if b else None}

    @app.post("/api/tools/blender/run")
    def blender_tool_run(req: BlenderRunRequest, request: Request = None) -> dict:
        # Blender runs arbitrary Python (the AST check is a lint, not a sandbox): local or authenticated callers only.
        _require_admin(request)
        is_peer_hop = bool(request is not None and request.headers.get(HOP_HEADER))
        if find_blender_binary() is not None and not allow_blender and is_peer_hop:
            raise HTTPException(status_code=403, detail="Blender is installed on this node but not allowed "
                                                        "(start it with --allow-blender).")
        if find_blender_binary() is None or not allow_blender:
            if is_peer_hop:
                raise HTTPException(status_code=404, detail="Blender is not installed on this node.")
            # Proxy to an online LocalMesh peer that actually has Blender (e.g. GPU PC from a Mac).
            import httpx as _httpx

            coord: MeshCoordinator = state["mesh"]
            remote_errors: list[str] = []
            for peer in coord.peers:
                if peer.engine != "localmesh" or not peer.enabled:
                    continue
                if coord.preferred_node not in ("auto", "", None, peer.name):
                    continue
                headers = {**peer.auth_headers(), HOP_HEADER: "1"}
                try:
                    st = _httpx.get(f"{peer.base_url}/api/tools/blender", headers=headers, timeout=3.0)
                    if st.status_code != 200 or not st.json().get("installed"):
                        continue
                    r = _httpx.post(
                        f"{peer.base_url}/api/tools/blender/run",
                        headers=headers,
                        json=req.model_dump(),
                        timeout=120.0,
                    )
                except Exception as exc:
                    remote_errors.append(f"{peer.name}: {exc}")
                    continue
                if r.status_code == 200:
                    return r.json()
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = r.text[:300]
                # The peer ran the script and it failed: surface its real error instead of "not installed".
                raise HTTPException(status_code=r.status_code, detail=f"[{peer.name}] {detail}")
            msg = "Blender executable not found on this machine or on any reachable mesh peer."
            if remote_errors:
                msg += " Peer errors: " + "; ".join(remote_errors)
            raise HTTPException(status_code=404, detail=msg)
        res = run_blender_script(req.code)
        if res.blocked_reason:
            raise HTTPException(status_code=400, detail=res.blocked_reason)
        if not res.glb_base64 and not res.preview_png:
            err = (res.stderr or res.stdout or "Blender finished without producing a 3D GLB scene.").strip()[-400:]
            raise HTTPException(status_code=500, detail=err)
        artifacts: list[dict] = []
        if res.glb_base64:
            artifacts.append(
                {
                    "id": f"art-3d-{uuid.uuid4().hex[:6]}",
                    "kind": "model3d",
                    "title": "Blender 3D Scene (Interactive)",
                    "filename": req.filename if req.filename.endswith(".glb") else "scene.glb",
                    "language": "glb",
                    "content": res.glb_base64,
                }
            )
        if res.preview_png:
            artifacts.append(
                {
                    "id": f"art-img-{uuid.uuid4().hex[:6]}",
                    "kind": "image",
                    "title": "Blender Render Preview",
                    "filename": "render.png",
                    "language": "png",
                    "content": res.preview_png,
                }
            )
        return {
            "status": "ok",
            "elapsed_ms": res.elapsed_ms,
            "glb_size_bytes": res.glb_size_bytes,
            "artifacts": artifacts,
            "stdout": res.stdout,
        }

    @app.post("/api/engine/update")
    def update_engine(request: Request = None) -> dict:
        _require_owner(request)
        if mock:
            return {"status": "ok", "release_tag": "mock", "binary_path": "mock"}
        state["pool"].unload_all()
        cur_profile = state["profile"]
        prefer_cuda = any(g.vendor == "nvidia" for g in cur_profile.gpus)
        prefer_vulkan = any(g.vendor in {"amd", "intel"} for g in cur_profile.gpus) and not prefer_cuda
        try:
            res = install_llama_server(
                bin_dir=resolved_bin_dir,
                prefer_cuda=prefer_cuda,
                prefer_vulkan=prefer_vulkan,
                force=True,
            )
            return {
                "status": "ok",
                "release_tag": res.release_tag,
                "binary_path": str(res.binary_path),
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Engine update failed: {exc}") from exc

    @app.get("/api/profiles")
    def list_profiles() -> dict:
        return {"profiles": [p.model_dump() for p in WORK_PROFILES.values()]}

    @app.get("/api/sessions")
    def list_sessions() -> dict:
        if store is None:
            return {"sessions": []}
        return {"sessions": store.list_sessions(limit=25)}

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        if store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        data = store.get_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found.")
        # Rehydrate ConversationMemory turns + persisted uploaded files
        memory.clear(session_id)
        msgs = data["messages"]
        for i in range(0, len(msgs) - 1, 2):
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                memory.record_turn(session_id, msgs[i]["content"], msgs[i + 1]["content"])

        attached_files = []
        for fname, raw_content in store.load_session_files(session_id).items():
            doc = memory.add_document(session_id, fname, raw_content)
            attached_files.append({"name": doc.name, "size": doc.size_bytes})
        data["attached_files"] = attached_files
        return data

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        memory.clear(session_id)
        if store is not None:
            store.delete_session(session_id)
        return {"status": "ok", "session_id": session_id}

    @app.post("/api/session/compact")
    def compact_session(req: SessionResetRequest) -> dict:
        res = memory.compact_session(req.session_id, keep_recent=2)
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
            memory.add_image(req.session_id, req.filename, data_url)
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
                "size_bytes": len(raw_bytes),
                "ui_artifact": artifact.model_dump(),
            }
        try:
            extracted_text, kind = parse_binary_document(req.filename, raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        doc_name = req.filename if kind == "document" else (Path(req.filename).stem + ".csv")
        doc = memory.add_document(req.session_id, doc_name, extracted_text)
        if store is not None:
            try:
                store.save_session_file(req.session_id, doc_name, extracted_text)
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
            "size_bytes": len(raw_bytes),
            "ui_artifact": artifact.model_dump(),
        }

    @app.post("/api/upload")
    def upload_document(req: UploadDocumentRequest) -> dict:
        if len(req.content) > 250_000:
            raise HTTPException(status_code=413, detail="File too large (max 250 KB of text).")
        doc = memory.add_document(req.session_id, req.filename, req.content)
        if store is not None:
            try:
                store.save_session_file(req.session_id, req.filename, req.content)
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
            "size_bytes": doc.size_bytes,
            "ui_artifact": artifact.model_dump(),
        }

    @app.post("/api/session/rewind")
    def rewind_session(req: SessionResetRequest) -> dict:
        """Remove the last user/assistant exchange so Regenerate replaces it instead of appending."""
        with active_runs_lock:
            running = active_runs.get(req.session_id, {}).get("status") == "running"
        if running:
            raise HTTPException(status_code=409, detail="A response is still being generated for this chat.")
        memory.drop_last_turn(req.session_id)
        removed = 0
        if store is not None:
            try:
                removed = store.remove_last_exchange(req.session_id)
            except Exception:
                removed = 0
        return {"status": "ok", "removed_messages": removed}

    @app.post("/api/session/reset")
    def reset_session(req: SessionResetRequest) -> dict:
        memory.clear(req.session_id)
        return {"status": "ok", "session_id": req.session_id}

    @app.post("/api/run/cancel")
    def cancel_run(req: SessionResetRequest) -> dict:
        ev = active_cancels.get(req.session_id)
        if ev is not None:
            ev.set()
        return {"status": "ok", "session_id": req.session_id}

    @app.get("/api/run/status/{session_id}")
    def run_status(session_id: str) -> dict:
        with active_runs_lock:
            entry = active_runs.get(session_id)
            if entry is None:
                return {"status": "idle", "session_id": session_id}
            return {
                "session_id": entry.get("session_id", session_id),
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
            }

    @app.post("/api/run/stream")
    def stream_run(req: StreamRunRequest) -> StreamingResponse:
        _ensure_external_reservation()
        cancel_ev = threading.Event()
        run_entry: Optional[dict[str, Any]] = None
        if req.session_id:
            active_cancels[req.session_id] = cancel_ev
            run_entry = {
                "session_id": req.session_id,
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
            }
            with active_runs_lock:
                active_runs[req.session_id] = run_entry
                if len(active_runs) > 20:
                    removable = [
                        (k, v.get("started_at", 0.0))
                        for k, v in active_runs.items()
                        if k != req.session_id and v.get("status") != "running"
                    ]
                    removable.sort(key=lambda item: item[1])
                    for k, _ in removable[: len(active_runs) - 20]:
                        active_runs.pop(k, None)
        with active_jobs_lock:
            state["active_jobs"] += 1

        cleaned = threading.Event()

        def _cleanup() -> None:
            if cleaned.is_set():
                return
            cleaned.set()
            with active_jobs_lock:
                state["active_jobs"] = max(0, state["active_jobs"] - 1)
            if req.session_id and active_cancels.get(req.session_id) is cancel_ev:
                active_cancels.pop(req.session_id, None)

        # re-read per run: the external server may have come back (or gone) since startup
        budget = _context_budget_for(state["profile"], state["context_preset"]) if external_map else state["context_budget"]

        def _guarded() -> Iterator[str]:
            """A run that fails before its worker starts (bad role, web search, KB) must not stay "running" and
            keep the job counter up forever (that blocked rewind and the external-model reservation)."""
            try:
                yield from iter_pipeline_sse(
                    state["pipeline"],
                    req,
                    memory=memory,
                    store=store,
                    kb=kb,
                    token_budget=budget.handoff_token_budget,
                    default_max_tokens=budget.max_output_tokens,
                    cancel_event=cancel_ev,
                    on_finished=_cleanup,
                    run_state=run_entry,
                    run_state_lock=active_runs_lock,
                )
            except Exception as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
                _log.warning("run for session %s failed before it started: %s", req.session_id, detail)
                if run_entry is not None:
                    with active_runs_lock:
                        run_entry.update(status="error", error=str(detail))
                _cleanup()
                yield _format_sse("error", {"message": str(detail)})

        return StreamingResponse(
            _guarded(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # -- Ollama's API on top of the direct path (apps that only speak Ollama go through the governor too) ---
    from localmesh import ollama_api as _oll

    def _ollama_names() -> list[tuple[str, Any]]:
        from localmesh.runtime.external import _base_id

        seen: dict[str, Any] = {}
        for m in registry.models:
            if m.filename in external_map and (not m.explicit_only or m.filename in alt_filenames):
                seen.setdefault(m.id if m.explicit_only else _base_id(m.id), m)
        if not seen:  # no external server here: the role aliases still work
            for alias, role in _direct_role_aliases.items():
                try:
                    seen[alias] = registry.select_best_model(role, state["profile"], prefer_available=True)
                except (RuntimeError, ValueError):
                    continue
        return list(seen.items())

    @app.get("/api/version")
    def ollama_version() -> dict:
        return {"version": "0.40.0", "localmesh": __version__}

    #: the Ollama server whose models LocalMesh forwards (the first LOCALMESH_GPU_OLLAMA URL, or LOCALMESH_OLLAMA_URL)
    ollama_upstream = (os.environ.get("LOCALMESH_OLLAMA_URL") or (gpu_ollama[0] if gpu_ollama else "") or "").rstrip("/")

    def _is_localmesh_model(name: str) -> bool:
        base = _oll.strip_tag(name)
        return any(base == n for n, _ in _ollama_names()) or not ollama_upstream

    def _ollama_lease_error() -> Optional[JSONResponse]:
        """Same rules as a chat: another program's GPU lock or a working holder answer 503 gpu_turn at once."""
        if gov is None or "ollama" not in gov.tenants:
            return None
        outsider = gov.foreign_lock()
        if outsider:
            return _openai_upstream_response(_UpstreamError(503, "The GPU is in use by another program.", err_type="gpu_turn",
                                                            extra={"holder": outsider.split()[0][:40], "retry_after_s": 300}))
        if gov.holder not in (None, "ollama") and gov.holder_busy():
            retry = 300 if gov.holder == "video" else 30 if gov.holder in ("llm", "llm-alt") else 60
            return _openai_upstream_response(_UpstreamError(503, f"The GPU is in use by {gov.holder}. Retry in about {retry} s.",
                                                            err_type="gpu_turn", extra={"holder": gov.holder, "retry_after_s": retry}))
        return None

    def _ollama_forward(method: str, path: str, body: Optional[dict], *, gpu: bool, stream: bool) -> Any:
        """Pass a request to Ollama unchanged; GPU work first takes an 'ollama' lease from the governor."""
        if not ollama_upstream:
            return JSONResponse(status_code=404, content={"error": "no Ollama server is configured on this node"})
        leased = False
        if gpu and gov is not None and "ollama" in gov.tenants:
            err = _ollama_lease_error()
            if err is not None:
                return err
            gov.acquire("ollama", timeout_s=900)
            leased = True

        def done() -> None:
            if leased:
                gov.release("ollama")

        url = f"{ollama_upstream}{path}"
        try:
            if stream:
                client = _httpx.Client(timeout=_gen_timeout)
                req = client.build_request(method, url, json=body)
                resp = client.send(req, stream=True)

                def relay() -> Iterator[bytes]:
                    try:
                        yield from resp.iter_raw()
                    finally:
                        resp.close()
                        client.close()
                        done()

                return StreamingResponse(relay(), status_code=resp.status_code,
                                         media_type=resp.headers.get("content-type", "application/x-ndjson"))
            r = _httpx.request(method, url, json=body, timeout=_gen_timeout)
            done()
            return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))
        except _httpx.HTTPError as exc:
            done()
            return JSONResponse(status_code=502, content={"error": f"Ollama at {ollama_upstream} is not reachable: {exc}"})

    @app.get("/api/tags")
    def ollama_tags() -> dict:
        models = [_oll.tag_entry(f"{name}:latest", spec) for name, spec in _ollama_names()]
        if ollama_upstream:  # plus Ollama's own models, forwarded through the governor
            try:
                theirs = _httpx.get(f"{ollama_upstream}/api/tags", timeout=5.0).json().get("models", [])
                mine = {m["name"] for m in models}
                models += [m for m in theirs if m.get("name") not in mine]
            except (_httpx.HTTPError, ValueError):
                pass
        return {"models": models}

    @app.get("/api/ps")
    def ollama_ps() -> Any:
        return _ollama_forward("GET", "/api/ps", None, gpu=False, stream=False)

    @app.post("/api/pull")
    def ollama_pull(body: dict, request: Request = None) -> Any:
        return _ollama_forward("POST", "/api/pull", body, gpu=False, stream=bool(body.get("stream", True)))

    @app.delete("/api/delete")
    def ollama_delete(body: dict, request: Request = None) -> Any:
        return _ollama_forward("DELETE", "/api/delete", body, gpu=False, stream=False)

    @app.post("/api/generate")
    def ollama_generate(body: dict) -> Any:
        unload_only = str(body.get("keep_alive")) in {"0", "0s"} and not body.get("prompt")
        return _ollama_forward("POST", "/api/generate", body, gpu=not unload_only, stream=bool(body.get("stream", True)) and not unload_only)

    @app.post("/api/embed")
    def ollama_embed(body: dict) -> Any:
        return _ollama_forward("POST", "/api/embed", body, gpu=True, stream=False)

    @app.post("/api/show")
    def ollama_show(body: dict) -> Any:
        if not _is_localmesh_model(str(body.get("model") or body.get("name") or "")):
            return _ollama_forward("POST", "/api/show", body, gpu=False, stream=False)
        name = _oll.strip_tag(str(body.get("model") or body.get("name") or ""))
        spec = _named_spec(name) or dict(_ollama_names()).get(name)
        if spec is None:
            return JSONResponse(status_code=404, content={"error": f"model '{name}' not found"})
        ctx = spec.ctx_size
        srv = external_map.get(spec.filename)
        if srv is not None:
            try:
                ctx = srv.ctx_size() or ctx
            except Exception:
                pass
        entry = _oll.tag_entry(name, spec)
        return {"details": entry["details"], "model_info": {"general.architecture": spec.family, f"{spec.family}.context_length": ctx},
                "capabilities": ["completion", "tools"] + (["vision"] if spec.mmproj_filename else []) + ["thinking"]}

    @app.post("/api/chat")
    def ollama_chat(body: dict) -> Any:
        """Ollama /api/chat: NDJSON stream by default, tools, images, think; same 503 gpu_turn as /v1."""
        t0 = time.perf_counter()
        name = str(body.get("model") or "")
        if name and not _is_localmesh_model(name):  # an Ollama model: forwarded unchanged, through the governor
            return _ollama_forward("POST", "/api/chat", body, gpu=True, stream=bool(body.get("stream", True)))
        model_name = _oll.strip_tag(name) or "localmesh-coder"
        messages = _oll.messages_to_openai(body.get("messages") or [])
        if not messages:
            return JSONResponse(status_code=400, content={"error": "messages is required"})
        has_images = _has_images(messages)
        turn = _gpu_turn(model_name, has_images)
        if turn is not None:
            return _openai_upstream_response(turn)
        model_spec = _resolve_direct_model(model_name, has_images)
        thinking, effort = _oll.think_setting(body.get("think"))
        extra, max_tokens, temperature, stop = _oll.options_to_extra(body.get("options"), body.get("format"))
        if effort:
            extra["reasoning_effort"] = effort
        payload = _build_direct_payload(model_spec, messages, max_tokens=max_tokens, temperature=temperature,
                                        tools=body.get("tools") or None, tool_choice=None, stop=stop,
                                        thinking=bool(thinking), extra=extra, default_system=False, default_temperature=0.2)
        try:
            if body.get("stream", True):
                chunks = _open_stream(_direct_stream(model_spec, payload))

                def lines() -> Iterator[str]:
                    try:
                        yield from _oll.chat_stream(chunks, name or model_name, t0)
                    except _UpstreamError as exc:
                        yield json.dumps({"error": exc.message}) + "\n"

                return StreamingResponse(lines(), media_type="application/x-ndjson")
            data = _direct_completion(model_spec, payload)
        except _UpstreamError as exc:
            return _openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})
        return _oll.chat_response(data, name or model_name, t0)

    @app.get("/v1/models")
    def list_models() -> dict:
        now = int(time.time())
        data = [{"id": "localmesh-auto", "object": "model", "created": now, "owned_by": "localmesh"}]
        # Direct single-model aliases for IDEs / agents (full history, tools, streaming)
        for alias in ("localmesh-coder", "localmesh-writer", "localmesh-reasoner", "localmesh-vision"):
            data.append({"id": alias, "object": "model", "created": now, "owned_by": "localmesh"})
        for m in registry.models:
            if m.explicit_only and m.filename not in alt_filenames:
                continue  # an alternate variant is listed only where the governor can swap it in
            data.append({"id": m.id, "object": "model", "created": now, "owned_by": m.hf_repo})
        if speech is not None:  # lets another LocalMesh use this one as its speech server
            for m in speech.models():
                if m.get("task") in {"automatic-speech-recognition", "text-to-speech"}:
                    data.append({"id": m["id"], "object": "model", "created": now, "owned_by": "speaches", "task": m["task"]})
        return {"object": "list", "data": data}

    # ------------------------------------------------------------------------------------------
    # OpenAI / Anthropic compatible endpoints
    #
    # Two execution modes:
    #   * pipeline: `localmesh-auto` (or legacy `role:<name>`) with a single user turn and no tools
    #               -> the multi-specialist pipeline (router, hand-off, canvas artifacts).
    #   * direct:   anything an IDE/agent sends (tools, multi-turn history, other model names)
    #               -> the full conversation, tools and streaming go straight to ONE local model
    #                  (the coder by default) through llama-server's OpenAI endpoint.
    # ------------------------------------------------------------------------------------------

    import httpx as _httpx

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
            return registry.get(model_name)
        except KeyError:
            pass
        from localmesh.runtime.external import _base_id

        same = [m for m in registry.models if _base_id(m.id) == model_name.lower()]
        if not same:
            return None
        return next((m for m in same if m.role == SpecialistRole.CODER), same[0])

    def _gpu_turn(model_name: str, has_images: bool) -> Optional[_UpstreamError]:
        """When the external server this request needs is paused for another job's GPU turn (e.g. Qwen4
        stopped while FLUX renders): an error the client can recognise, instead of loading a local stand-in
        into a GPU that is busy anyway."""
        if not external_map:
            return None
        if gov is not None:
            outsider = gov.foreign_lock()
            if outsider:
                label = next(iter(external_map.values())).label
                who = outsider.split()[0][:40]
                return _UpstreamError(503, f"The GPU is in use by another program ({who}), so {label} is paused.",
                                      err_type="gpu_turn", extra={"holder": who, "model": label, "retry_after_s": 300})
            spec = _named_spec(model_name)
            if (spec is not None and spec.filename in alt_filenames) or (alt_default["on"] and alt_filenames and not has_images):
                return None  # the alternate model: the lease waits for the chat model to finish and swaps it in
            holder = gov.holder
            if holder == "llm-alt" and gov.holder_busy():
                # the alternate model is answering: short retry (the bridge retries by itself up to 30 s)
                label = next(iter(external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by the alternate model, so {label} is paused. Retry in about 30 s.",
                                      err_type="gpu_turn", extra={"holder": "llm-alt", "model": label, "retry_after_s": 30})
            if holder != "llm" and holder is not None and gov.holder_busy():
                # another job is working on the card: say so at once (the phone shows "Omen busy")
                retry = 300 if holder == "video" else 60
                label = next(iter(external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by {holder}, so {label} is paused. Retry in about {retry} s.",
                                      err_type="gpu_turn", extra={"holder": holder, "model": label, "retry_after_s": retry})
            try:
                _governor_bring_llm()  # idle holder: switch now (about a minute) and serve the request
            except _gg.GpuBusy as exc:
                return _UpstreamError(503, str(exc), err_type="gpu_turn", extra={"holder": gov.holder or "other", "retry_after_s": 60})
            return None
        from localmesh.runtime.external import paused_server_for_role

        named = _named_spec(model_name)
        srv = None
        if named is not None:
            cand = external_map.get(named.filename)
            srv = cand if cand is not None and cand.paused() else None
        else:
            role = SpecialistRole.VISION if has_images else _direct_role_aliases.get(model_name, SpecialistRole.CODER)
            found = paused_server_for_role(role, registry, external_map)
            srv = found[0] if found else None
        if srv is None:
            return None
        if _claim_gpu_for_chat() and srv.wait_until_ready(_CLAIM_WAIT_S):
            return None  # the neighbour unloaded and the model is back: serve the request
        status = _gpu_status_payload() or {}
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
        return next((m for m in registry.models if m.filename in alt_filenames), None)

    def _resolve_direct_model(model_name: str, has_images: bool):
        spec = _resolve_direct_model_main(model_name, has_images)
        if alt_default["on"] and not has_images and spec is not None and spec.filename in external_map \
                and spec.filename not in alt_filenames:
            alt = _alt_spec()
            if alt is not None:
                return alt  # the owner switched API clients to the alternate model
        return spec

    def _resolve_direct_model_main(model_name: str, has_images: bool):
        cur_profile = state["profile"]
        spec = _named_spec(model_name)
        if spec is not None and has_images and not spec.mmproj_filename:
            # images for a named model: its own vision entry when that one can run (e.g. Qwen4 with its projector)
            avail = registry.availability
            twin = next((m for m in registry.models if m.filename == spec.filename and m.role == SpecialistRole.VISION
                         and (avail is None or avail(m))), None)
            if twin is not None:
                return twin
        if spec is None:
            role = _direct_role_aliases.get(model_name)
            if role is None:
                role = SpecialistRole.VISION if has_images else SpecialistRole.CODER
            spec = registry.select_best_model(role, cur_profile, prefer_available=True)
        if has_images and not spec.mmproj_filename:
            spec = registry.select_best_model(SpecialistRole.VISION, cur_profile, prefer_available=True)
        return spec

    def _has_images(messages: list[dict[str, Any]]) -> bool:
        for m in messages:
            content = m.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") in {"image_url", "input_image"} for part in content
            ):
                return True
        return False

    def _default_max_output() -> int:
        budget = _context_budget_for(state["profile"], state["context_preset"]) if external_map else state["context_budget"]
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
            gen = state["pool"].backend.generate(model_spec, "", str(payload["prompt"]), max_tokens=int(payload.get("max_tokens") or 512))
            return gen.content, gen.completion_tokens
        msgs = payload["messages"]
        system = "\n".join(flatten_text(m.get("content")) for m in msgs if m.get("role") == "system")
        last_user = next((flatten_text(m.get("content")) for m in reversed(msgs) if m.get("role") == "user"), "")
        gen = state["pool"].backend.generate(
            model_spec, system, last_user, max_tokens=int(payload.get("max_tokens") or 512)
        )
        return gen.content, gen.completion_tokens

    def _record_direct(model_spec, t0: float, *, usage: Optional[dict] = None, timings: Optional[dict] = None,
                       ttft_ms: float = 0.0, load_ms: float = 0.0, error: str = "") -> None:
        """Log a direct /v1 call (client-supplied messages, bypasses pool.generate) in the metrics store."""
        if _record_metric is None:
            return
        usage, timings = usage or {}, timings or {}
        total_ms = (time.perf_counter() - t0) * 1000
        n_out = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        tps = float(timings.get("predicted_per_second") or 0.0)
        if not tps and n_out and total_ms > ttft_ms:
            tps = n_out / max(0.001, (total_ms - ttft_ms) / 1000)
        external = bool(getattr(state["pool"].backend, "serves_externally", lambda m: False)(model_spec))
        _record_metric(
            model_id=model_spec.id, role=model_spec.role.value, source="external" if external else "local",
            prompt_tokens=int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0), completion_tokens=n_out,
            ttft_ms=ttft_ms or float(timings.get("prompt_ms") or 0.0), total_ms=total_ms,
            tokens_per_second=round(tps, 2), load_ms=load_ms, ok=not error, error=error,
        )

    def _raise_if_paused(model_spec) -> None:
        """The external server went away because a GPU turn started: say so rather than reloading."""
        srv = external_map.get(model_spec.filename) if external_map else None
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
        pool = state["pool"]
        with active_jobs_lock:
            state["active_jobs"] += 1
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
            with active_jobs_lock:
                state["active_jobs"] = max(0, state["active_jobs"] - 1)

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
        pool = state["pool"]
        with active_jobs_lock:
            state["active_jobs"] += 1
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
            with active_jobs_lock:
                state["active_jobs"] = max(0, state["active_jobs"] - 1)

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
        _ensure_external_reservation()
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
            CollaborationPipeline(registry, state["profile"], state["pool"], mesh=None,
                                  external_waiter=_wait_for_external, html_smoke_test=_html_smoke,
                                  metrics_hook=_record_metric)
            if explicit_roles is not None
            else state["pipeline"]
        )
        with active_jobs_lock:
            state["active_jobs"] += 1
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
                token_budget=state["context_budget"].handoff_token_budget,
            )
        finally:
            with active_jobs_lock:
                state["active_jobs"] = max(0, state["active_jobs"] - 1)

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

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        roles = [m["role"] for m in messages]
        max_tokens = req.max_completion_tokens or req.max_tokens

        extra_keys = set(req.model_extra or {})
        needs_direct = (
            any(m["role"] in {"system", "developer"} and flatten_text(m.get("content")) for m in messages)
            or _has_images(messages) or req.temperature is not None or bool(req.stop)
            or client_thinking(req.model_extra) is not None or bool(extra_keys & set(_DIRECT_PASSTHROUGH))
        )
        if _wants_pipeline(req.model, roles, bool(req.tools), needs_direct):
            user_messages = [flatten_text(m.get("content")) for m in messages if m["role"] == "user"]
            prompt = user_messages[-1] if user_messages else ""
            if not prompt.strip():
                return JSONResponse(status_code=400, content=openai_error("At least one non-empty user message is required."))
            if req.stream:
                chunks = _pipeline_stream_chunks(prompt, routing_prompt=None, model_name=req.model, max_tokens=max_tokens or 1024)
                return StreamingResponse(_openai_sse(chunks, req.model), media_type="text/event-stream", headers=_sse_headers)
            run_res = _pipeline_run(prompt, routing_prompt=None, model_name=req.model, max_tokens=max_tokens or 1024)
            prompt_tokens = sum(s.prompt_tokens for s in run_res.steps)
            completion_tokens = sum(s.completion_tokens for s in run_res.steps)
            cur_profile = state["profile"]
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": run_res.final_answer}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "localmesh_telemetry": {
                    "tier": cur_profile.tier.label,
                    "steps": [
                        {
                            "role": s.role.value,
                            "model_id": s.model_id,
                            "swap_time_ms": s.swap_time_ms,
                            "tokens_per_second": s.tokens_per_second,
                        }
                        for s in run_res.steps
                    ],
                    "total_swap_time_ms": run_res.total_swap_time_ms,
                    "peak_memory_gb": run_res.pool_stats.peak_memory_gb,
                },
            }

        has_images = _has_images(messages)
        turn = _gpu_turn(req.model, has_images)
        if turn is not None:
            return _openai_upstream_response(turn)
        model_spec = _resolve_direct_model(req.model, has_images)
        payload = _build_direct_payload(
            model_spec,
            messages,
            max_tokens=max_tokens,
            temperature=req.temperature,
            tools=req.tools,
            tool_choice=req.tool_choice,
            stop=req.stop,
            # reasoning is off unless the client asks for it (reasoning_effort, think, chat_template_kwargs)
            thinking=bool(client_thinking(req.model_extra)),
            extra=req.model_extra,
            default_system=req.model in _direct_role_aliases or req.model == "localmesh-auto",
            default_temperature=0.2,
        )
        try:
            if req.stream:
                chunks = _open_stream(_direct_stream(model_spec, payload))
                return StreamingResponse(_openai_sse(chunks, req.model), media_type="text/event-stream", headers=_sse_headers)
            data = _direct_completion(model_spec, payload)
        except _UpstreamError as exc:
            return _openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        data["model"] = req.model
        return data

    @app.post("/v1/completions")
    def text_completions(req: CompletionRequest) -> Any:
        """Legacy text completion (a raw prompt, no chat template): code completion in editors, FIM-less tools."""
        prompt = req.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1 or not isinstance(prompt[0], str):
                return JSONResponse(status_code=400, content=openai_error("Send one prompt string per request."))
            prompt = prompt[0]
        turn = _gpu_turn(req.model, False)
        if turn is not None:
            return _openai_upstream_response(turn)
        model_spec = _resolve_direct_model(req.model, False)
        payload: dict[str, Any] = {"model": model_spec.id, "prompt": prompt, "max_tokens": int(req.max_tokens or 256)}
        if req.temperature is not None:
            payload["temperature"] = float(req.temperature)
        if req.stop:
            payload["stop"] = req.stop
        extra = req.model_extra or {}
        for key in _DIRECT_PASSTHROUGH:
            if extra.get(key) is not None:
                payload[key] = extra[key]
        for key, value in model_spec.sampling.items():
            payload.setdefault(key, int(value) if key == "top_k" else value)
        try:
            if req.stream:
                chunks = _open_stream(_direct_stream(model_spec, payload, endpoint="completions"))
                return StreamingResponse(_openai_sse(chunks, req.model, object_name="text_completion"),
                                         media_type="text/event-stream", headers=_sse_headers)
            data = _direct_completion(model_spec, payload, endpoint="completions")
        except _UpstreamError as exc:
            return _openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        data["model"] = req.model
        return data

    response_store = ResponseStore()

    @app.post("/v1/responses")
    def create_response(req: ResponsesRequest) -> Any:
        """OpenAI Responses API (Agents SDK, Codex CLI): input items, function tools, previous_response_id, typed events."""
        request = req.model_dump(exclude_none=True)
        try:
            conversation: list[dict[str, Any]] = []
            if req.previous_response_id:
                prev = response_store.get(req.previous_response_id)
                if prev is None:
                    return JSONResponse(status_code=404, content=openai_error(
                        f"Response '{req.previous_response_id}' not found: LocalMesh keeps the last 200 responses in "
                        "memory only (a restart forgets them). Send the whole conversation as input instead.", status=404))
                conversation = list(prev[1])
            conversation += input_to_messages(req.input)
        except ResponsesInputError as exc:
            return JSONResponse(status_code=400, content=openai_error(str(exc)))
        messages = ([{"role": "system", "content": req.instructions}] if req.instructions else []) + conversation
        has_images = _has_images(messages)
        turn = _gpu_turn(req.model, has_images)
        if turn is not None:
            return _openai_upstream_response(turn)
        model_spec = _resolve_direct_model(req.model, has_images)
        extra: dict[str, Any] = dict(req.model_extra or {})
        if req.top_p is not None:
            extra["top_p"] = req.top_p
        if req.parallel_tool_calls is not None:
            extra["parallel_tool_calls"] = req.parallel_tool_calls
        response_format = text_format_to_chat(req.text)
        if response_format:
            extra["response_format"] = response_format
        effort = (req.reasoning or {}).get("effort")
        if effort:
            extra["reasoning_effort"] = effort
        payload = _build_direct_payload(
            model_spec,
            messages,
            max_tokens=req.max_output_tokens,
            temperature=req.temperature,
            tools=tools_to_chat(req.tools),
            tool_choice=tool_choice_to_chat(req.tool_choice),
            stop=None,
            thinking=bool(client_thinking(extra)),
            extra=extra,
            default_system=req.model in _direct_role_aliases or req.model == "localmesh-auto",
        )
        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        try:
            if req.stream:
                chunks = _open_stream(_direct_stream(model_spec, payload))

                def events() -> Iterator[str]:
                    tr = ResponsesStreamTranslator(resp_id=resp_id, model=req.model, request=request)
                    yield tr.start()
                    try:
                        for chunk in chunks:
                            out = tr.feed(chunk)
                            if out:
                                yield out
                    except _UpstreamError as exc:
                        yield tr.fail(exc.message, code=exc.err_type or "server_error")
                        return
                    except Exception as exc:
                        yield tr.fail(str(exc))
                        return
                    yield tr.finish()
                    if req.store:
                        response_store.put(tr.resp, conversation + response_to_messages(tr.resp))

                return StreamingResponse(events(), media_type="text/event-stream", headers=_sse_headers)
            data = _direct_completion(model_spec, payload)
        except _UpstreamError as exc:
            return _openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        resp = chat_to_response(data, resp_id=resp_id, model=req.model, request=request)
        if req.store:
            response_store.put(resp, conversation + response_to_messages(resp))
        return resp

    @app.get("/v1/responses/{resp_id}")
    def get_response(resp_id: str) -> Any:
        found = response_store.get(resp_id)
        if found is None:
            return JSONResponse(status_code=404, content=openai_error(f"Response '{resp_id}' not found.", status=404))
        return found[0]

    @app.delete("/v1/responses/{resp_id}")
    def delete_response(resp_id: str) -> Any:
        if not response_store.delete(resp_id):
            return JSONResponse(status_code=404, content=openai_error(f"Response '{resp_id}' not found.", status=404))
        return {"id": resp_id, "object": "response.deleted", "deleted": True}

    # -- images and speech (brokered services, see runtime/media.py) ----------------------------
    images = ImageWorker(image_worker, token=image_worker_token) if image_worker else None
    speech = SpeechService(speech_url, api_key=speech_api_key, voice=speech_voice) if speech_url else None

    def _media_error(exc: MediaError) -> JSONResponse:
        headers = {"Retry-After": str(exc.retry_after_s)} if exc.retry_after_s else None
        err_type = "gpu_busy" if exc.status == 503 and exc.retry_after_s else ("server_error" if exc.status >= 500 else "invalid_request_error")
        return JSONResponse(status_code=exc.status, content=openai_error(exc.message, status=exc.status, err_type=err_type),
                            headers=headers)

    def _record_media(model_id: str, role: str, t0: float, *, error: str = "", wait_ms: float = 0.0) -> None:
        if _record_metric is None:
            return
        _record_metric(model_id=model_id, role=role, source="external", prompt_tokens=0, completion_tokens=0,
                       ttft_ms=0.0, total_ms=(time.perf_counter() - t0) * 1000, tokens_per_second=0.0,
                       wait_ms=wait_ms, ok=not error, error=error)

    from contextlib import nullcontext as _nullcontext

    def _flux_lease():
        """With the governor the image worker renders only in a flux turn LocalMesh prepared."""
        if gov is not None and "flux" in gov.tenants:
            return gov.lease("flux", timeout_s=900)
        return _nullcontext()

    @app.get("/api/gpu")
    def gpu_governor_status() -> dict:
        if gov is None:
            return {"governor": False}
        out = {"governor": True, **gov.status()}
        out["variant"] = {"available": bool(alt_filenames), "default": "alt" if alt_default["on"] and alt_filenames else "main"}
        if gov.janitor is not None:
            out["ollama"] = {"loaded": gov.janitor.loaded(), "unloaded": gov.janitor.unloaded[-10:]}
        return out

    @app.post("/api/gpu/variant")
    def gpu_set_variant(body: dict, request: Request = None) -> dict:
        """Which chat model answers API requests for the main one: "main" or "alt" (e.g. the abliterated variant)."""
        _require_admin(request)
        want = str(body.get("default") or "").lower()
        if want not in {"main", "alt"}:
            raise HTTPException(status_code=400, detail='default must be "main" or "alt".')
        if want == "alt" and not alt_filenames:
            raise HTTPException(status_code=400, detail="No alternate chat model is configured (LOCALMESH_GPU_ALT).")
        alt_default["on"] = want == "alt"
        _log.info("chat model variant for API clients: %s", want)
        return {"default": want}

    # -- the image worker's own API, served by LocalMesh: apps that talked to the worker directly (the Living
    #    Table game) point FLUX_HTTP_URL here and keep their code, while LocalMesh decides the turns --------
    def _flux_turn_label() -> str:
        if gov is None:
            return "idle"
        st = gov.status()
        sw = st["switching"]
        if sw:
            return "preparing" if sw[1] == "flux" else "restoring"
        return "flux" if st["holder"] == "flux" else "idle"

    @app.get("/flux/health")
    def flux_health() -> Any:
        if images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        h = images.health()
        if h is None:
            return JSONResponse(status_code=503, content={"detail": "worker not ready"})
        return {**h, "turn": _flux_turn_label(), "governed_by": "localmesh" if gov is not None else None}

    @app.post("/flux/unload")
    def flux_unload() -> Any:
        if images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        r = _httpx.post(f"{images.url}/unload", headers=images._headers(), timeout=30.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.post("/flux/generate")
    async def flux_generate(request: Request) -> Any:
        """The worker's /generate. Outside a flux turn: 503 + Retry-After at once while LocalMesh prepares the
        turn in the background (the protocol the worker itself used, so callers' retry loops keep working)."""
        if images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        body = await request.body()
        if gov is not None and "flux" in gov.tenants and (gov.holder != "flux" or gov.switching):
            def prepare() -> None:
                try:
                    with gov.lease("flux", timeout_s=900):
                        pass  # the turn stays with flux until it has been idle for a while
                except Exception as exc:
                    print(f"[LocalMesh GPU] flux turn not prepared: {exc}", file=sys.stderr)
            if not gov.waiting.get("flux"):
                threading.Thread(target=prepare, daemon=True).start()
            return JSONResponse(status_code=503, content={"detail": "LLM server turn in progress, retry later"},
                                headers={"Retry-After": "20", "X-Turn-Wait": "preparing"})

        def forward() -> _httpx.Response:
            with _flux_lease():
                return _httpx.post(f"{images.url}/generate", content=body, headers={**images._headers(),
                                   "Content-Type": "application/json"}, timeout=600.0)
        try:
            r = await asyncio.to_thread(forward)
        except _gg.GpuBusy as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "30"})
        except _httpx.HTTPError as exc:
            return JSONResponse(status_code=503, content={"detail": f"image worker unreachable: {exc}"})
        headers = {k: v for k, v in r.headers.items() if k.lower() in {"retry-after", "x-turn-wait"}}
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers=headers)

    # -- the media library: every image, video and part, kept on disk (see storage/library.py) ---
    from localmesh.storage.library import LibraryError, MediaLibrary, media_type as _lib_media_type, sweep_old_dirs

    library = MediaLibrary((db_path.parent / "library") if db_path is not None else (default_localmesh_dir() / "library"))
    image_jobs: dict[str, dict] = {}  # images being generated now (synchronous requests), for /api/jobs

    def _startup_sweep() -> None:
        """Leftovers of earlier runs: agent workspaces (up to 200 MB each) and CAD folders nobody can reach any more."""
        from localmesh.agent.workspace import default_workspaces_dir

        try:
            n = sweep_old_dirs(workspaces_dir or default_workspaces_dir(), max_age_s=7 * 86400)
            n += sweep_old_dirs((db_path.parent / "cad") if db_path is not None else (default_localmesh_dir() / "cad"),
                                max_age_s=86400)
            n += library.prune()
            if n:
                _log.info("startup sweep removed %d old folders/items", n)
        except Exception:
            _log.exception("startup sweep failed")

    threading.Thread(target=_startup_sweep, daemon=True, name="startup-sweep").start()

    def _library_add(kind: str, prompt: str, files: dict, **kw) -> Optional[dict]:
        try:
            return library.add(kind, prompt, files, **kw)
        except Exception:
            _log.exception("could not store a %s in the media library", kind)
            return None

    # -- video (Wan 2.2 TI2V-5B in LocalMesh's video worker, in governed GPU turns) -------------
    video_jobs: dict[str, dict] = {}
    video_dir = (db_path.parent / "videos") if db_path is not None else (default_localmesh_dir() / "videos")
    _video_lock = threading.Lock()

    def _video_tenant():
        return gov.tenants.get("video") if gov is not None else None

    def _video_snapshot(job: dict) -> dict:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        if job["status"] == "in_progress" and job.get("_rendering"):
            vt = _video_tenant()
            try:
                out["progress"] = round(100 * vt.progress()) if vt is not None else 0
            except Exception:
                pass
        return out

    def _run_video(job: dict, body: dict) -> None:
        vt = _video_tenant()
        t0 = time.perf_counter()
        try:
            job["status"] = "in_progress"
            with gov.lease("video", timeout_s=3600):
                job["_rendering"] = True
                data = vt.generate(body)
            # kept in the library under the job's id: the clip outlives a restart and the job list
            stored = _library_add("video", job["prompt"], {"video.mp4": data}, item_id=job["id"],
                                  session_id=job.get("session_id"),
                                  extra={"seconds": job["seconds"], "size": job["size"]})
            if stored is None:  # library unavailable: the old place
                video_dir.mkdir(parents=True, exist_ok=True)
                (video_dir / f"{job['id']}.mp4").write_bytes(data)
            job.update(status="completed", progress=100, completed_at=int(time.time()),
                       render_s=round(time.perf_counter() - t0), library_id=job["id"] if stored else None)
            _record_media("wan2.2-ti2v-5b", "video", t0)
        except Exception as exc:
            job.update(status="failed", error={"message": str(exc)[:500]})
            _record_media("wan2.2-ti2v-5b", "video", t0, error=str(exc)[:200])
        finally:
            job["_rendering"] = False

    @app.post("/v1/videos")
    def create_video(req: VideoRequest) -> Any:
        """A clip from a prompt (and optionally a first image), rendered when LocalMesh gives video the GPU.
        Asynchronous like OpenAI's video API: poll GET /v1/videos/{id}, download /v1/videos/{id}/content."""
        if _video_tenant() is None:
            return JSONResponse(status_code=404, content=openai_error(
                "Video is not set up on this node (serve --gpu-governor with LOCALMESH_VIDEO_PYTHON and "
                "LOCALMESH_VIDEO_MODEL).", status=404))
        # 720p clips longer than ~5 s run out of memory on a 24 GB card (measured on omen, 2026-12-05: 8 s and 10 s
        # failed at the first denoising step), so the default ceiling is 5 s; a bigger GPU can raise it
        max_secs = max(1, min(10, int(os.environ.get("LOCALMESH_VIDEO_MAX_SECONDS") or 5)))
        try:
            secs = int(str(req.seconds).strip() or 5)
        except ValueError:
            return JSONResponse(status_code=400, content=openai_error(f"seconds must be a number from 1 to {max_secs}."))
        if not 1 <= secs <= max_secs:
            return JSONResponse(status_code=400, content=openai_error(
                f"Clips can last 1 to {max_secs} seconds on this node (longer 720p clips do not fit in its GPU memory)."))
        portrait = False
        if req.size:
            try:
                w, h = (int(x) for x in req.size.lower().split("x"))
                portrait = h > w
            except ValueError:
                return JSONResponse(status_code=400, content=openai_error("size must look like 1280x720."))
        width, height = (704, 1280) if portrait else (1280, 704)  # the model's native 720p sizes
        steps = {"low": 20, "fast": 20, "high": 50}.get((req.quality or "").lower(), 30)
        body = {"prompt": req.prompt, "width": width, "height": height, "num_frames": 24 * secs + 1, "steps": steps,
                "seed": req.seed, "image_base64": req.input_reference_base64}
        job = {"id": f"video_{uuid.uuid4().hex[:20]}", "object": "video", "model": "wan2.2-ti2v-5b", "status": "queued",
               "progress": 0, "created_at": int(time.time()), "seconds": str(secs), "size": f"{width}x{height}",
               "prompt": req.prompt, "error": None, "session_id": (req.model_extra or {}).get("session_id")}
        with _video_lock:
            video_jobs[job["id"]] = job
            while len(video_jobs) > 100:
                video_jobs.pop(next(iter(video_jobs)))
        threading.Thread(target=_run_video, args=(job, body), daemon=True).start()
        return _video_snapshot(job)

    @app.get("/v1/videos")
    def list_videos() -> dict:
        return {"object": "list", "data": [_video_snapshot(j) for j in reversed(list(video_jobs.values()))]}

    def _video_from_library(video_id: str) -> Optional[dict]:
        """A finished clip from before a restart: rebuilt from its library item."""
        try:
            meta = library.get(video_id)
        except LibraryError:
            return None
        if meta is None or meta.get("kind") != "video":
            return None
        ex = meta.get("extra") or {}
        return {"id": video_id, "object": "video", "model": "wan2.2-ti2v-5b", "status": "completed", "progress": 100,
                "created_at": int(meta.get("created", 0)), "seconds": ex.get("seconds"), "size": ex.get("size"),
                "prompt": meta.get("prompt"), "error": None, "library_id": video_id}

    @app.get("/v1/videos/{video_id}")
    def get_video(video_id: str) -> Any:
        job = video_jobs.get(video_id)
        if job is None:
            old = _video_from_library(video_id)
            if old is not None:
                return old
            return JSONResponse(status_code=404, content=openai_error(f"Video '{video_id}' not found.", status=404))
        return _video_snapshot(job)

    @app.get("/v1/videos/{video_id}/content")
    def video_content(video_id: str) -> Any:
        job = video_jobs.get(video_id) or _video_from_library(video_id)
        path = video_dir / f"{video_id}.mp4"
        if job is not None and job.get("library_id"):
            try:
                path = library.file_path(video_id, "video.mp4")
            except LibraryError:
                pass
        if job is None or job["status"] != "completed" or not path.is_file():
            return JSONResponse(status_code=404, content=openai_error("The video is not ready.", status=404))
        return Response(content=path.read_bytes(), media_type="video/mp4",
                        headers={"Content-Disposition": f'attachment; filename="{video_id}.mp4"'})

    @app.get("/api/media")
    def media_status() -> dict:
        out: dict[str, Any] = {"images": None, "speech": None}
        if images is not None:
            h = images.health()
            out["images"] = {"url": images.url, "reachable": h is not None, "busy": bool(h and h.get("busy")),
                             "turn": (h or {}).get("turn"), "last_error": images.last_error}
        if speech is not None:
            out["speech"] = speech.status()
        out["video"] = {"model": "wan2.2-ti2v-5b"} if _video_tenant() is not None else None
        return out

    @app.post("/v1/images/generations")
    def images_generations(req: ImagesRequest) -> Any:
        """OpenAI image generation on the FLUX worker. Waits while the GPU changes hands (up to 15 min)."""
        if images is None:
            return JSONResponse(status_code=404, content=openai_error(
                "No image worker is configured on this node (serve --image-worker URL).", status=404))
        try:
            width, height = fit_size(req.size)
        except MediaError as exc:
            return _media_error(exc)
        steps = req.steps or {"low": 10, "high": 28, "hd": 28}.get((req.quality or "").lower(), 18)
        data = []
        session_id = (req.model_extra or {}).get("session_id")
        job = {"id": f"img_{uuid.uuid4().hex[:16]}", "kind": "image", "status": "running", "prompt": req.prompt,
               "created_at": int(time.time()), "n": req.n, "done": 0, "session_id": session_id}
        image_jobs[job["id"]] = job
        while len(image_jobs) > 50:
            image_jobs.pop(next(iter(image_jobs)))
        for i in range(req.n):
            t0 = time.perf_counter()
            try:
                with _flux_lease():
                    out = images.generate(req.prompt, width=width, height=height, steps=steps,
                                          guidance=req.guidance_scale if req.guidance_scale is not None else 3.5,
                                          seed=None if req.seed is None else req.seed + i,
                                          references_b64=req.reference_images_base64)
            except _gg.GpuBusy as exc:
                job.update(status="failed", error=str(exc))
                return _media_error(MediaError(503, str(exc), retry_after_s=60))
            except MediaError as exc:
                job.update(status="failed", error=exc.message)
                _record_media("flux", "image", t0, error=exc.message)
                return _media_error(exc)
            _record_media("flux", "image", t0, wait_ms=max(0.0, out["waited_s"]) * 1000)
            b64 = base64.b64encode(out["png"]).decode("ascii")
            item: dict[str, Any] = {"revised_prompt": None}
            stored = _library_add("image", req.prompt, {"image.png": out["png"]}, session_id=session_id,
                                  extra={"width": width, "height": height, "steps": steps})
            if stored is not None:
                item["localmesh_library_id"] = stored["id"]  # kept: the client can show it again after a reload
            job["done"] = i + 1
            if (req.response_format or "b64_json") == "url":
                item["url"] = f"data:image/png;base64,{b64}"  # no file hosting here: a data URL
            else:
                item["b64_json"] = b64
            data.append(item)
        job["status"] = "completed"
        return {"created": int(time.time()), "data": data, "size": f"{width}x{height}", "output_format": "png"}

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request) -> Any:
        """OpenAI speech-to-text, run by Speaches (Whisper on the CPU)."""
        if speech is None:
            return JSONResponse(status_code=404, content=openai_error(
                "No speech server is configured on this node (serve --speech-url URL).", status=404))
        body = await request.body()
        if len(body) > 50 * 1024 * 1024:
            return JSONResponse(status_code=413, content=openai_error("Audio larger than 50 MB.", status=413))
        t0 = time.perf_counter()
        try:
            fields, files = parse_multipart(body, request.headers.get("content-type", ""))
            audio = next((f for f in files if f[0] == "file"), None)
            if audio is None:
                raise MediaError(400, "Missing the 'file' field with the audio.")
            resp = await asyncio.to_thread(speech.transcribe, audio[3], audio[1], audio[2], fields)
        except MediaError as exc:
            return _media_error(exc)
        _record_media(fields.get("model") or "whisper", "transcription", t0,
                      error="" if resp.status_code < 400 else f"HTTP {resp.status_code}")
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    @app.post("/v1/audio/speech")
    def audio_speech(req: SpeechRequest) -> Any:
        """OpenAI text-to-speech, run by Speaches (Kokoro on the CPU)."""
        if speech is None:
            return JSONResponse(status_code=404, content=openai_error(
                "No speech server is configured on this node (serve --speech-url URL).", status=404))
        t0 = time.perf_counter()
        try:
            resp = speech.speech(req.model_dump(exclude_none=True))
        except MediaError as exc:
            return _media_error(exc)
        _record_media(req.model or "tts", "speech", t0, error="" if resp.status_code < 400 else f"HTTP {resp.status_code}")
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "audio/mpeg"))

    @app.post("/v1/embeddings")
    def embeddings(req: EmbeddingsRequest) -> Any:
        """OpenAI embeddings: input is a string or a list of strings; `dimensions` cuts the vectors (default:
        the full length of the model). input_type "query" (or a list whose items are search queries) adds the
        model's query instruction; documents are embedded as they are."""
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if not texts or any(not isinstance(t, str) for t in texts):
            return JSONResponse(status_code=400, content=openai_error("input must be a string or a list of strings."))
        if len(texts) > 512:
            return JSONResponse(status_code=400, content=openai_error("At most 512 inputs per request."))
        if embedder is None:
            # mock mode: deterministic small vectors so clients can be tested without a model
            import hashlib as _hl

            vecs = [[(b - 127.5) / 127.5 for b in _hl.sha256(t.encode()).digest()[: (req.dimensions or 32)]] for t in texts]
            tokens = sum(estimate_tokens(t) for t in texts)
        else:
            t0 = time.perf_counter()
            try:
                vecs, tokens = embedder.embed(texts, query=(req.input_type == "query"), dims=req.dimensions or 0)
            except EmbedderUnavailable as exc:
                return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
            if _record_metric is not None:
                m = embedder.model()
                _record_metric(model_id=m.id if m else "embedder", role="embedder", source="local",
                               prompt_tokens=tokens, total_ms=(time.perf_counter() - t0) * 1000)
        m = embedder.model() if embedder is not None else None
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
        return {"object": "list", "data": data, "model": m.id if m else "localmesh-embed",
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    @app.post("/v1/messages")
    def anthropic_messages(req: AnthropicMessagesRequest) -> Any:
        """Anthropic Messages API (Claude Code compatible): tools, tool_use/tool_result, images, SSE streaming."""
        roles = [m.role for m in req.messages]

        needs_direct = bool(req.system or req.thinking or req.stop_sequences or req.temperature is not None
                            or any(isinstance(m.content, list) and any(isinstance(b, dict) and b.get("type") == "image"
                                                                      for b in m.content) for m in req.messages))
        if _wants_pipeline(req.model, roles, bool(req.tools), needs_direct):
            user_text = flatten_text(req.messages[-1].content) if req.messages else ""
            if not user_text:
                return JSONResponse(status_code=400, content=anthropic_error("At least one non-empty user message is required."))
            sys_text = flatten_text(req.system) if req.system else ""
            prompt_text = f"{sys_text}\n\n{user_text}" if sys_text else user_text
            if req.stream:
                chunks = _pipeline_stream_chunks(prompt_text, routing_prompt=user_text, model_name=req.model, max_tokens=req.max_tokens)
                return StreamingResponse(
                    _anthropic_sse(chunks, req.model, estimate_tokens(prompt_text)),
                    media_type="text/event-stream",
                    headers=_sse_headers,
                )
            run_res = _pipeline_run(prompt_text, routing_prompt=user_text, model_name=req.model, max_tokens=req.max_tokens)
            return {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "model": req.model,
                "content": [{"type": "text", "text": run_res.final_answer}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": sum(s.prompt_tokens for s in run_res.steps),
                    "output_tokens": sum(s.completion_tokens for s in run_res.steps),
                },
            }

        try:
            messages = anthropic_to_openai_messages(req.system, req.messages)
        except UnsupportedContent as exc:
            return JSONResponse(status_code=400, content=anthropic_error(str(exc)))
        turn = _gpu_turn(req.model, _has_images(messages))
        if turn is not None:
            return JSONResponse(status_code=503, content=anthropic_error(turn.message, err_type="overloaded_error"),
                                headers={"Retry-After": str(turn.extra.get("retry_after_s", 60))})
        model_spec = _resolve_direct_model(req.model, _has_images(messages))
        # Claude Code sends {"type": "adaptive"} (newer) or {"type": "enabled", "budget_tokens": N}
        thinking = bool(req.thinking and req.thinking.get("type") in {"enabled", "adaptive"})
        a_extra = req.model_extra or {}
        extra: dict[str, Any] = {k: a_extra[k] for k in ("top_p", "top_k") if a_extra.get(k) is not None}
        effort = (a_extra.get("output_config") or {}).get("effort") if isinstance(a_extra.get("output_config"), dict) else None
        if effort:
            extra["reasoning_effort"] = effort
        payload = _build_direct_payload(
            model_spec,
            messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            tools=anthropic_tools_to_openai(req.tools),
            tool_choice=anthropic_tool_choice_to_openai(req.tool_choice),
            stop=None,  # matched by LocalMesh (apply_stop_sequences), so the reply can say which one fired
            thinking=thinking,
            extra=extra,
            default_system=req.model in _direct_role_aliases or req.model == "localmesh-auto",
            default_temperature=0.2,
        )
        parallel = anthropic_parallel_tools(req.tool_choice)
        if parallel is not None and "tools" in payload:
            payload["parallel_tool_calls"] = parallel
        stops = [st for st in (req.stop_sequences or []) if st]
        try:
            if req.stream:
                chunks = _open_stream(_direct_stream(model_spec, payload))
                if stops:
                    chunks = apply_stop_sequences(chunks, stops)
                return StreamingResponse(
                    _anthropic_sse(chunks, req.model, estimate_message_tokens(messages, payload.get("tools"))),
                    media_type="text/event-stream",
                    headers=_sse_headers,
                )
            if stops:  # streamed internally so generation ends at the stop sequence
                data = aggregate_chunks(apply_stop_sequences(_open_stream(_direct_stream(model_spec, payload)), stops))
            else:
                data = _direct_completion(model_spec, payload)
        except _UpstreamError as exc:
            status = exc.status if exc.status < 500 else 502
            message = exc.message
            if status < 500 and is_context_overflow(message):
                # Claude Code compacts the conversation when it sees this prefix, instead of stopping
                status, message = 400, f"prompt is too long: {message}"
            return JSONResponse(status_code=status, content=anthropic_error(message, err_type=anthropic_error_type(status)))
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=anthropic_error(str(exc), err_type="overloaded_error"))
        return openai_to_anthropic_response(data, model=req.model)

    @app.post("/v1/messages/count_tokens")
    def anthropic_count_tokens(req: AnthropicCountTokensRequest) -> Any:
        """Approximate token count (Claude Code calls this to manage its context window)."""
        try:
            messages = anthropic_to_openai_messages(req.system, req.messages)
        except UnsupportedContent as exc:
            return JSONResponse(status_code=400, content=anthropic_error(str(exc)))
        return {"input_tokens": estimate_message_tokens(messages, req.tools or [])}

    # ------------------------------------------------------------------------------------------
    # Agent loop (Phase 4): a model with native tool calls works on a sandboxed copy of a project
    # ------------------------------------------------------------------------------------------
    from localmesh.agent.runner import AgentRun
    from localmesh.agent.workspace import Workspace, WorkspaceError

    agent_runs: dict[str, AgentRun] = {}
    agent_lock = threading.Lock()

    def _agent_chat_local(run: "AgentRun"):
        def chat(messages: list[dict], tools: list[dict]) -> dict:
            _wait_for_external(SpecialistRole.CODER, run.cancel_event, lambda m: run._event("wait", text=m))
            spec = _resolve_direct_model("localmesh-coder", False)
            payload = _build_direct_payload(spec, messages, max_tokens=8192, temperature=0.3, tools=tools,
                                            tool_choice="auto", stop=None, thinking=False, default_system=False)
            return _direct_completion(spec, payload)
        return chat

    def _agent_chat_peer(run: "AgentRun", peer):
        def chat(messages: list[dict], tools: list[dict]) -> dict:
            body = {"model": "localmesh-coder", "messages": messages, "max_tokens": 8192, "temperature": 0.3}
            if tools:
                body.update(tools=tools, tool_choice="auto")
            deadline = time.time() + 1500
            while True:
                resp = _httpx.post(f"{peer.base_url}/v1/chat/completions", json=body, headers=peer.auth_headers(),
                                   timeout=_gen_timeout)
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
                    raise RuntimeError(f"{peer.name} answered HTTP {resp.status_code}: {_upstream_detail(resp.text)}")
                return resp.json()
        return chat

    def _agent_chat_for(run: "AgentRun"):
        if agent_chat is not None:
            return agent_chat
        if agent_model and agent_model != "local":
            peer = next((p for p in mesh_coord.peers if p.name == agent_model), None)
            if peer is None:
                raise HTTPException(status_code=400, detail=f"--agent-model '{agent_model}' is not a paired mesh peer.")
            return _agent_chat_peer(run, peer)
        return _agent_chat_local(run)

    # ------------------------------------------------------------------------------------------
    # Printable parts: the agent's model writes OpenSCAD, rendered and checked here (runtime/cad.py)
    # ------------------------------------------------------------------------------------------
    from localmesh.runtime import cad as cad_mod

    cad_jobs: dict[str, Any] = {}
    cad_dir = (db_path.parent / "cad") if db_path is not None else (default_localmesh_dir() / "cad")
    _CAD_FILES = {"part.scad": "text/plain; charset=utf-8", "part.stl": "model/stl", "part.3mf": "model/3mf"}

    @app.get("/api/cad/status")
    def cad_status() -> dict:
        return {**cad_mod.cad_status(resolved_bin_dir), "running": any(j.status == "running" for j in cad_jobs.values())}

    @app.post("/api/cad/install")
    def cad_install(request: Request = None) -> dict:
        _require_admin(request)
        try:
            path = cad_mod.install_openscad(resolved_bin_dir)
        except (cad_mod.CadError, _httpx.HTTPError, OSError) as exc:
            raise HTTPException(status_code=502, detail=f"OpenSCAD not installed: {exc}") from exc
        return {**cad_mod.cad_status(resolved_bin_dir), "path": str(path)}

    @app.post("/api/cad/jobs")
    def cad_start(req: CadJobRequest) -> dict:
        if not req.prompt.strip() and not (req.code or "").strip():
            raise HTTPException(status_code=400, detail="Describe the part, or send OpenSCAD code to render.")
        if not cad_mod.find_openscad(resolved_bin_dir):
            st = cad_mod.cad_status(resolved_bin_dir)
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
        job = cad_mod.CadJob(job_id, req.prompt.strip(), cad_dir / job_id, max_rounds=req.max_rounds,
                             check_size=req.check_size, bin_dir=resolved_bin_dir, code=req.code)
        chat = None if (req.code and not req.prompt.strip()) else _agent_chat_for(job)
        job.session_id = (req.model_extra or {}).get("session_id")
        cad_jobs[job_id] = job
        while len(cad_jobs) > 50:
            old = cad_jobs.pop(next(iter(cad_jobs)))
            shutil.rmtree(old.out_dir, ignore_errors=True)  # its files are in the library

        def _run_and_keep() -> None:
            job.run(chat)
            if job.status == "done" and job.files:
                files = {n: job.out_dir / n for n in job.files if (job.out_dir / n).is_file()}
                stored = _library_add("part", job.request or "OpenSCAD part", files, item_id=f"part_{job_id}",
                                      session_id=getattr(job, "session_id", None),
                                      extra={"report": job.report, "summary": getattr(job, "summary", "")})
                job.library_id = stored["id"] if stored else None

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
        return _cad_get(job_id).snapshot(with_code=True)

    @app.post("/api/cad/jobs/{job_id}/cancel")
    def cad_cancel(job_id: str) -> dict:
        job = _cad_get(job_id)
        job.cancel_event.set()
        return job.snapshot()

    @app.get("/api/cad/jobs/{job_id}/files/{name}")
    def cad_file(job_id: str, name: str) -> Response:
        job = _cad_get(job_id)
        if name not in _CAD_FILES or name not in job.files:
            raise HTTPException(status_code=404, detail="No such file for this part.")
        data = (job.out_dir / name).read_bytes()
        nice = re.sub(r"[^a-z0-9]+", "-", (job.request or "part").lower())[:40].strip("-") or "part"
        return Response(content=data, media_type=_CAD_FILES[name],
                        headers={"Content-Disposition": f'attachment; filename="{nice}.{name.split(".")[1]}"'})

    # -- library and jobs overview (the backend of the Activity and Library views) ----------------
    @app.get("/api/library")
    def library_list(kind: Optional[str] = None, session_id: Optional[str] = None, limit: int = 60,
                     before: Optional[float] = None) -> dict:
        items = library.list(kind=kind, session_id=session_id, limit=limit, before=before)
        return {"items": items, "next_before": items[-1]["created"] if len(items) >= max(1, limit) else None}

    @app.get("/api/library/{item_id}")
    def library_get(item_id: str) -> dict:
        try:
            meta = library.get(item_id)
        except LibraryError:
            meta = None
        if meta is None:
            raise HTTPException(status_code=404, detail="No such item.")
        return meta

    @app.get("/api/library/{item_id}/files/{name}")
    def library_file(item_id: str, name: str) -> Response:
        try:
            path = library.file_path(item_id, name)
        except LibraryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path, media_type=_lib_media_type(name),
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.delete("/api/library/{item_id}")
    def library_delete(item_id: str, request: Request = None) -> dict:
        _require_admin(request)
        try:
            ok = library.delete(item_id)
        except LibraryError:
            ok = False
        if not ok:
            raise HTTPException(status_code=404, detail="No such item.")
        return {"deleted": item_id}

    @app.get("/api/jobs")
    def jobs_overview() -> dict:
        """Everything long-running in one list: images, videos, parts, agent runs, downloads, benchmark."""
        out: list[dict] = []
        for j in image_jobs.values():
            out.append({"id": j["id"], "kind": "image", "status": j["status"], "title": j["prompt"][:120],
                        "created_at": j["created_at"], "progress": round(100 * j["done"] / max(1, j["n"])),
                        "session_id": j.get("session_id"), "error": j.get("error")})
        for j in video_jobs.values():
            snap = _video_snapshot(j)
            status = {"queued": "queued", "in_progress": "running", "completed": "completed"}.get(snap["status"], snap["status"])
            out.append({"id": snap["id"], "kind": "video", "status": status, "title": snap["prompt"][:120],
                        "created_at": snap["created_at"], "progress": snap.get("progress", 0),
                        "session_id": snap.get("session_id"), "library_id": snap.get("library_id"),
                        "error": (snap.get("error") or {}).get("message") if snap.get("error") else None})
        for j in cad_jobs.values():
            snap = j.snapshot()
            status = {"done": "completed", "pending": "queued"}.get(snap.get("status"), snap.get("status"))
            out.append({"id": snap["id"], "kind": "part", "status": status, "title": (j.request or "part")[:120],
                        "created_at": int(getattr(j, "started", 0) or 0) or None, "progress": None,
                        "session_id": getattr(j, "session_id", None), "library_id": getattr(j, "library_id", None),
                        "error": snap.get("error")})
        for r in agent_runs.values():
            out.append({"id": r.id, "kind": "agent", "status": {"done": "completed"}.get(r.status, r.status),
                        "title": (getattr(r, "task", "") or "")[:120], "created_at": int(getattr(r, "started", 0) or 0),
                        "progress": None, "error": getattr(r, "error", None) or None})
        out.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
        running = sum(1 for x in out if x["status"] in {"running", "queued", "pending"})
        gpu = gov.status() if gov is not None else None
        return {"jobs": out, "running": running, "gpu": gpu}

    def _agent_get(run_id: str) -> "AgentRun":
        run = agent_runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="No such agent run.")
        return run

    @app.post("/api/agent/runs")
    def agent_start(req: AgentRunRequest, request: Request = None) -> dict:
        _require_admin(request)
        from localmesh.runtime.code_exec import sandbox_status

        if agent_chat is None and sandbox_status() != "bwrap":
            import shutil as _sh

            hint = ("bubblewrap is installed but cannot create namespaces here: if LocalMesh runs as a systemd user "
                    "service, remove PrivateTmp=true from its unit." if _sh.which("bwrap") and sys.platform.startswith("linux")
                    else "this machine does not have it. Run the agent on a Linux node.")
            raise HTTPException(status_code=400, detail="The agent runs commands only inside the Linux sandbox "
                                f"(bubblewrap): {hint}")
        with agent_lock:
            if any(r.status == "running" for r in agent_runs.values()):
                raise HTTPException(status_code=409, detail="An agent run is already in progress.")
            run_id = uuid.uuid4().hex[:12]
            try:
                ws = Workspace.create(Path(req.folder), run_id, workspaces_dir)
            except (WorkspaceError, OSError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            run = AgentRun(task=req.task, workspace=ws, chat=lambda m, t: {}, max_steps=req.max_steps,
                           max_seconds=req.max_minutes * 60, id=run_id)
            try:
                run.chat = _agent_chat_for(run)
            except HTTPException:
                ws.discard()
                raise
            agent_runs[run_id] = run
            finished = [k for k, r in agent_runs.items() if r.status != "running"]
            for k in finished[: max(0, len(agent_runs) - 50)]:  # bounded history (a run keeps its whole log)
                agent_runs.pop(k, None)
        threading.Thread(target=run.run, daemon=True, name=f"agent-{run_id}").start()
        return run.snapshot()

    @app.get("/api/agent/runs")
    def agent_list(request: Request = None) -> dict:
        _require_admin(request)
        runs = sorted(agent_runs.values(), key=lambda r: r.started, reverse=True)
        return {"runs": [{k: v for k, v in r.snapshot().items() if k != "events"} for r in runs],
                "model": agent_model or "local"}

    @app.get("/api/agent/runs/{run_id}")
    def agent_get(run_id: str, request: Request = None) -> dict:
        _require_admin(request)
        return _agent_get(run_id).snapshot(with_diff=True)

    @app.post("/api/agent/runs/{run_id}/cancel")
    def agent_cancel(run_id: str, request: Request = None) -> dict:
        _require_admin(request)
        run = _agent_get(run_id)
        run.cancel_event.set()
        return run.snapshot()

    @app.post("/api/agent/runs/{run_id}/apply")
    def agent_apply(run_id: str, request: Request = None) -> dict:
        _require_admin(request)
        run = _agent_get(run_id)
        if run.status not in {"done", "failed", "cancelled"}:
            raise HTTPException(status_code=409, detail=f"The run is {run.status}: apply it once it has stopped.")
        applied = run.workspace.apply()
        run.status = "applied"
        run.workspace.discard()
        return {**run.snapshot(), "applied": applied}

    @app.post("/api/agent/runs/{run_id}/discard")
    def agent_discard(run_id: str, request: Request = None) -> dict:
        _require_admin(request)
        run = _agent_get(run_id)
        if run.status == "running":
            raise HTTPException(status_code=409, detail="Cancel the run first.")
        run.workspace.discard()
        run.status = "discarded"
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
            pipeline=state["pipeline"],
            profile=state["profile"],
            pool=state["pool"],
            mesh=state["mesh"],
        )
        resp = mcp_server.handle_message(payload)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(content=resp)

    @app.get("/api/mcp/tools")
    def mcp_list_external_tools() -> dict:
        """List external MCP servers configured in config/mcp.yaml and their discovered tools."""
        return {
            "servers": [s.name for s in mcp_mgr.servers],
            "tools": [t.model_dump() for t in mcp_mgr.list_tools()],
        }

    @app.post("/api/mcp/call")
    def mcp_call_external_tool(req: MCPToolCallRequest, request: Request = None) -> dict:
        """Invoke a tool on a configured external MCP server."""
        _require_admin(request)
        try:
            res = mcp_mgr.call_tool(req.server, req.tool, req.arguments)
            return {"status": "ok", "result": res}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/kb/status")
    def kb_status() -> dict:
        if kb is None:
            return {"files": 0, "chunks": 0, "sources": []}
        return kb.status()

    @app.post("/api/kb/index")
    def kb_index_folder(req: KBIndexRequest, request: Request = None) -> dict:
        _require_admin(request)
        if kb is None:
            raise HTTPException(status_code=503, detail="Knowledge Base storage unavailable.")
        try:
            stats = kb.index_folder(Path(req.path))
            return {"status": "ok", **stats}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/kb/embed")
    def kb_embed_missing(request: Request = None) -> dict:
        """Vectors for chunks indexed before the embedder was downloaded (search by meaning for them too)."""
        _require_admin(request)
        if kb is None:
            raise HTTPException(status_code=503, detail="Knowledge Base storage unavailable.")
        if embedder is None or not embedder.available():
            raise HTTPException(status_code=400, detail="Download the embedding model first (System -> Models).")
        try:
            added = kb.embed_missing()
        except EmbedderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"status": "ok", "embedded": added, **kb.status()}

    @app.post("/api/kb/clear")
    def kb_clear(request: Request = None) -> dict:
        _require_admin(request)
        if kb is not None:
            kb.clear()
        return {"status": "ok"}

    return app
