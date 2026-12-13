"""OpenAI-compatible FastAPI server + Consumer Web UI and SSE streaming for LocalMesh."""

from __future__ import annotations

import logging
import base64
import contextlib
import contextvars
import itertools
import hmac
import os
import platform
from contextlib import asynccontextmanager
import ipaddress
import hashlib
import json
from pathlib import Path
import queue
import re
import threading
import time
from urllib.parse import urlparse
import uuid
from typing import Any, AsyncIterator, Callable, Iterator, Literal, Optional, Sequence, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from localmesh import __version__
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
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.mcp.client import MCPClientManager
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, is_self_url, local_addresses
from localmesh.mesh.discovery import LANDiscoveryResponder, PairingManager
from localmesh.orchestrator.artifacts import UIArtifact, extract_artifacts_from_run
from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.orchestrator.handoff import StepResult
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.orchestrator.profiles import WORK_PROFILES, get_work_profile
from localmesh.orchestrator.web_search import web_search_context
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime.media import ImageWorker, MediaError, SpeechService
from localmesh.runtime.backend import InferenceBackend, LlamaServerBackend, MockBackend
from localmesh.runtime.downloader import DownloadCancelled, default_bin_dir, default_localmesh_dir, default_models_dir, download_model, find_llama_server
from localmesh.runtime.mlx_backend import HybridAppleBackend, MLXBackend, is_mlx_available
from localmesh.runtime.pool import ModelPoolManager
from localmesh.runtime.tuner import RuntimeTuner
from localmesh.storage.db import (
    PROJECT_COLORS,
    PROJECT_INSTRUCTIONS_MAX,
    PROJECT_NAME_MAX,
    UNSET,
    ProjectNotFound,
    SessionStore,
    VariantTooLarge,
    clean_project_name,
    clean_title,
)
from localmesh.storage.knowledge import PROJECT_SOURCE_PREFIX, KnowledgeBase, KnowledgeContext
from localmesh.storage.memory import (
    MEMORY_TEXT_MAX,
    MemoryFull,
    MemoryStore,
    clean_memory_text,
    extract_proposal,
    memory_context,
)
from localmesh.storage.project_sources import ProjectSources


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
    input_reference_base64: Optional[str] = Field(default=None, max_length=16 * 1024 * 1024)
    #: photo to clip (#155): the format ("16:9", "9:16", "1:1", "source") and the part of the photo kept, as
    #: fractions of its width and height ({"x", "y", "w", "h"}); checked in runtime/video_crop.py
    aspect: Optional[str] = Field(default=None, max_length=16)
    crop: Optional[Any] = None
    #: the first frame from a Library image, or from a photo kept for an earlier clip (Retry, same settings again)
    input_reference_library_id: Optional[str] = Field(default=None, max_length=80)
    input_reference_id: Optional[str] = Field(default=None, max_length=64)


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
    #: the project the result is filed in when the run ends (#152): kept in sessions.db, so it survives a restart
    project_id: Optional[str] = Field(default=None, max_length=64)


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
    #: Regenerate: answer the last question again; the saved exchange is replaced only once the new answer is
    #: stored, and an interrupted regeneration leaves the old one in place
    regenerate: bool = False
    #: the chat's own model (#149): an id from /api/system "chat_models", null for Auto. Left out: the one saved
    #: with the chat. Used for this request only (never the node default); stored with the turn when given.
    model_pref: Optional[str] = Field(default=None, max_length=200)
    #: the project a new chat is created in (#152): used only when this turn creates the chat, and only if the
    #: project is live (not deleted, not archived). An existing chat keeps its own project (moved with PATCH
    #: /api/sessions/{id}). The done event says the project the chat really is in ("project_id").
    project_id: Optional[str] = Field(default=None, max_length=64)


class RoutePreviewRequest(BaseModel):
    """POST /api/route/preview: the inputs of a send, to say where it would run."""

    #: chat (the pipeline), a Create mode (image / video / music / part), or on_device (the browser's own model)
    mode: Literal["chat", "image", "video", "music", "part", "on_device"] = "chat"
    profile: str = "general"
    roles: Optional[list[str]] = None
    use_router_model: bool = False
    #: the text typed so far (the keyword router picks the specialists from it); may be empty
    prompt: str = Field(default="", max_length=20000)
    session_id: Optional[str] = None
    #: what is attached: images go to the vision specialist on this node
    attachments: Literal["none", "files", "images"] = "none"
    #: a what-if execution target ("auto", "local" or a peer name); default: the saved one, as a send uses
    node: Optional[str] = Field(default=None, max_length=80)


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


class SessionUpdateRequest(BaseModel):
    """PATCH /api/sessions/{id}: only the fields given change."""

    title: Optional[str] = Field(default=None, max_length=200)
    pinned: Optional[bool] = None
    archived: Optional[bool] = None
    #: the chat's own model: an id from /api/system "chat_models", or null for Auto
    model_pref: Optional[str] = Field(default=None, max_length=200)
    #: move the chat into a project (its id), or out of any project (null)
    project_id: Optional[str] = Field(default=None, max_length=64)


class ProjectCreateRequest(BaseModel):
    """POST /api/projects (#152)."""

    name: str = Field(max_length=1000)  # cleaned, then held to PROJECT_NAME_MAX (422 past it)
    color: Optional[str] = Field(default=None, max_length=16)
    instructions: Optional[str] = Field(default=None, max_length=PROJECT_INSTRUCTIONS_MAX)


class ProjectUpdateRequest(BaseModel):
    """PATCH /api/projects/{id}: only the fields given change."""

    name: Optional[str] = Field(default=None, max_length=1000)
    color: Optional[str] = Field(default=None, max_length=16)
    instructions: Optional[str] = Field(default=None, max_length=PROJECT_INSTRUCTIONS_MAX)
    pinned: Optional[bool] = None
    archived: Optional[bool] = None


class MemoryCreateRequest(BaseModel):
    """POST /api/memory (#152): an item typed by the person; `project_id` null = every chat."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=4000)  # cleaned, then held to MEMORY_TEXT_MAX (422 past it, never cut)
    project_id: Optional[str] = Field(default=None, max_length=64)


class MemoryUpdateRequest(BaseModel):
    """PATCH /api/memory/{id}: only the fields given change (`project_id` null = every chat)."""

    model_config = ConfigDict(extra="forbid")
    text: Optional[str] = Field(default=None, max_length=4000)
    project_id: Optional[str] = Field(default=None, max_length=64)


class MemorySettingsRequest(BaseModel):
    """PUT /api/memory/settings: the "Use personal memory" switch."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool


class MemoryAcceptRequest(BaseModel):
    """POST /api/memory/proposals/{id}/accept: in the proposal's project (default) or in every chat."""

    model_config = ConfigDict(extra="forbid")
    scope: Optional[Literal["project", "all"]] = None


class VariantRequest(BaseModel):
    """POST /api/sessions/{id}/variant (#152): copy the chat (up to this message, else all of it)."""

    model_config = ConfigDict(extra="forbid")
    up_to_message_id: Optional[int] = Field(default=None, ge=1)
    #: the variant's title (the page sends it in its language); default "<title> (variant)"
    title: Optional[str] = Field(default=None, max_length=200)


class ProjectItemRequest(BaseModel):
    """POST /api/projects/{id}/items (#152): file an item in a project."""

    model_config = ConfigDict(extra="forbid")
    kind: str = Field(max_length=16)
    ref: str = Field(min_length=1, max_length=128)
    variant_of: Optional[str] = Field(default=None, max_length=128)


class RemoveUploadRequest(BaseModel):
    session_id: str = Field(min_length=1)
    filename: str = Field(min_length=1, max_length=512)


class SessionResetRequest(BaseModel):
    session_id: str = Field(min_length=1)
    #: /api/run/cancel: stop only this turn (a stale Stop must not cancel a newer turn in the same chat)
    request_id: Optional[str] = None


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
    "gpu-lend.js": "application/javascript; charset=utf-8",
    "clip-sheet.js": "application/javascript; charset=utf-8",
    "music-studio.js": "application/javascript; charset=utf-8",
    "settings-panels.js": "application/javascript; charset=utf-8",
    "media-jobs.js": "application/javascript; charset=utf-8",
    "dictation.js": "application/javascript; charset=utf-8",
    "palette.js": "application/javascript; charset=utf-8",
    "sessions.js": "application/javascript; charset=utf-8",
    "projects.js": "application/javascript; charset=utf-8",
    "project-sources.js": "application/javascript; charset=utf-8",
    "export-dialog.js": "application/javascript; charset=utf-8",
    "memory.js": "application/javascript; charset=utf-8",
    "citations.js": "application/javascript; charset=utf-8",
    "restore-dialog.js": "application/javascript; charset=utf-8",
    "layout.js": "application/javascript; charset=utf-8",
    "home.js": "application/javascript; charset=utf-8",
    "voice.js": "application/javascript; charset=utf-8",
    "voice-live.js": "application/javascript; charset=utf-8",
    "state.js": "application/javascript; charset=utf-8",
    "library-media.js": "application/javascript; charset=utf-8",
    "composer.js": "application/javascript; charset=utf-8",
    "route-line.js": "application/javascript; charset=utf-8",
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


class _GpuSwitchError(RuntimeError):
    """The GPU could not change hands because the previous holder did not let go (not the new model's fault)."""


#: the most of a project's instructions put in the prompt (#152): the store already refuses longer ones, this
#: keeps a row written another way from taking the model's whole context
PROJECT_INSTRUCTIONS_PROMPT_MAX = PROJECT_INSTRUCTIONS_MAX


#: the longest excerpt kept in a `message_context` row (docs/design/0.10.0.md)
CONTEXT_EXCERPT_MAX = 2000


def project_instructions_context(project: Optional[dict]) -> tuple[str, Optional[dict]]:
    """The prompt block for a project's instructions and its `message_context` row (#152): ("", None) for a chat
    with no project or a project with no instructions. Longer instructions are cut at the cap, on a word, and the
    row says `truncated`."""
    text = str((project or {}).get("instructions") or "").strip()
    if not project or not text:
        return "", None
    status = "ok"
    if len(text) > PROJECT_INSTRUCTIONS_PROMPT_MAX:
        cut = text[:PROJECT_INSTRUCTIONS_PROMPT_MAX]
        space = cut.rfind(" ")
        text = (cut[:space] if space > PROJECT_INSTRUCTIONS_PROMPT_MAX // 2 else cut).rstrip()
        status = "truncated"
    block = f"Project instructions (\"{project.get('name') or ''}\"), follow them in every answer:\n{text}"
    row = {
        "kind": "instructions",
        "status": status,
        "ref": str(project.get("project_id") or ""),
        "label": str(project.get("name") or ""),
        "excerpt": text[:CONTEXT_EXCERPT_MAX],  # the design's cap for a stored excerpt; the hash covers it all
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokens": estimate_tokens(block),
    }
    return block, row


def knowledge_context(
    kb: Optional[KnowledgeBase],
    prompt: str,
    *,
    project: Optional[dict],
    use_kb: bool,
    kb_scope: Optional[set[str]] = None,
    kb_unreadable: Sequence[tuple[str, str]] = (),
) -> Optional[KnowledgeContext]:
    """The knowledge-base part of a turn (#153), or None when the turn does not consult it. A project chat searches
    only its project's readable sources (whether or not the Knowledge base switch is on; nothing when it has none
    and none is unreadable); a chat with no project searches the global KB when `use_kb` is on, as before. A
    retrieval that fails never fails the turn: it is the `unreachable` outcome, said to the model."""
    if project is not None:
        if not kb_scope and not kb_unreadable:
            return None
    elif not use_kb:
        return None
    in_project = project is not None
    if kb is None:
        return KnowledgeContext.unreachable_ctx("kb_unavailable", unreadable=kb_unreadable, project=in_project)
    try:
        if in_project:
            return kb.format_context(prompt, top_k=4, scope=set(kb_scope or ()), unreadable=kb_unreadable,
                                     searched=len(kb_scope or ()))
        found = kb.format_context(prompt, top_k=4)
        # a chat with no project keeps the global KB as before: nothing found adds nothing to the prompt (no
        # "your files do not cover it" on every turn of someone who never indexed anything)
        return None if found.status == "no_results" else found
    except Exception as exc:
        _log.warning("the knowledge base search failed: %s", type(exc).__name__, exc_info=True)
        return KnowledgeContext.unreachable_ctx("index_error", unreadable=kb_unreadable, project=in_project)


def knowledge_context_rows(kctx: Optional[KnowledgeContext]) -> list[dict]:
    """The `message_context` rows of a turn's knowledge-base part (#153): one row with the outcome (`detail` says
    why, which sources were unreadable, how many were searched), then one row per numbered excerpt, with the text
    the model saw (capped at CONTEXT_EXCERPT_MAX) and the sha256 of the whole chunk. No absolute path is stored."""
    if kctx is None:
        return []
    excerpt_rows = [
        {
            "kind": "kb",
            "status": "ok",
            "cite_n": e.n,
            "ref": e.ref,
            "label": e.label,
            "chunk_index": e.chunk_index,
            "excerpt": e.text[:CONTEXT_EXCERPT_MAX],
            "content_hash": e.content_hash,  # covers the whole chunk, not only the stored part
            "detail": json.dumps({k: v for k, v in (("name", e.name), ("page", e.page), ("sheet", e.sheet),
                                                     ("file_sha256", e.file_sha256)) if v is not None},
                                 ensure_ascii=False),
            "tokens": estimate_tokens(e.text),
        }
        for e in kctx.excerpts
    ]
    summary = {
        "scope": "project" if kctx.project else "global",
        "excerpts": len(kctx.excerpts),
        **({"reason": kctx.reason} if kctx.reason else {}),
        **({"where": kctx.where} if kctx.where else {}),
        **({"searched": kctx.searched} if kctx.searched is not None else {}),
        **({"unreadable": [{"name": n, "reason": r} for n, r in kctx.unreadable]} if kctx.unreadable else {}),
    }
    status_row = {
        "kind": "kb",
        "status": kctx.status,
        "label": "project" if kctx.project else "global",
        "detail": json.dumps(summary, ensure_ascii=False),
        "tokens": max(0, estimate_tokens(kctx.text) - sum(estimate_tokens(e.text) for e in kctx.excerpts)),
    }
    return [status_row, *excerpt_rows]


def knowledge_context_event(kctx: Optional[KnowledgeContext]) -> Optional[dict]:
    """What the chat's `done` event says about the knowledge base (#153): the outcome and the excerpts given."""
    if kctx is None:
        return None
    out: dict[str, Any] = {"status": kctx.status, "scope": "project" if kctx.project else "global",
                           "excerpts": len(kctx.excerpts), "citations": kctx.citations()}
    if kctx.reason:
        out["reason"] = kctx.reason
    if kctx.unreadable:
        out["unreadable"] = [n for n, _r in kctx.unreadable]
    if kctx.searched is not None:
        out["searched"] = kctx.searched
    return out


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

    def _update_run_state(updates: dict[str, Any]) -> None:
        if run_state is None:
            return
        if run_state_lock is not None:
            with run_state_lock:
                run_state.update(updates)
        else:
            run_state.update(updates)

    def worker() -> None:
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
                        **save_pref,
                    )
                    saved = True
                    if not req.regenerate:
                        replaced = None
                except Exception as exc:
                    _log.exception("could not save the chat turn to the session store")
                    saved, save_error = False, f"{type(exc).__name__}: {exc}"[:300]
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
                _update_run_state({"status": "cancelled"})
                event_queue.put(_format_sse("cancelled", {"message": "Generation cancelled by user."}))
                return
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
    # /characters/<id>/<key>/...: a character's face files; the route itself checks the random key
    return path in _PUBLIC_PATHS or path.startswith("/assets/") or path.startswith("/characters/")


_OLLAMA_PATHS = {"/api/tags", "/api/chat", "/api/show", "/api/version", "/api/generate", "/api/embed", "/api/ps",
                 "/api/pull", "/api/delete"}


def _scope_allows(scope: str, method: str, path: str) -> bool:
    """What a device token of each scope may call (see localmesh.devices.SCOPES)."""
    if scope == "full":
        return True
    if path.startswith("/v1/") or path == "/v1":
        return True  # the model APIs: every scope
    if scope == "api":  # the model APIs: OpenAI (/v1), the image worker (/flux), Ollama's chat endpoints, GPU leases
        return path.startswith("/flux/") or path in _OLLAMA_PATHS or path == "/api/gpu" or path.startswith("/api/gpu/leases")
    if scope == "peer":  # what another LocalMesh node calls: status, diagnostics, delegated Blender runs, and the
        # media jobs it forwards here (#151): start them, follow them, stop them, fetch their files
        return (method == "GET" and (path in {"/api/system", "/api/diagnostics", "/api/tools/blender",
                                              "/api/node/capabilities"} or bool(_PEER_FORWARD_GET.match(path)))) or (
            method == "POST" and (path == "/api/tools/blender/run" or bool(_PEER_FORWARD_POST.match(path))))
    return False


#: what a peer-scope token may call for forwarded media jobs (#151): the status and the library files of the jobs
#: it started (the routes check that: see request_origin), never the library's own pages (usage, lists)
_PEER_FORWARD_GET = re.compile(r"^/api/(jobs/(image|video|music|part)/[\w-]{1,80}|library/(?!usage$)[\w-]{4,64}"
                               r"(/files/[\w.-]{1,64})?)$", re.ASCII)

#: who sent the request being handled when it is not the owner: "peer:<device id>" for a peer-scope device token
#: (another node forwarding a media job here, #151). Jobs and library items it starts keep it; it sees only those.
_REQUEST_ORIGIN: contextvars.ContextVar[str] = contextvars.ContextVar("localmesh_request_origin", default="")


def request_origin() -> str:
    return _REQUEST_ORIGIN.get()


def origin_denied(owner: Any) -> bool:
    """A request from another node asks for something it did not start (answered as not found)."""
    caller = _REQUEST_ORIGIN.get()
    return bool(caller) and str(owner or "") != caller
_PEER_FORWARD_POST = re.compile(r"^/api/(music|cad/jobs|jobs/(image|video|music|part)/[\w-]{1,80}/cancel)$", re.ASCII)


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
    piper=None,
    whisper_stt=None,
    video_python: Optional[str] = None,
    video_model: Optional[str] = None,
    music_python: Optional[str] = None,
    music_dir: Optional[str] = None,
    music_model: Optional[str] = None,
    gpu_lock_path: Optional[str] = None,
    gpu_alt: Optional[str] = None,
    gpu_alt_cmd: Optional[str] = None,
    gpu_alts: Optional[list[tuple[str, str]]] = None,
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
            # ...and remember much more of the conversation: ~37% of the window for history, ~9% for attached files
            # (Qwen4 at 128K: about 48K tokens of chat; with files, handoff and the 32K reply about 100K of 128K).
            # Rereading it costs only on a cold prompt cache: llama.cpp reuses the part it has already read.
            hist = int(min(200000, ext_ctx * 4 * 0.375) * scale)
            docs = int(min(48000, ext_ctx * 4 * 0.09) * scale)
            budget = budget.model_copy(update={
                "max_output_tokens": out,
                "max_history_chars": max(budget.max_history_chars, hist),
                "max_doc_chars": max(budget.max_doc_chars, docs),
                "max_turns": max(budget.max_turns, min(40, int(40 * scale))),
                "handoff_token_budget": max(budget.handoff_token_budget, min(8192, ext_ctx // 16)),
            })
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
    alt_filenames: set[str] = set()  # GGUFs of the alternate chat models (the llm-alt tenants)
    alt_tenant_of: dict[str, str] = {}  # GGUF filename -> its tenant: "llm-alt", "llm-alt-2", ...
    #: "alt" makes the alternate model answer for the main chat model (LOCALMESH_GPU_ALT_DEFAULT=1, POST
    #: /api/gpu/variant or the setting in the web app): API clients and the web app's chat alike; images stay on the main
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
        if music_python and music_dir:
            # songs and instrumentals with ACE-Step 1.5 (its own checkout and Python environment, see README)
            _tenants["music"] = _gg.MusicTenant("music", music_python, music_dir, model=music_model or "acestep-v15-xl-turbo",
                                                lock_path=gpu_lock_path)
        # more chat models for the same GPU slot (LOCALMESH_GPU_ALT="qwen4-abliterated=http://127.0.0.1:11460" with
        # LOCALMESH_GPU_ALT_CMD, then LOCALMESH_GPU_ALT_2 / _2_CMD, ...): each is served only when a request names it,
        # swapped in by the governor and handed back when idle. The first one is the "alt" of the variant setting.
        _alt_pairs = ([(gpu_alt, gpu_alt_cmd)] if gpu_alt and gpu_alt_cmd else []) + list(gpu_alts or [])
        if _alt_pairs:
            from localmesh.logs import logs_dir
            from localmesh.runtime.external import parse_external_specs as _pes

            for _i, (_spec, _cmd) in enumerate(_alt_pairs, start=1):
                _alt_map = _pes([_spec], registry)
                _alt_srv = next(iter(_alt_map.values()))
                _tname = "llm-alt" if _i == 1 else f"llm-alt-{_i}"
                _tenants[_tname] = _gg.ProcessLlmTenant(
                    _alt_srv.label, _alt_srv.base_url, _cmd,
                    log_path=str(logs_dir() / ("engine-gpu-alt.log" if _i == 1 else f"engine-gpu-alt-{_i}.log")))
                for _fname, _srv2 in _alt_map.items():
                    external_map.setdefault(_fname, _srv2)
                    alt_filenames.add(_fname)
                    alt_tenant_of[_fname] = _tname
        if gpu_ollama:
            # models apps pick on Ollama, forwarded by LocalMesh's Ollama API, take the card like any other job
            _tenants["ollama"] = _gg.OllamaTenant("ollama", gpu_ollama[0])
        # programs outside LocalMesh (training runs, other apps' tests) ask for the card with a lease
        _tenants["external"] = _gg.ExternalProgramTenant("external")
        gov = _gg.GpuGovernor(_tenants, "llm", janitor=_gg.OllamaJanitor(gpu_ollama) if gpu_ollama else None,
                              lock_path=gpu_lock_path)

    class _GovernorGate:
        """Pool hook: a generation on the external chat model holds an "llm" lease for its whole run."""

        def _tenant(self, model) -> Optional[str]:
            if gov is None or model is None or model.filename not in external_map:
                return None
            return alt_tenant_of.get(model.filename) or ("llm-alt" if model.filename in alt_filenames else "llm")

        def acquire(self, model) -> bool:
            tenant = self._tenant(model)
            if tenant is None:
                return False
            scope = _chat_scope.get()
            if scope is not None and scope.holding:
                if tenant == scope.tenant:
                    # the run already holds this tenant: a counted no-op (never queued behind its own lease, never
                    # asked to drain it for another tenant)
                    scope.nested += 1
                    return True
                scope.drop_lease()  # never wait for another tenant while holding the run's lease
            if scope is not None:
                _governor_acquire(tenant, scope.cancel)
            else:
                gov.acquire(tenant)
            _load_failures.pop(model.filename, None)  # it loaded: no cool-down any more
            # the switch may just have started this server (the alternate model): forget a cached "down"
            external_map[model.filename].healthy(fresh=True)
            return True

        def release(self, model_id: str) -> None:
            try:
                model = registry.get(model_id)
            except KeyError:
                return
            tenant = self._tenant(model)
            if tenant is None:
                return
            scope = _chat_scope.get()
            if scope is not None and scope.nested and tenant == scope.tenant:
                scope.nested -= 1
                return
            gov.release(tenant)

    _governor_gate = _GovernorGate() if gov is not None else None
    gpu_leases = (_gg.ExternalLeases(gov) if gov is not None
                  and isinstance(gov.tenants.get("external"), _gg.ExternalProgramTenant) else None)
    #: the owner lends the card to another app from the web app (#197)
    gpu_lend = _gg.GpuLend(gpu_leases) if gpu_leases is not None else None
    #: GPU settings the owner changes in the web app, kept next to the database (like the mesh state)
    gpu_settings_path = (db_path.parent / "gpu_settings.json") if db_path is not None else None

    def _load_gpu_settings() -> dict:
        if gpu_settings_path is None:
            return {}
        try:
            data = json.loads(gpu_settings_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_gpu_settings(data: dict) -> None:
        if gpu_settings_path is None:
            return
        gpu_settings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = gpu_settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(gpu_settings_path)

    def _apply_gpu_settings(data: dict) -> None:
        """Release the card after N minutes without chats (off: None)."""
        if gov is None:
            return
        mins = data.get("idle_release_min")
        gov.default_idle_release_s = float(mins) * 60 if isinstance(mins, (int, float)) and mins > 0 else None

    _apply_gpu_settings(_load_gpu_settings())

    #: longest wait for the GPU inside a chat run (a lease, a switch): then a clear error instead of a frozen chat
    _chat_gpu_wait = {"s": float(os.environ.get("LOCALMESH_CHAT_GPU_WAIT_S", "900"))}

    def _governor_acquire(tenant: str, cancel: Optional[threading.Event] = None,
                          notify: Optional[Callable[[str], None]] = None) -> None:
        """A lease for a chat run: Stop ends the wait, and so does the time limit (with words a person reads)."""
        assert gov is not None
        try:
            gov.acquire(tenant, cancel=cancel, notify=notify, timeout_s=_chat_gpu_wait["s"])
        except _gg.TenantStartError:
            raise
        except _gg.GpuBusy as exc:
            if cancel is not None and cancel.is_set():
                raise
            raise _gg.GpuBusy(f"The GPU did not become free for {tenant} within {_chat_gpu_wait['s']:.0f} s "
                              f"({exc}): stop the other job or try again later.") from exc
        except Exception as exc:  # the previous holder did not stop (its own start is a TenantStartError)
            raise _GpuSwitchError(str(exc) or type(exc).__name__) from exc

    def _governor_bring_llm(notify=None, cancel=None, role=None, tenant: Optional[str] = None) -> None:
        """Make sure the chat model this request will use holds the card before a model is picked (it may be
        stopped for a turn): the tenant that will really run the step (the chat's own model, the node-default
        alternate, the main model for images), or `tenant` when the caller knows it (an API request).
        A chat's own model is taken once and kept for the whole run."""
        if gov is None:
            return
        scope = _chat_scope.get()
        if tenant is not None:
            if gov.holder == tenant and not gov.switching:
                return
            gov.acquire(tenant, cancel=cancel, notify=notify)
            gov.release(tenant)
            return
        tenant = _chat_target_tenant(role)
        if scope is not None:
            if scope.holding and tenant == scope.tenant:
                return
            if scope.active and tenant == scope.tenant and scope.lease_ok and scope.hold(notify):
                return
            tenant = _chat_target_tenant(role)  # a failed hold falls back to Auto
            if scope.holding and tenant != scope.tenant:
                scope.drop_lease()
        if gov.holder == tenant and not gov.switching:
            return
        if scope is not None:
            _governor_acquire(tenant, cancel, notify)
        else:
            gov.acquire(tenant, cancel=cancel, notify=notify)
        gov.release(tenant)

    def _wait_for_external(role, cancel_event, notify) -> None:
        """Hold a step while the external server for its role is paused (e.g. Qwen4 stopped for a FLUX turn)."""
        if not external_map:
            return
        if gov is not None:
            try:
                _governor_bring_llm(notify, cancel_event, role)
            except _gg.GpuBusy:
                if cancel_event is not None and cancel_event.is_set():
                    return  # Stop: the pipeline sees it and ends the run as cancelled
                raise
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
    # what each peer can do (GET /api/node/capabilities on each), fetched in the background; the scheduler reads
    # its states (a peer refusing our token is never picked, a forced one is refused with the reason)
    from localmesh.mesh.catalogue import PeerCatalogue

    peer_catalogue = PeerCatalogue(mesh_coord)
    mesh_coord.peer_states = peer_catalogue.state_of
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
        pool.substitute = lambda model, has_images: _variant_for(model, has_images)  # noqa: E731
        pool.substitute_failed = lambda model, exc: _chat_substitute_failed(model, exc)  # noqa: E731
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

    from localmesh.runtime.embedder import Embedder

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
    # personal memory (#152, step 8): rows in sessions.db, off until the owner turns it on
    personal_memory: Optional[MemoryStore] = MemoryStore(store.db_path) if store is not None else None
    # a project's uploaded files and linked KB folders (#153)
    project_sources: Optional[ProjectSources] = None
    if store is not None and kb is not None:
        project_sources = ProjectSources(store, kb, ((db_path.parent if db_path is not None else default_localmesh_dir())
                                                     / "projects"))

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        from localmesh.security import install_access_log_redaction

        install_access_log_redaction()  # after uvicorn configured its loggers
        if lan_responder is not None:
            lan_responder.start()
        if mesh_coord.peers:
            peer_catalogue.refresh_in_background()  # the first catalogue, so Devices does not start "configured"
        try:
            yield
        finally:
            if lan_responder is not None:
                lan_responder.stop()
            state["pool"].close()
            forwarder.close()
            job_log.close()  # this instance's jobs count as gone for the next start
            if gpu_leases is not None:
                gpu_leases.close()  # their locks go: a stopped LocalMesh never keeps the GPU lock file
            if gov is not None:
                gov.close()  # and its park lock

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
            if device is not None and device.get("scope") == "peer":
                mark = _REQUEST_ORIGIN.set(f"peer:{device.get('id')}")
                try:
                    return await call_next(request)
                finally:
                    _REQUEST_ORIGIN.reset(mark)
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
            "context_budget": _effective_budget().model_dump(),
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
        try:  # how long an answer and how much chat this node handles (a smaller node in front of it adopts that)
            _lb = _local_budget()
            max_out: Optional[int] = int(_lb.max_output_tokens)
            ctx_info: Optional[dict] = {k: int(getattr(_lb, k)) for k in _MEMORY_FIELDS}
        except Exception:
            max_out, ctx_info = None, None
        return {
            "status": "ok",
            "max_output_tokens": max_out,
            "context": ctx_info,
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
            "variant": _variant_payload(),
            "media": {"images": images is not None, "speech": speech is not None,
                      "video": gov is not None and "video" in gov.tenants,
                      "music": gov is not None and "music" in gov.tenants},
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

        # node_name: the top bar shows it on Home ("home-pc · 6 models ready")
        # chat_models: what a chat may choose in the composer (#149), "Auto" (null) besides; never the node default
        return {**_build_system_payload(), "build": build_info(), "variant": _variant_payload(),
                "chat_models": [{k: v for k, v in m.items() if k != "filename"} for m in _chat_models()],
                "node_name": (platform.node() or "").split(".")[0][:40]}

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

    @app.get("/api/profiles")
    def list_profiles() -> dict:
        return {"profiles": [p.model_dump() for p in WORK_PROFILES.values()]}

    @app.get("/api/sessions")
    def list_sessions(
        limit: int = 50, before: Optional[str] = None, archived: int = 0, project: Optional[str] = None
    ) -> dict:
        """One page of chats, pinned first; `next_cursor` (None on the last page) is the `before` of the next.
        `project`: a project's id for its chats only, "none" for the chats with no project (#152)."""
        if store is None:
            return {"sessions": [], "next_cursor": None}
        scope: Any = UNSET
        if project is not None and project.strip():
            wanted = project.strip()
            if wanted.lower() == "none":
                scope = None
            else:
                if store.get_project(wanted) is None:
                    raise HTTPException(status_code=404, detail="Project not found.")
                scope = wanted
        rows, cursor = store.list_sessions_page(
            max(1, min(int(limit), 200)), before=before or None, archived=bool(archived), project=scope
        )
        return {"sessions": rows, "next_cursor": cursor}

    @app.get("/api/sessions/search")
    def search_sessions(q: str = "", limit: int = 20) -> dict:
        """Full-text search over every chat's title and messages (archived included), one result per chat."""
        query = q.strip()[:200]
        if store is None or not query:
            return {"results": [], "query": query}
        return {"results": store.search_sessions(query, limit=max(1, min(int(limit), 50))), "query": query}

    @app.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, req: SessionUpdateRequest) -> dict:
        if store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        if req.title is not None and not clean_title(req.title):  # blank or only zero-width characters
            raise HTTPException(status_code=422, detail="The title cannot be empty.")
        extra: dict[str, Any] = {}
        if "model_pref" in req.model_fields_set:
            # the chat's own model: one of this node's chat models, or null / "auto" for Auto
            pref = (req.model_pref or "").strip().lower()
            if pref == "auto":
                pref = ""
            if pref and pref not in _chat_model_ids():
                raise HTTPException(status_code=422, detail=f"Unknown chat model {pref!r}: choose one of "
                                    f"{sorted(_chat_model_ids())} or null (Auto).")
            extra["model_pref"] = pref or None
        if "project_id" in req.model_fields_set:
            extra["project_id"] = (req.project_id or "").strip() or None  # null or "": out of any project
        try:
            row = store.update_session(session_id, title=req.title, pinned=req.pinned, archived=req.archived, **extra)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"status": "ok", "session": row}

    # ---- projects (#152): a named container of chats in sessions.db. Same access as the chats: the main token
    # or a full-scope device token (the scope middleware keeps peer and api tokens out of /api/projects).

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
        if store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        return store

    @app.get("/api/projects")
    def list_projects(archived: int = 0, q: str = "") -> dict:
        if store is None:
            return {"projects": []}
        return {"projects": store.list_projects(archived=bool(archived), q=q[:200])}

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
        if project_sources is not None:
            row["sources"] = project_sources.summary(project_id)  # a count per state (#153)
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
        if project_sources is not None:
            project_sources.drop_project(project_id)  # its uploads and their chunks (the rows went with the project)
        for sid in deleted:
            memory.clear(sid)
        return {"status": "ok", "project_id": project_id, "deleted_sessions": deleted}

    @app.post("/api/sessions/{session_id}/variant")
    def make_variant(session_id: str, req: VariantRequest) -> dict:
        """A variant (#152): the chat copied (up to `up_to_message_id`) into the same project, with `variant_of`
        set to the original. Deleting the original later keeps the variant."""
        st = _project_store()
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

    # ---- personal memory (#152, step 8): off by default. Reading it has the chats' access (the main token or a
    # full-scope device token); every write (the switch included) is owner-only (D9), like export and restore.

    def _memory_store() -> MemoryStore:
        if personal_memory is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        return personal_memory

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
        if personal_memory is None:
            return {"enabled": False, "items": [], "proposals": [], "text_max": MEMORY_TEXT_MAX}
        return _memory_payload(personal_memory)

    @app.put("/api/memory/settings")
    def set_memory_settings(req: MemorySettingsRequest, request: Request) -> dict:
        _require_owner(request)
        mem = _memory_store()
        mem.set_enabled(req.enabled)
        return {"status": "ok", "enabled": mem.enabled()}

    @app.post("/api/memory")
    def create_memory_item(req: MemoryCreateRequest, request: Request) -> dict:
        _require_owner(request)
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
        _require_owner(request)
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
        _require_owner(request)
        if not _memory_store().delete_item(memory_id):
            raise HTTPException(status_code=404, detail="Memory item not found.")
        return {"status": "ok"}

    @app.delete("/api/memory")
    def delete_all_memory(request: Request, confirm: str = "") -> dict:
        """Every item and every pending proposal: only with `?confirm=all` (a plain DELETE deletes nothing)."""
        _require_owner(request)
        if confirm != "all":
            raise HTTPException(status_code=400, detail="Deleting the whole memory needs confirm=all.")
        return {"status": "ok", "deleted": _memory_store().delete_all()}

    @app.post("/api/memory/proposals/{proposal_id}/accept")
    def accept_memory_proposal(proposal_id: str, request: Request,
                               req: Optional[MemoryAcceptRequest] = None) -> dict:
        _require_owner(request)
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
        _require_owner(request)
        if not _memory_store().dismiss_proposal(proposal_id):
            raise HTTPException(status_code=404, detail="Proposal not found (already answered?).")
        return {"status": "ok"}

    @app.get("/api/sessions/{session_id}/messages/{message_id}/context")
    def get_message_context(session_id: str, message_id: int) -> dict:
        """What the model was given for one answer (#153): the `message_context` rows saved with it, in order (project
        instructions, the knowledge-base outcome, the numbered excerpts). Read as saved, never rebuilt, so it stays
        true after a restart and after the sources change. `detail` is returned parsed when it holds JSON."""
        if store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        rows = store.get_message_context(message_id, session_id)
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
        telemetry = store.message_telemetry(message_id) or {}
        web = telemetry.get("web_search")
        return {"session_id": session_id, "message_id": message_id, "rows": out,
                "kb_status": kb_row["status"] if kb_row else None,
                "excerpts": sum(1 for r in out if r["kind"] == "kb" and r.get("cite_n") is not None),
                # None: not recorded (an answer saved before the web search was noted with it)
                "web_search": web if isinstance(web, bool) else None}

    def _excerpt_current(row: dict) -> str:
        """Whether a saved excerpt still matches its source (#153): unchanged | changed | removed | unknown. An upload
        whose bytes are gone from the index but whose name the project still holds was replaced: `changed`."""
        if kb is None:
            return "unknown"
        ref = str(row.get("ref") or "")
        try:
            current = kb.excerpt_state(ref, row.get("chunk_index"), row.get("content_hash"))
        except Exception:
            _log.warning("could not compare a saved excerpt with its source", exc_info=True)
            return "unknown"
        if current == "removed" and project_sources is not None and ref.startswith(PROJECT_SOURCE_PREFIX):
            pid = ref[len(PROJECT_SOURCE_PREFIX):].split(":", 1)[0]
            detail = row.get("detail") if isinstance(row.get("detail"), dict) else {}
            name = str((detail or {}).get("name") or "")
            try:
                if name and project_sources.has_upload_named(pid, name):
                    current = "changed"
            except Exception:
                _log.warning("could not read the project's sources", exc_info=True)
        return current

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        if store is None:
            raise HTTPException(status_code=404, detail="Session storage unavailable.")
        data = store.get_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found.")
        # A read never changes the live conversation (another device may be in the middle of it): the memory is
        # filled from the store only when it does not hold this chat yet (after a restart), and nothing in it
        # (images, documents, turns) is cleared.
        with active_runs_lock:
            running = active_runs.get(session_id, {}).get("status") == "running"
        if not running and not memory.has_history(session_id):
            msgs = data["messages"]
            # each question with the answer right after it: a lone message (a media request whose result
            # never came, a turn of another device in between) must not shift every later pair
            for prev, cur in zip(msgs, msgs[1:]):
                if prev["role"] == "user" and cur["role"] == "assistant":
                    memory.record_turn(session_id, prev["content"], cur["content"])
        known = {name for name, _ in memory.document_names(session_id)}
        for fname, raw_content in store.load_session_files(session_id).items():
            if fname not in known:
                memory.add_document(session_id, fname, raw_content)
        data["attached_files"] = [{"name": n, "size": size} for n, size in memory.document_names(session_id)]
        data["compaction"] = memory.compaction_info(session_id)  # the context meter shows it on restore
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
                "stored_name": req.filename,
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
            # the name the chat keeps it under (a workbook becomes .csv): the composer removes it by this name
            "stored_name": doc_name,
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
            "stored_name": doc.name,
            "size_bytes": doc.size_bytes,
            "ui_artifact": artifact.model_dump(),
        }

    @app.post("/api/upload/remove")
    def remove_upload(req: RemoveUploadRequest) -> dict:
        """Take an attachment out of a chat before the next message (the × on its chip in the composer)."""
        removed = memory.remove_document(req.session_id, req.filename)
        removed = memory.remove_image(req.session_id, req.filename) or removed
        if store is not None:
            try:
                removed = store.delete_session_file(req.session_id, req.filename) or removed
            except OSError:
                _log.exception("could not remove the uploaded file")
        return {"status": "ok", "filename": req.filename, "removed": removed}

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
        with active_runs_lock:
            ev = active_cancels.get(req.session_id)
            current = (active_runs.get(req.session_id) or {}).get("request_id")
        if req.request_id and current and req.request_id != current:
            return {"status": "ok", "session_id": req.session_id, "cancelled": False}  # an older turn: already over
        if ev is not None:
            ev.set()
        return {"status": "ok", "session_id": req.session_id, "cancelled": ev is not None}

    @app.get("/api/run/status/{session_id}")
    def run_status(session_id: str) -> dict:
        with active_runs_lock:
            entry = active_runs.get(session_id)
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

    def _node_name() -> str:
        import platform

        return (platform.node() or "").split(".")[0][:40] or "this node"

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
        entry = peer_catalogue.entry_of(peer.name) or {}
        chat = (entry.get("functions") or {}).get("chat") or {}
        for m in chat.get("models") or []:
            if role.value in (m.get("roles") or []):
                return str(m.get("name") or m.get("id") or role.value)
        return role.value

    def _media_route(kind: str) -> dict[str, Any]:
        fwd = forwarder.preview(kind)  # a rule for this kind (#151): made on the allowed GPU node, or refused
        if fwd is not None and not fwd.get("fallback"):
            return fwd
        caps = app.state.ctx.node_capabilities()  # routes_mesh sets it (GET /api/node/capabilities, cached)
        fn = (caps.get("functions") or {}).get({"image": "images", "part": "parts"}.get(kind, kind)) or {}
        out = {"where": "local", "node": _node_name(), "model": fn.get("model"), "reason": "media_local",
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
        mesh_on = bool(mesh_coord.peers)
        pref = (req.node or mesh_coord.preferred_node or "auto").strip() or "auto"
        base: dict[str, Any] = {"mesh": mesh_on, "preferred_node": pref, "refused": False, "refusal": None,
                                "steps": [], "estimated_plan": False, "node_state": None}
        if req.mode == "on_device":
            out = {**base, "where": "device", "node": None, "model": None, "reason": "on_device"}
        elif req.mode != "chat":
            out = {**base, **_media_route(req.mode)}
        else:
            explicit_roles = resolve_explicit_roles(req.roles, req.profile)
            sid = req.session_id
            has_images = req.attachments == "images" or bool(memory.get_images(sid) if sid else [])
            routing = memory.build_routing_context(sid, req.prompt) if sid else req.prompt
            preview = state["pipeline"].preview_route(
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
                    steps.append({"role": st.role.value, "where": "local", "node": _node_name(),
                                  "model": st.local_model.name if st.local_model is not None else None,
                                  "reason": st.reason})
            if preview.refusal:
                out = {**base, "where": "refused", "node": pref, "model": None,
                       "reason": steps[0]["reason"] if steps else "refused", "refused": True,
                       "refusal": preview.refusal, "steps": steps}
            else:
                last = steps[-1] if steps else {"where": "local", "node": _node_name(), "model": None,
                                                "reason": "single_node"}
                out = {**base, "where": last["where"], "node": last["node"], "model": last["model"],
                       "reason": last["reason"], "steps": steps, "estimated_plan": preview.estimated_plan}
                if last["where"] == "peer":
                    out["node_state"] = peer_catalogue.state_of(str(last["node"]))
        why = _ROUTE_WHY.get(out.get("reason") or "", "")
        out["message"] = out["refusal"] or out.get("notice") or why.format(peer=out.get("node") or "")
        return out

    def _forced_refusal(req: StreamRunRequest) -> Optional[str]:
        """The refusal a send gets when it is pinned to a peer that cannot be used (same text as the preview)."""
        pref = (mesh_coord.preferred_node or "auto").strip().lower()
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
                    exclusive: bool = False) -> tuple[Iterator[str], threading.Event]:
        """Start a chat run: its SSE events and the event that cancels it (used by the chat and the voice mode).

        `exclusive` (the chat): one generating turn per chat. A second send while one runs (another device or
        tab) gets 409 instead of overwriting the first turn's state and cancel; the other device can follow the
        running answer with /api/run/status."""
        refusal = _forced_refusal(req)
        if refusal:
            # the route preview said so with the same words: nothing is run elsewhere without saying so (D4)
            raise HTTPException(status_code=503, detail=refusal)
        _ensure_external_reservation()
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
            if req.regenerate and store is not None and not store.can_replace_last(req.session_id, req.prompt):
                raise HTTPException(status_code=409, detail="This chat changed since that answer (a newer message "
                                    "or a media result): ask again instead of regenerating.")
            with active_runs_lock:  # check and register in one step: two sends cannot both pass
                current = active_runs.get(req.session_id)
                current_cancel = active_cancels.get(req.session_id)
                # a run whose response never started (the client left before the first byte) is not a turn
                stale = (current is not None and not current.get("worker_started")
                         and time.time() - float(current.get("started_at") or 0) > 30)
                if (exclusive and current is not None and current.get("status") == "running" and not stale
                        and not (current_cancel is not None and current_cancel.is_set())):
                    raise HTTPException(status_code=409, detail="A response is already being generated in this "
                                        "chat (on another device or tab). Wait for it or stop it, then send again.")
                if req.regenerate and current is not None and current.get("status") == "running" and not stale:
                    raise HTTPException(status_code=409, detail="A response is still being generated for this chat.")
                active_cancels[req.session_id] = cancel_ev
                active_runs[req.session_id] = run_entry
                if current is not None and current is not run_entry and current.get("status") == "running":
                    replaced = current  # a stale or stopped run whose place is taken: it is over
                if len(active_runs) > 20:
                    removable = [
                        (k, v.get("started_at", 0.0))
                        for k, v in active_runs.items()
                        if k != req.session_id and v.get("status") != "running"
                    ]
                    removable.sort(key=lambda item: item[1])
                    for k, _ in removable[: len(active_runs) - 20]:
                        active_runs.pop(k, None)
            # outside the registry's lock: an answer cut by a restart shows as interrupted in Activity (the chat
            # holds the request: no Retry); a run replaced here is marked as over
            job_log.create(run_entry["id"], "chat", state="running", phase="running",
                           title=str(req.prompt or "")[:120], session_id=req.session_id,
                           created_at=run_entry["started_at"],
                           not_retryable_reason="Answers are sent again from their chat.")
            run_entry._log = job_log
            if replaced is not None:
                replaced.update(status="error", error="Replaced by a newer request in this chat.")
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

        # re-read per run: the external server may have come back (or gone), a mesh peer may write the answers
        budget = _effective_budget()
        # the chat's own model (#149): the one the request carries (null = Auto), else the one saved with the chat
        # (Regenerate, the voice mode); stored with the turn only when the request names a valid one or Auto
        if "model_pref" in req.model_fields_set:
            pref = (req.model_pref or "").strip().lower()
            pref = "" if pref == "auto" else pref
            persist = bool(req.session_id) and (not pref or pref in _chat_model_ids())
        else:
            pref = (store.get_model_pref(req.session_id) or "") if store is not None and req.session_id else ""
            persist = False

        def _model_scope() -> "_ChatModelScope":
            return _ChatModelScope(pref or None, persist=persist, cancel=cancel_ev)

        # the chat's project, read for this turn (#152): a chat moved out stops getting the instructions on its next
        # turn, and a Regenerate gets the instructions as they are now
        project = (store.project_for_turn(req.session_id, (req.project_id or "").strip() or None)
                   if store is not None and req.session_id else None)

        def _guarded() -> Iterator[str]:
            """A run that fails before its worker starts (bad role, web search, KB) must not stay "running" and
            keep the job counter up forever (that blocked rewind and the external-model reservation)."""
            if run_entry is not None:
                run_entry["worker_started"] = True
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
                    guidance=guidance,
                    answer_filter=answer_filter,
                    model_scope=_model_scope,
                    project=project,
                    kb_scope=(project_sources.scope(project["project_id"])
                              if project is not None and project_sources is not None else None),
                    kb_unreadable=(project_sources.unreadable(project["project_id"])
                                   if project is not None and project_sources is not None else ()),
                    personal_memory=personal_memory,
                    memory_proposals=guidance is None,  # not in voice mode: the line would be spoken
                )
            except Exception as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
                _log.warning("run for session %s failed before it started: %s", req.session_id, detail)
                if run_entry is not None:
                    with active_runs_lock:
                        run_entry.update(status="error", error=str(detail))
                _cleanup()
                yield _format_sse("error", {"message": str(detail)})

        return _guarded(), cancel_ev

    @app.post("/api/run/stream")
    def stream_run(req: StreamRunRequest) -> StreamingResponse:
        events, _cancel = _run_stream(req, exclusive=True)
        with active_runs_lock:
            request_id = (active_runs.get(req.session_id or "") or {}).get("request_id", "")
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
            if holder in alt_tenant_of.values() and gov.holder_busy():
                # an alternate model is answering: short retry (the bridge retries by itself up to 30 s)
                label = next(iter(external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by the alternate model, so {label} is paused. Retry in about 30 s.",
                                      err_type="gpu_turn", extra={"holder": holder, "model": label, "retry_after_s": 30})
            if holder != "llm" and holder is not None and gov.holder_busy():
                # another job is working on the card: say so at once (the phone shows "Omen busy")
                retry = 300 if holder == "video" else 90 if holder == "music" else 60
                label = next(iter(external_map.values())).label
                return _UpstreamError(503, f"The GPU is in use by {holder}, so {label} is paused. Retry in about {retry} s.",
                                      err_type="gpu_turn", extra={"holder": holder, "model": label, "retry_after_s": retry})
            try:
                # idle holder: switch now (about a minute) and serve the request, on the model it will really use
                # (an image stays on the main model even with the alternate as the node default)
                need = None
                try:
                    need = _governor_gate._tenant(_resolve_direct_model(model_name, has_images)) \
                        if _governor_gate is not None else None
                except Exception:
                    need = None
                _governor_bring_llm(tenant=need or "llm")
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
        """The alternate model of the variant setting: the first one configured."""
        first = next((f for f, t in alt_tenant_of.items() if t == "llm-alt"), None)
        return next((m for m in registry.models if m.filename == first), None) if first else \
            next((m for m in registry.models if m.filename in alt_filenames), None)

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
        if alt_default["on"] and not has_images and spec is not None and spec.filename in external_map \
                and spec.filename not in alt_filenames:
            alt = _alt_spec()
            if alt is not None:
                return alt
        return spec

    def _variant_payload() -> dict:
        alt = _alt_spec() if alt_filenames else None
        return {"available": alt is not None, "default": "alt" if alt_default["on"] and alt is not None else "main",
                "alt_model": alt.id if alt is not None else None}

    # ---- the chat's own model (#149): per chat, per request, never the node default ------------------------
    #: the run's _ChatModelScope, set in the chat's worker thread only (IDE and API requests never see one)
    _chat_scope: contextvars.ContextVar[Optional["_ChatModelScope"]] = contextvars.ContextVar("lm_chat_model",
                                                                                              default=None)

    def _spec_of_file(filename: str) -> Optional[ModelSpec]:
        """The catalog entry for a weights file: its coder entry (the chat's), else the first one."""
        same = [m for m in registry.models if m.filename == filename]
        return next((m for m in same if m.role == SpecialistRole.CODER), same[0] if same else None)

    def _main_chat_spec() -> Optional[ModelSpec]:
        """The node's main chat model: the external server's (the "llm" GPU tenant), else the best local one."""
        main_file = next((f for f in external_map if f not in alt_filenames), None)
        if main_file is not None:
            return _spec_of_file(main_file)
        try:
            return registry.select_best_model(SpecialistRole.CODER, state["profile"], prefer_available=True)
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
        alt_on = bool(alt_default["on"] and alt_filenames)
        first_alt = _alt_spec() if alt_filenames else None
        if main is not None:
            out.append({"id": _base_id(main.id), "name": _short_model_name(main), "node": node,
                        "tenant": "llm" if gov is not None else None, "filename": main.filename,
                        "vision": bool(main.mmproj_filename), "default": not alt_on})
        tenants = sorted({f: alt_tenant_of.get(f, "llm-alt") for f in alt_filenames}.items(),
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
                elif gov is not None and self.tenant and self.tenant not in gov.tenants:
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
            if self.holding and gov is not None and self.tenant:
                self.holding = False
                self.nested = 0
                gov.release(self.tenant)

        def _label(self) -> str:
            return self.entry["name"] if self.entry else str(self.pref)

        def hold(self, notify: Optional[Callable[[str], None]] = None) -> bool:
            """Take the chosen model's GPU tenant for the rest of the run (once). False when it could not be had
            (the run then goes on with Auto, said in the answer)."""
            if not self.lease_ok or gov is None or not self.tenant:
                return False
            if self.holding:
                return True
            try:
                _governor_acquire(self.tenant, self.cancel, notify)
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
        if role is not None and _governor_gate is not None:
            step_images = bool(scope is not None and scope.has_images and role == SpecialistRole.VISION)
            try:
                spec = registry.select_best_model(role, state["profile"], prefer_available=True)
            except Exception:
                spec = None
            if spec is not None:
                chosen = scope.peek(spec, step_images) if scope is not None else None
                tenant = _governor_gate._tenant(chosen if chosen is not None else _node_default_for(spec, step_images))
                if tenant is not None:
                    return tenant
        if scope is not None and scope.active and scope.tenant:
            return scope.tenant
        if alt_default["on"] and alt_filenames:
            alt = _alt_spec()
            if alt is not None:
                return alt_tenant_of.get(alt.filename, "llm-alt")
        return "llm"

    def _chat_substitute_failed(model: ModelSpec, exc: BaseException) -> bool:
        scope = _chat_scope.get()
        return scope.load_failed(model, exc) if scope is not None else False

    def _resolve_direct_model(model_name: str, has_images: bool):
        return _variant_for(_resolve_direct_model_main(model_name, has_images), has_images)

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

    _MEMORY_FIELDS = ("max_history_chars", "max_doc_chars", "max_turns", "handoff_token_budget", "max_output_tokens")

    def _local_budget():
        return _context_budget_for(state["profile"], state["context_preset"]) if external_map else state["context_budget"]

    def _effective_budget():
        """This node's budget, raised to the one of the stronger mesh peer that will write the answers (a small
        node in front of omen remembered only ~1.6K tokens of chat). Applied to the conversation memory."""
        budget = _local_budget()
        pref = mesh_coord.preferred_node.lower()
        if pref != "local":
            local_tier = int(state["profile"].tier)
            for peer in list(mesh_coord.peers):
                if not peer.enabled or (pref != "auto" and peer.name.lower() != pref):
                    continue
                try:
                    h = mesh_coord.cached_health(peer)
                except Exception:
                    continue
                tier = h.tier_level if h.tier_level is not None else peer.tier
                if not h.online or not h.context or (pref == "auto" and tier <= local_tier):
                    continue
                # the reply length is the pipeline's business per step (a local fallback must not be asked for 32K)
                budget = budget.model_copy(update={
                    k: max(getattr(budget, k), int(h.context.get(k) or 0)) for k in _MEMORY_FIELDS
                    if k != "max_output_tokens"})
        memory.apply_budget(max_turns=budget.max_turns, max_history_chars=budget.max_history_chars,
                            max_doc_chars=budget.max_doc_chars)
        return budget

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
                token_budget=_effective_budget().handoff_token_budget,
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


    # -- images and speech (brokered services, see runtime/media.py) ----------------------------
    images = ImageWorker(image_worker, token=image_worker_token) if image_worker else None
    speech = SpeechService(speech_url, api_key=speech_api_key, voice=speech_voice) if speech_url else None
    # local Piper voices (localmesh voice install): fast speech for the voice mode
    from localmesh.runtime.piper import PiperTTS

    piper_tts = piper if piper is not None else (None if mock else PiperTTS())
    # local Whisper (localmesh voice install whisper): accurate transcription without the speech server
    from localmesh.runtime.whisper import LocalWhisper

    whisper = whisper_stt if whisper_stt is not None else (None if mock else LocalWhisper())
    if whisper is not None and not mock:
        whisper.warm()
    from localmesh.characters import Characters

    characters = Characters()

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

    def _flux_lease(cancel: Optional[threading.Event] = None, on_phase: Optional[Callable[[str, str], None]] = None):
        """With the governor the image worker renders only in a flux turn LocalMesh prepared. `cancel` stops the
        wait for that turn (Stop in Activity); `on_phase` hears the queue, the GPU switch and the model load."""
        if gov is not None and "flux" in gov.tenants:
            return gov.lease("flux", timeout_s=900, cancel=cancel, on_phase=on_phase)
        return _nullcontext()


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


    # -- the media library: every image, video and part, kept on disk (see storage/library.py) ---
    from localmesh.storage.library import LibraryError, MediaLibrary, media_type as _lib_media_type, sweep_old_dirs  # noqa: F401 (routes_tools)

    library = MediaLibrary((db_path.parent / "library") if db_path is not None else (default_localmesh_dir() / "library"))
    if store is not None:  # rotation unfiles what it removes from every project (#152)
        def _unfile_rotated(ids: list[str]) -> None:
            for item_id in ids:
                store.delete_items_for_ref("media", item_id)

        library.on_removed = _unfile_rotated
    image_jobs: dict[str, dict] = {}  # images being generated now (synchronous requests), for /api/jobs

    # -- the job log (~/.localmesh/jobs.db): long jobs survive a restart as "interrupted", with Retry --------
    import platform as _platform

    from localmesh.storage.jobs import JobLog, LoggedJob, job_state as _job_state  # noqa: F401 (routes)

    job_log = JobLog((db_path.parent / "jobs.db") if db_path is not None else None,
                     node=(_platform.node() or "").split(".")[0][:40])

    def _foreign_gpu_report() -> dict:
        """Programs LocalMesh does not run that hold the GPU now: reported, never touched (read-only checks)."""
        out: dict[str, Any] = {}
        try:
            if gov is not None and gov.foreign_lock():
                out["gpu_lock"] = gov.foreign_lock()
            if gpu_leases is not None:
                progs = [x.get("program") for x in gpu_leases.status() if x.get("program")]
                if progs:
                    out["leases"] = progs
        except Exception:
            _log.exception("could not read who else holds the GPU")
        return out

    for _jid in job_log.reconcile(_foreign_gpu_report())["interrupted"]:
        # the chat a media job was asked from says it was cut short (a deleted chat stays deleted)
        _row = job_log.get(_jid) or {}
        if _row.get("kind") in ("image", "video", "music", "part") and _row.get("session_id"):
            from localmesh import media_chat as _media_chat

            _media_chat.failed(store, _row["session_id"], _row["kind"], "interrupted by a restart")

    #: set while Retry sends a stored request through its route: the request is already in its chat
    _retrying = threading.local()

    def _in_retry() -> bool:
        return bool(getattr(_retrying, "on", False))
    #: kind -> f(stored request) -> new job snapshot: Retry sends the request through its normal route
    job_submitters: dict[str, Any] = {}

    # -- resubmit keys (#146): the same Idempotency-Key (header or body field) answers with the same job ------
    idem_lock = threading.RLock()

    def _idem_key(request: Optional[Request], extra: Optional[dict] = None) -> Optional[str]:
        """The resubmit key of a request. A client's key is scoped to its token (or "local" without one), so two
        devices cannot collide and no client can reach LocalMesh's own "retry:<id>" keys (request None)."""
        key = (request.headers.get("idempotency-key") if request is not None else None) \
            or (extra or {}).get("idempotency_key")
        key = str(key or "").strip()[:200]
        if not key:
            return None
        if request is None:
            return key  # LocalMesh's own (Retry)
        import hashlib

        auth = request.headers.get("authorization", "")
        tok = (auth[7:] if auth.lower().startswith("bearer ") else "") or request.headers.get("x-localmesh-token", "") \
            or request.headers.get("x-api-key", "") or request.query_params.get("token", "")
        scope = hashlib.sha256(tok.strip().encode()).hexdigest()[:12] if tok.strip() else "local"
        return f"c:{scope}:{key}"

    def _drop_session(req: Any, request: Optional[Request]) -> None:
        """A request from another node never names a chat of this one (#151): its session_id is ignored."""
        from localmesh.mesh.forward import is_hop

        if not (_REQUEST_ORIGIN.get() or is_hop(request)):
            return
        if isinstance(getattr(req, "model_extra", None), dict):
            req.model_extra.pop("session_id", None)
        if getattr(req, "session_id", None) is not None:
            req.session_id = None

    def _body_hash(req: Any) -> str:
        """The request a key was first used for (without the key itself): the same key with another body is refused."""
        import hashlib
        import json as _json

        try:
            body = req.model_dump(mode="json")
        except Exception:
            body = dict(req)
        body.pop("idempotency_key", None)
        return hashlib.sha256(_json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:32]

    def _key_conflict(kind: str, key: str, body_hash: str) -> Optional[str]:
        """The job an earlier submit with this key started, or None; HTTP 422 when the key came with another
        request (called with idem_lock held)."""
        prev = job_log.key_job(kind, key)
        if prev is None:
            return None
        job_id, old_hash = prev
        if old_hash and body_hash and old_hash != body_hash:
            raise HTTPException(status_code=422, detail="This Idempotency-Key was already used for a different request.")
        return job_id if job_log.get(job_id) is not None else None

    #: keys whose first submit is still starting its job: (kind, key) -> hash of its request. Held only in
    #: memory (one LocalMesh per job log): a crash mid-start leaves no reservation behind
    idem_pending: dict[tuple[str, str], str] = {}

    def _idem_reserve(kind: str, key: str, body_hash: str, wait_s: float = 120.0) -> Optional[str]:
        """The job an earlier submit with this key started, or None once this submit holds the key. The lock is
        held only to check and reserve the key, never while a job starts (that may ask another node, #151): a
        second submit with the same key waits for the first to settle; other keys go on."""
        deadline = time.monotonic() + wait_s
        while True:
            with idem_lock:
                pending = idem_pending.get((kind, key))
                if pending is None:
                    prev = _key_conflict(kind, key, body_hash)
                    if prev is not None:
                        return prev
                    idem_pending[(kind, key)] = body_hash
                    return None
                if pending and body_hash and pending != body_hash:
                    raise HTTPException(status_code=422,
                                        detail="This Idempotency-Key was already used for a different request.")
            if time.monotonic() > deadline:
                raise HTTPException(status_code=409, detail="A request with this Idempotency-Key is still starting: "
                                                            "try again in a moment.")
            time.sleep(0.05)

    def _idem_settle(kind: str, key: str, job_id: Optional[str], body_hash: str = "") -> None:
        """The reserved key now names the job it started (or is let go: nothing was started)."""
        with idem_lock:
            if job_id:
                job_log.claim_key(kind, key, job_id, body_hash)
            idem_pending.pop((kind, key), None)

    def _idempotent(kind: str, key: Optional[str], lookup: Callable[[str], Any], create: Callable[[], Any],
                    body_hash: str = "") -> Any:
        """`create()` once per key: a second submit with the key (double tap, reconnect, Retry pressed twice) gets
        the existing job's current snapshot instead of a second job. Keys expire after a day; a failed job lets its
        key go. The snapshot is read after the lock (it may ask a worker for its progress)."""
        if not key:
            return create()
        prev = _idem_reserve(kind, key, body_hash)
        if prev is None:
            job_id: Optional[str] = None
            try:
                res = create()
                if isinstance(res, dict) and res.get("id"):
                    job_id = str(res["id"])
                return res
            finally:
                _idem_settle(kind, key, job_id, body_hash)
        old = lookup(prev)
        if isinstance(old, dict):
            return {**old, "idempotent_replay": True}
        return JSONResponse(status_code=409, content={"detail": "The job of this Idempotency-Key is no longer known."})

    from localmesh.storage.jobs import JobFinished as _JobFinished

    def _stop_job(kind: str, job: Optional[dict], job_id: str, worker_cancel: Optional[Callable[[], Any]] = None) -> dict:
        """Stop a job: the stop is requested (never "stopped" here), the job's cancel event is set and the worker is
        told; a worker that refuses or cannot be reached makes it "stop_failed" with the reason. "stopped" comes
        only from the job's own end (see LoggedJob)."""
        if job is None:
            raise HTTPException(status_code=404, detail=f"No such {kind} job.")
        if isinstance(job, LoggedJob):
            try:
                job.request_stop()
            except _JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
        job.setdefault("_cancel", threading.Event()).set()
        if worker_cancel is not None:
            try:
                err = worker_cancel()
            except Exception as exc:
                err = f"The worker could not be told to stop ({type(exc).__name__})."
            if isinstance(err, str) and err and isinstance(job, LoggedJob):
                job.stop_failed(err)
        stop = job.get("stop") or {}
        return {"status": stop.get("state") or "stop_requested", "kind": kind, "id": job_id, "stop": stop or None}

    def _track_job(kind: str, job: dict, request: Optional[dict] = None, *, retryable: bool = True,
                   not_retryable_reason: str = "", title: Optional[str] = None, bucket: str = "") -> "LoggedJob":
        """A new job, written to the job log now and on each state change (the dict keeps its shape). `bucket`:
        its parameters as estimates compare them (same kind and bucket = comparable durations)."""
        origin = _REQUEST_ORIGIN.get() or None  # started by another node: only it may follow it (#151)
        job_log.create(str(job["id"]), kind, state=_job_state(kind, job.get("status")),
                       title=(title if title is not None else str(job.get("title") or job.get("prompt") or ""))[:120],
                       session_id=job.get("session_id"), request=request, retryable=retryable and bool(request),
                       not_retryable_reason=not_retryable_reason, created_at=job.get("created_at"), bucket=bucket,
                       origin=origin)
        logged = LoggedJob(job, log=job_log, kind=kind)
        logged._bucket = bucket
        logged._origin = origin
        return logged

    import inspect as _inspect

    def _with_phases(fn: Callable[..., Any], on_phase: Optional[Callable[[str, str], None]]) -> dict:
        """{"on_phase": on_phase} when `fn` takes it (the real workers), else {} (older or test doubles)."""
        try:
            return {"on_phase": on_phase} if on_phase is not None and "on_phase" in _inspect.signature(fn).parameters else {}
        except (TypeError, ValueError):
            return {}

    def _startup_sweep() -> None:
        """Leftovers of earlier runs: agent workspaces (up to 200 MB each) and CAD folders nobody can reach any more."""
        from localmesh.agent.workspace import default_workspaces_dir

        try:
            n = sweep_old_dirs(workspaces_dir or default_workspaces_dir(), max_age_s=7 * 86400)
            n += sweep_old_dirs((db_path.parent / "cad") if db_path is not None else (default_localmesh_dir() / "cad"),
                                max_age_s=86400)
            n += len(library.prune())
            if store is not None and library.root.is_dir():  # filings left behind by rotation (a missing
                # library folder, e.g. a restore of the database alone, never unfiles everything)
                t0 = store._now()  # before listing: anything filed from now on is kept
                n += store.unfile_missing("media", library.all_ids(), before=t0)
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
    from localmesh.runtime.video_crop import ReferenceStore as _ReferenceStore

    #: the photos clips were made from (#155): Retry and "same settings again" use the same photo and crop
    video_refs = _ReferenceStore(video_dir.parent / "video_refs")

    def _video_tenant():
        return gov.tenants.get("video") if gov is not None else None

    def _video_snapshot(job: dict) -> dict:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        if isinstance(job, LoggedJob):  # the chat card says what the queue waits for
            view = job.phases_view()
            out["phase"], out["phase_detail"] = view["phase"], view["phase_detail"]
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
            cancel = job.setdefault("_cancel", threading.Event())
            phase = job.phase if isinstance(job, LoggedJob) else None
            with gov.lease("video", timeout_s=3600, cancel=cancel, on_phase=phase):
                if cancel.is_set():
                    raise _gg.GpuBusy("cancelled")
                job["_rendering"] = True
                job_log.set_worker(job["id"], getattr(getattr(vt, "proc", None), "pid", None))  # LocalMesh started it
                timed = _with_phases(vt.generate, phase)
                if phase is not None and not timed:  # a worker that does not time itself: generate starts now
                    phase("generate", "")
                data = vt.generate(body, **timed)
            if cancel.is_set():
                raise _gg.GpuBusy("cancelled")  # stopped while rendering: the partial clip is dropped
            if phase is not None:
                phase("save", "")
            # kept in the library under the job's id: the clip outlives a restart and the job list
            stored = _library_add("video", job["prompt"], {"video.mp4": data}, item_id=job["id"],
                                  session_id=job.get("session_id"), origin=getattr(job, "_origin", None),
                                  extra={"seconds": job["seconds"], "size": job["size"],
                                         **({"settings": job["settings"]} if job.get("settings") else {})})
            if stored is None:  # library unavailable: the old place
                video_dir.mkdir(parents=True, exist_ok=True)
                (video_dir / f"{job['id']}.mp4").write_bytes(data)
            job.update(status="completed", progress=100, completed_at=int(time.time()),
                       render_s=round(time.perf_counter() - t0), library_id=job["id"] if stored else None)
            _record_media("wan2.2-ti2v-5b", "video", t0)
        except Exception as exc:
            if job.get("_cancel") is not None and job["_cancel"].is_set():
                job.update(status="cancelled", error=None)
                return
            job.update(status="failed", error={"message": str(exc)[:500]})
            _record_media("wan2.2-ti2v-5b", "video", t0, error=str(exc)[:200])
        finally:
            job["_rendering"] = False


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
                "prompt": meta.get("prompt"), "error": None, "library_id": video_id,
                **({"settings": ex["settings"]} if isinstance(ex.get("settings"), dict) else {})}


    # -- music (ACE-Step 1.5 in LocalMesh's music worker, in governed GPU turns; see routes_music.py) --
    music_jobs: dict[str, dict] = {}

    def _music_tenant():
        return gov.tenants.get("music") if gov is not None else None

    # -- media jobs forwarded to an allowed GPU node (#151, D8; see mesh/forward.py) ----------------------
    from localmesh.mesh.forward import MediaForwarder

    def _save_mesh_rules() -> None:
        mesh_coord.save_state(mesh_state_path)

    forwarder = MediaForwarder(coord=mesh_coord, catalogue=peer_catalogue, job_log=job_log, library=library,
                               store_getter=lambda: app.state.ctx.store, save_rules=_save_mesh_rules,
                               node_name=_node_name)

    # route groups kept in their own modules; registered last, when every helper they use exists
    from types import SimpleNamespace as _NS

    from localmesh import (routes_export, routes_media, routes_mesh, routes_ollama, routes_openai, routes_music,
                           routes_restore, routes_sources, routes_tools, routes_voice)

    _ctx = _NS(**locals(), request_origin=request_origin, origin_denied=origin_denied)
    app.state.ctx = _ctx  # the shared helpers of the route modules (tests swap services on it)
    routes_ollama.register(app, _ctx)
    routes_tools.register(app, _ctx)
    routes_mesh.register(app, _ctx)
    routes_openai.register(app, _ctx)
    routes_media.register(app, _ctx)
    routes_voice.register(app, _ctx)
    routes_music.register(app, _ctx)
    routes_sources.register(app, _ctx)
    routes_export.register(app, _ctx)
    routes_restore.register(app, _ctx)
    # forwarded jobs a stopped LocalMesh left running: their node still renders them, so they are followed again
    forwarder.resume(list(job_log.last_reconcile.get("forwarded") or []))

    return app
