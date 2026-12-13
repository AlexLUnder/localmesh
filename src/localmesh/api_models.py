"""The request bodies of the HTTP API (pydantic models), moved out of api.py (#159); api.py re-exports them."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from localmesh.storage.db import PROJECT_INSTRUCTIONS_MAX


class ChatMessage(BaseModel):
    """OpenAI chat message: string or multi-part content, tool calls and tool results are preserved."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Optional[Union[str, list[Any]]] = None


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
