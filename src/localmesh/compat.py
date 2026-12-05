"""Wire-format translation between the Anthropic Messages API and OpenAI Chat Completions.

LocalMesh talks OpenAI Chat Completions to llama-server / mlx_lm.server. Coding agents such as
Claude Code speak the Anthropic Messages API (tools, tool_use/tool_result blocks, SSE events),
so `/v1/messages` translates requests and responses (streaming and non-streaming) here.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterable, Optional

# --------------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------------


def flatten_text(content: Any) -> str:
    """Plain text of an OpenAI or Anthropic `content` (string or list of blocks/parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in {"text", "input_text"} and block.get("text"):
                    parts.append(str(block["text"]))
                elif block.get("type") == "tool_result":
                    parts.append(flatten_text(block.get("content")))
    return "\n".join(p for p in parts if p).strip()


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (≈3.5 chars/token for mixed code and prose)."""
    return max(1, int(len(text or "") / 3.5))


def sse(data: dict[str, Any], event: Optional[str] = None) -> str:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def openai_error(message: str, *, status: int = 400, err_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "param": None, "code": status}}


def anthropic_error(message: str, *, err_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": err_type, "message": message}}


def anthropic_error_type(status: int) -> str:
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        503: "overloaded_error",
    }.get(status, "api_error")


# --------------------------------------------------------------------------------------------
# Anthropic request -> OpenAI request
# --------------------------------------------------------------------------------------------


def _anthropic_image_to_openai(block: dict[str, Any]) -> Optional[dict[str, Any]]:
    src = block.get("source") or {}
    if src.get("type") == "base64" and src.get("data"):
        media = src.get("media_type") or "image/png"
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{src['data']}"}}
    if src.get("type") == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": src["url"]}}
    return None


def _user_parts_to_content(parts: list[dict[str, Any]]) -> Any:
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def anthropic_to_openai_messages(system: Any, messages: Iterable[Any]) -> list[dict[str, Any]]:
    """Translate Anthropic system + messages (incl. tool_use / tool_result / images) to OpenAI messages."""
    out: list[dict[str, Any]] = []
    sys_text = flatten_text(system)
    if sys_text:
        out.append({"role": "system", "content": sys_text})

    for msg in messages:
        role = msg["role"] if isinstance(msg, dict) else msg.role
        content = msg["content"] if isinstance(msg, dict) else msg.content
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text"):
                    texts.append(str(block["text"]))
                elif block.get("type") == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name") or ""),
                                "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
                # thinking / redacted_thinking blocks are dropped: local models can't verify signatures
            assistant: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) if texts else None}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            if assistant["content"] is None and not tool_calls:
                assistant["content"] = ""
            out.append(assistant)
            continue

        # user turn: tool results become `tool` messages (must directly follow the assistant tool_calls)
        parts: list[dict[str, Any]] = []
        for block in content or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_result":
                result_text = flatten_text(block.get("content"))
                if block.get("is_error"):
                    result_text = f"[tool error] {result_text}"
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": result_text or "(empty result)",
                    }
                )
            elif btype == "text" and block.get("text"):
                parts.append({"type": "text", "text": str(block["text"])})
            elif btype == "image":
                img = _anthropic_image_to_openai(block)
                if img:
                    parts.append(img)
            elif btype == "document":
                text = flatten_text((block.get("source") or {}).get("content")) or str(
                    (block.get("source") or {}).get("data") or ""
                )
                if text and (block.get("source") or {}).get("type") == "text":
                    parts.append({"type": "text", "text": text})
        if parts:
            out.append({"role": "user", "content": _user_parts_to_content(parts)})
    return out


def anthropic_tools_to_openai(tools: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            continue  # Anthropic server tools (web_search, etc.) cannot run locally
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": str(tool["name"]),
                    "description": str(tool.get("description") or ""),
                    "parameters": schema,
                },
            }
        )
    return converted or None


def anthropic_tool_choice_to_openai(choice: Any) -> Any:
    if not isinstance(choice, dict):
        return None
    ctype = choice.get("type")
    if ctype == "auto":
        return "auto"
    if ctype == "any":
        return "required"
    if ctype == "none":
        return "none"
    if ctype == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": str(choice["name"])}}
    return None


# --------------------------------------------------------------------------------------------
# OpenAI response -> Anthropic response
# --------------------------------------------------------------------------------------------

_STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use"}


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (TypeError, json.JSONDecodeError):
        return {"_raw_arguments": str(raw)}


#: Anthropic clients expect a signature on thinking blocks; a local model has none to give, and the blocks it gets
#: back are dropped (see anthropic_to_openai_messages), so a fixed marker is enough
THINKING_SIGNATURE = "localmesh-local-reasoning"


def _reasoning_of(obj: dict[str, Any]) -> str:
    """The model's reasoning text: llama-server's `reasoning_content` (or `reasoning` in newer builds)."""
    value = obj.get("reasoning_content") or obj.get("reasoning")
    return value if isinstance(value, str) else ""


def openai_to_anthropic_response(data: dict[str, Any], *, model: str) -> dict[str, Any]:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    blocks: list[dict[str, Any]] = []
    reasoning = _reasoning_of(msg)
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning, "signature": THINKING_SIGNATURE})
    text = msg.get("content") or ""
    if text:
        blocks.append({"type": "text", "text": text})
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        blocks.append(
            {
                "type": "tool_use",
                "id": str(call.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                "name": str(fn.get("name") or ""),
                "input": _parse_arguments(fn.get("arguments")),
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    finish = choice.get("finish_reason") or "stop"
    stop_reason = "tool_use" if msg.get("tool_calls") else _STOP_REASON.get(finish, "end_turn")
    usage = data.get("usage") or {}
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


class AnthropicStreamTranslator:
    """Turns OpenAI `chat.completion.chunk` objects into Anthropic Messages SSE events."""

    def __init__(self, *, model: str, input_tokens: int = 0) -> None:
        self.model = model
        self.input_tokens = input_tokens
        self.output_tokens = 0
        self.block_index = -1
        self.block_type: Optional[str] = None
        self.tool_blocks: dict[int, int] = {}  # openai tool_call index -> anthropic block index
        self.finish_reason: Optional[str] = None
        self.saw_tool_call = False
        self.message_id = f"msg_{uuid.uuid4().hex[:20]}"

    def start(self) -> str:
        return sse(
            {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
                },
            },
            "message_start",
        ) + sse({"type": "ping"}, "ping")

    def _close_block(self) -> str:
        if self.block_type is None:
            return ""
        out = ""
        if self.block_type == "thinking":
            out += sse({"type": "content_block_delta", "index": self.block_index,
                        "delta": {"type": "signature_delta", "signature": THINKING_SIGNATURE}}, "content_block_delta")
        out += sse({"type": "content_block_stop", "index": self.block_index}, "content_block_stop")
        self.block_type = None
        return out

    def _open_block(self, block: dict[str, Any], kind: str) -> str:
        out = self._close_block()
        self.block_index += 1
        self.block_type = kind
        return out + sse(
            {"type": "content_block_start", "index": self.block_index, "content_block": block},
            "content_block_start",
        )

    def feed(self, chunk: dict[str, Any]) -> str:
        out = ""
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.input_tokens = int(usage.get("prompt_tokens") or self.input_tokens)
            self.output_tokens = int(usage.get("completion_tokens") or self.output_tokens)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = _reasoning_of(delta)
            if reasoning:  # streamed as a thinking block, so the client shows progress while the model reasons
                if self.block_type != "thinking":
                    out += self._open_block({"type": "thinking", "thinking": "", "signature": ""}, "thinking")
                out += sse(
                    {"type": "content_block_delta", "index": self.block_index, "delta": {"type": "thinking_delta", "thinking": reasoning}},
                    "content_block_delta",
                )
            text = delta.get("content")
            if text:
                if self.block_type != "text":
                    out += self._open_block({"type": "text", "text": ""}, "text")
                out += sse(
                    {"type": "content_block_delta", "index": self.block_index, "delta": {"type": "text_delta", "text": text}},
                    "content_block_delta",
                )
            for call in delta.get("tool_calls") or []:
                self.saw_tool_call = True
                idx = int(call.get("index") or 0)
                fn = call.get("function") or {}
                if idx not in self.tool_blocks:
                    out += self._open_block(
                        {
                            "type": "tool_use",
                            "id": str(call.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                            "name": str(fn.get("name") or ""),
                            "input": {},
                        },
                        "tool_use",
                    )
                    self.tool_blocks[idx] = self.block_index
                args = fn.get("arguments")
                if args and self.tool_blocks.get(idx) == self.block_index:
                    out += sse(
                        {
                            "type": "content_block_delta",
                            "index": self.block_index,
                            "delta": {"type": "input_json_delta", "partial_json": args},
                        },
                        "content_block_delta",
                    )
            if choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])
        return out

    def finish(self, *, error: Optional[str] = None) -> str:
        out = ""
        if self.block_index < 0:
            out += self._open_block({"type": "text", "text": ""}, "text")
            if error:
                out += sse(
                    {"type": "content_block_delta", "index": self.block_index, "delta": {"type": "text_delta", "text": f"[LocalMesh error] {error}"}},
                    "content_block_delta",
                )
        out += self._close_block()
        stop_reason = "tool_use" if self.saw_tool_call else _STOP_REASON.get(self.finish_reason or "stop", "end_turn")
        out += sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": self.output_tokens},
            },
            "message_delta",
        )
        out += sse({"type": "message_stop"}, "message_stop")
        return out
