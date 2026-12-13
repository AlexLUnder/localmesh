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


#: what one image costs a vision model's context, roughly (instead of counting its base64 characters)
IMAGE_TOKENS = 800


def estimate_message_tokens(messages: Any, tools: Any = None) -> int:
    """Token estimate of OpenAI messages (+ tools) with images counted as images, not as base64 text: a 1 MB
    screenshot used to look like ~300K tokens and made Claude Code compact for nothing."""
    images = 0

    def strip(obj: Any) -> Any:
        nonlocal images
        if isinstance(obj, dict):
            if obj.get("type") == "image_url" or (obj.get("type") == "image" and isinstance(obj.get("source"), dict)):
                images += 1
                return None
            return {k: strip(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [strip(v) for v in obj]
        return obj

    text = json.dumps(strip(messages), ensure_ascii=False) + (json.dumps(tools, ensure_ascii=False) if tools else "")
    return estimate_tokens(text) + images * IMAGE_TOKENS


def sse(data: dict[str, Any], event: Optional[str] = None) -> str:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def is_context_overflow(message: str) -> bool:
    low = (message or "").lower()
    return "context" in low and ("exceed" in low or "too long" in low or "size" in low)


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


class UnsupportedContent(ValueError):
    """A content block LocalMesh cannot hand to a local model: answered with a 400 that names it, not dropped."""


def _document_text(block: dict[str, Any]) -> str:
    """An Anthropic `document` block as text: plain text, content blocks, or a base64 PDF (text extracted)."""
    src = block.get("source") or {}
    title = str(block.get("title") or "").strip()
    stype = src.get("type")
    if stype == "text":
        text = str(src.get("data") or "")
    elif stype == "content":
        text = flatten_text(src.get("content"))
    elif stype == "base64" and src.get("media_type") == "application/pdf":
        import base64 as _b64

        from localmesh.orchestrator.doc_parser import parse_binary_document

        try:
            text, _ = parse_binary_document("document.pdf", _b64.b64decode(src.get("data") or ""))
        except Exception as exc:  # pypdf missing, a scanned PDF, a broken file
            raise UnsupportedContent(f"Could not read the PDF document{f' {title!r}' if title else ''}: {exc}") from exc
    else:
        raise UnsupportedContent(f"Document blocks with source type {stype!r} are not supported locally: send the text.")
    return f"[Document: {title}]\n{text}" if title else text


def _anthropic_image_to_openai(block: dict[str, Any]) -> Optional[dict[str, Any]]:
    src = block.get("source") or {}
    if src.get("type") == "base64" and src.get("data"):
        media = src.get("media_type") or "image/png"
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{src['data']}"}}
    if src.get("type") == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": src["url"]}}
    if src.get("type") == "file":
        raise UnsupportedContent("Images by file id (Files API) are not available locally: send them as base64.")
    return None


def _user_parts_to_content(parts: list[dict[str, Any]]) -> Any:
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


#: Claude Code puts "x-anthropic-billing-header: cc_version=2.1.332.<random>; ..." as the FIRST system block of
#: every request. It changes each time, so the prompt prefix changed at its very start and llama.cpp re-read the
#: whole conversation every turn (22K tokens: ~4.5 s per turn on gpu-node instead of a fraction of a second).
_BILLING_HEADER = "x-anthropic-billing-header:"


def _strip_billing_header(system: Any) -> Any:
    if isinstance(system, str):
        lines = system.split("\n")
        return "\n".join(line for line in lines if not line.strip().lower().startswith(_BILLING_HEADER))
    if isinstance(system, list):
        return [b for b in system
                if not (isinstance(b, dict) and str(b.get("text") or "").strip().lower().startswith(_BILLING_HEADER))]
    return system


def anthropic_to_openai_messages(system: Any, messages: Iterable[Any]) -> list[dict[str, Any]]:
    """Translate Anthropic system + messages (incl. tool_use / tool_result / images) to OpenAI messages."""
    out: list[dict[str, Any]] = []
    sys_text = flatten_text(_strip_billing_header(system))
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
            thoughts: list[str] = []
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
                elif block.get("type") == "thinking" and block.get("thinking"):
                    # the model's own reasoning goes back as reasoning_content: Qwen-style templates keep it for
                    # the steps of the current turn (between tool calls) and drop it for older turns
                    thoughts.append(str(block["thinking"]))
                # redacted_thinking blocks (Anthropic's encrypted reasoning) mean nothing to a local model
            assistant: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) if texts else None}
            if thoughts:
                assistant["reasoning_content"] = "\n".join(thoughts)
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
                result_content = block.get("content")
                result_text = flatten_text(result_content)
                images = [img for b in (result_content if isinstance(result_content, list) else [])
                          if isinstance(b, dict) and b.get("type") == "image"
                          for img in [_anthropic_image_to_openai(b)] if img]
                if images:
                    # tool messages carry text only: the images (a screenshot, a PNG the agent read) follow in the
                    # user message right after the tool results, so a vision model sees them
                    parts.append({"type": "text", "text": f"[image from the result of tool call {block.get('tool_use_id') or ''}]"})
                    parts.extend(images)
                    result_text = result_text or "(the image is attached below)"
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
                text = _document_text(block)
                if text:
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


def anthropic_parallel_tools(choice: Any) -> Optional[bool]:
    """Anthropic's tool_choice.disable_parallel_tool_use as OpenAI's parallel_tool_calls (None = not said)."""
    if isinstance(choice, dict) and isinstance(choice.get("disable_parallel_tool_use"), bool):
        return not choice["disable_parallel_tool_use"]
    return None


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
    # a reply cut by max_tokens is reported as such even mid tool call: its arguments may be incomplete
    stop_reason = "tool_use" if msg.get("tool_calls") and finish != "length" else _STOP_REASON.get(finish, "end_turn")
    usage = data.get("usage") or {}
    if data.get(STOP_KEY):
        stop_reason = "stop_sequence"
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": data.get(STOP_KEY),
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


# --------------------------------------------------------------------------------------------
# Stop sequences: matched here so the client learns which one fired (llama-server does not say)
# --------------------------------------------------------------------------------------------

STOP_KEY = "localmesh_stop_sequence"


def apply_stop_sequences(chunks: Iterable[dict[str, Any]], stops: list[str]) -> Iterable[dict[str, Any]]:
    """Cut the streamed text at the first stop sequence and end the stream there, with a final chunk that names it
    (`STOP_KEY`). Text that could be the start of a stop sequence is held back until it is clear. Closing the
    upstream stream (in `finally`) makes the model server stop generating."""
    stops = [st for st in stops if st]
    keep = max((len(st) for st in stops), default=1) - 1
    pending = ""
    emitted: list[str] = []
    saw_usage = False

    def text_chunk(text: str) -> dict[str, Any]:
        emitted.append(text)
        return {"choices": [{"index": 0, "delta": {"content": text}}]}

    try:
        for chunk in chunks:
            saw_usage = saw_usage or isinstance(chunk.get("usage"), dict)
            choices = chunk.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            text = delta.get("content") if isinstance(delta.get("content"), str) else None
            if text is None:
                if pending and (delta.get("tool_calls") or (choices and choices[0].get("finish_reason"))):
                    yield text_chunk(pending)
                    pending = ""
                yield chunk
                continue
            pending += text
            hits = [(pending.find(st), st) for st in stops if st in pending]
            if hits:
                pos, seq = min(hits)
                if pos:
                    yield text_chunk(pending[:pos])
                end: dict[str, Any] = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], STOP_KEY: seq}
                if not saw_usage:
                    end["usage"] = {"completion_tokens": estimate_tokens("".join(emitted))}
                yield end
                return
            if len(pending) > keep:
                cut = len(pending) - keep
                yield text_chunk(pending[:cut])
                pending = pending[cut:]
        if pending:
            yield text_chunk(pending)
    finally:
        close = getattr(chunks, "close", None)
        if close is not None:
            close()


def aggregate_chunks(chunks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Streamed chat.completion chunks as one non-streaming chat.completion (plus `STOP_KEY` when set)."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish: Optional[str] = None
    usage: dict[str, Any] = {}
    stop_seq = None
    for chunk in chunks:
        if isinstance(chunk.get("usage"), dict):
            usage.update(chunk["usage"])
        stop_seq = chunk.get(STOP_KEY) or stop_seq
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if _reasoning_of(delta):
                reasoning.append(_reasoning_of(delta))
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(call.get("index") or 0), {"id": None, "type": "function",
                                                                       "function": {"name": "", "arguments": ""}})
                slot["id"] = slot["id"] or call.get("id")
                fn = call.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    out: dict[str, Any] = {"choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop"}], "usage": usage}
    if stop_seq:
        out[STOP_KEY] = stop_seq
    return out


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
        self.stop_sequence: Optional[str] = None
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
        if chunk.get(STOP_KEY):
            self.stop_sequence = str(chunk[STOP_KEY])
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
        cut = self.finish_reason == "length"
        stop_reason = "tool_use" if self.saw_tool_call and not cut else _STOP_REASON.get(self.finish_reason or "stop", "end_turn")
        if self.stop_sequence:
            stop_reason = "stop_sequence"
        out += sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": self.stop_sequence},
                # the real prompt size from the model server (message_start only had an estimate)
                "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
            },
            "message_delta",
        )
        out += sse({"type": "message_stop"}, "message_stop")
        return out
