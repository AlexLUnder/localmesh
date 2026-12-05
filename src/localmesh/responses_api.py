"""The OpenAI Responses API (`/v1/responses`) on top of Chat Completions.

Newer OpenAI clients (the Agents SDK, Codex CLI, `client.responses.create`) speak the Responses API: typed
input items instead of messages, `function_call` / `function_call_output` items for tools, `instructions`,
`previous_response_id` for server-side history, and a stream of typed events. LocalMesh's models speak Chat
Completions, so requests are translated to messages here, run through the same direct path as
`/v1/chat/completions`, and the answer (or its stream) is translated back.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Optional

from localmesh.compat import flatten_text


class ResponsesInputError(ValueError):
    pass


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


# --------------------------------------------------------------------------------------------
# Request -> Chat Completions
# --------------------------------------------------------------------------------------------


def _content_to_chat(content: Any) -> Any:
    """Responses content (string or typed parts) as Chat Completions content."""
    if content is None or isinstance(content, str):
        return content or ""
    parts: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in {"input_text", "output_text", "text", "summary_text", "reasoning_text"}:
            parts.append({"type": "text", "text": str(part.get("text") or "")})
        elif kind == "refusal":
            parts.append({"type": "text", "text": str(part.get("refusal") or "")})
        elif kind == "input_image":
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not url:
                raise ResponsesInputError("input_image needs an image_url (a data: URL or http URL); file ids are not supported.")
            parts.append({"type": "image_url", "image_url": {"url": str(url)}})
        elif kind == "input_file":
            raise ResponsesInputError("input_file is not supported: send the text as input_text.")
    if parts and all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def _output_to_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return flatten_text(output) or json.dumps(output, ensure_ascii=False)
    return json.dumps(output, ensure_ascii=False)


def input_to_messages(items: Any) -> list[dict[str, Any]]:
    """Responses `input` (a string or a list of items) as Chat Completions messages."""
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    if not isinstance(items, list):
        raise ResponsesInputError("input must be a string or a list of items.")
    messages: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ResponsesInputError("Each input item must be an object.")
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message":
            role = item.get("role") or "user"
            if role == "developer":
                role = "system"
            if role not in {"user", "assistant", "system"}:
                raise ResponsesInputError(f"Unknown message role '{role}'.")
            messages.append({"role": role, "content": _content_to_chat(item.get("content"))})
        elif kind == "function_call":
            call = {"id": str(item.get("call_id") or item.get("id") or _new_id("call")), "type": "function",
                    "function": {"name": str(item.get("name") or ""), "arguments": str(item.get("arguments") or "{}")}}
            last = messages[-1] if messages else None
            if last is not None and last["role"] == "assistant" and not isinstance(last.get("content"), list):
                last.setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": str(item.get("call_id") or ""),
                             "content": _output_to_text(item.get("output"))})
        elif kind in {"reasoning", "item_reference"}:
            continue  # the model's own reasoning is not sent back; references point at stored items we inline
        else:
            raise ResponsesInputError(f"Input items of type '{kind}' are not supported.")
    return messages


def tools_to_chat(tools: Optional[list[Any]]) -> Optional[list[dict[str, Any]]]:
    """Function tools as Chat Completions tools. Hosted tools (web_search, file_search, ...) do not exist here."""
    out: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn: dict[str, Any] = {"name": str(tool.get("name") or "")}
        if tool.get("description"):
            fn["description"] = tool["description"]
        fn["parameters"] = tool.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out or None


def tool_choice_to_chat(choice: Any) -> Any:
    if isinstance(choice, dict):
        if choice.get("type") == "function" and choice.get("name"):
            return {"type": "function", "function": {"name": choice["name"]}}
        return None
    return choice


def text_format_to_chat(text: Any) -> Optional[dict[str, Any]]:
    """`text.format` as a Chat Completions `response_format`."""
    fmt = (text or {}).get("format") if isinstance(text, dict) else None
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_schema":
        schema = {"name": fmt.get("name") or "output", "schema": fmt.get("schema") or {}}
        if fmt.get("strict") is not None:
            schema["strict"] = bool(fmt["strict"])
        return {"type": "json_schema", "json_schema": schema}
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    return None


# --------------------------------------------------------------------------------------------
# Chat Completions -> Response
# --------------------------------------------------------------------------------------------


def _usage(usage: Optional[dict[str, Any]]) -> dict[str, Any]:
    usage = usage or {}
    n_in = int(usage.get("prompt_tokens") or 0)
    n_out = int(usage.get("completion_tokens") or 0)
    return {
        "input_tokens": n_in,
        "input_tokens_details": {"cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)},
        "output_tokens": n_out,
        "output_tokens_details": {"reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)},
        "total_tokens": n_in + n_out,
    }


def base_response(resp_id: str, model: str, request: dict[str, Any], created: Optional[int] = None) -> dict[str, Any]:
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created or int(time.time()),
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": request.get("instructions"),
        "max_output_tokens": request.get("max_output_tokens"),
        "model": model,
        "output": [],
        "parallel_tool_calls": request.get("parallel_tool_calls", True),
        "previous_response_id": request.get("previous_response_id"),
        "reasoning": request.get("reasoning") or {"effort": None, "summary": None},
        "store": request.get("store", True),
        "temperature": request.get("temperature"),
        "text": request.get("text") or {"format": {"type": "text"}},
        "tool_choice": request.get("tool_choice", "auto"),
        "tools": request.get("tools") or [],
        "top_p": request.get("top_p"),
        "truncation": "disabled",
        "usage": None,
        "metadata": request.get("metadata") or {},
    }


def _finish(resp: dict[str, Any], finish_reason: Optional[str]) -> None:
    if finish_reason == "length":
        resp["status"] = "incomplete"
        resp["incomplete_details"] = {"reason": "max_output_tokens"}
    else:
        resp["status"] = "completed"


def output_text(resp: dict[str, Any]) -> str:
    return "".join(
        part.get("text", "")
        for item in resp.get("output", []) if item.get("type") == "message"
        for part in item.get("content", []) if part.get("type") == "output_text"
    )


def chat_to_response(data: dict[str, Any], *, resp_id: str, model: str, request: dict[str, Any]) -> dict[str, Any]:
    """A non-streaming chat.completion as a Response object."""
    resp = base_response(resp_id, model, request, created=int(data.get("created") or time.time()))
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        resp["output"].append({"type": "reasoning", "id": _new_id("rs"), "summary": [],
                               "content": [{"type": "reasoning_text", "text": str(reasoning)}]})
    if msg.get("content"):
        resp["output"].append({"type": "message", "id": _new_id("msg"), "status": "completed", "role": "assistant",
                               "content": [{"type": "output_text", "text": str(msg["content"]), "annotations": []}]})
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        resp["output"].append({"type": "function_call", "id": _new_id("fc"), "call_id": str(call.get("id") or _new_id("call")),
                               "name": str(fn.get("name") or ""), "arguments": str(fn.get("arguments") or "{}"),
                               "status": "completed"})
    _finish(resp, choice.get("finish_reason"))
    resp["usage"] = _usage(data.get("usage"))
    resp["output_text"] = output_text(resp)
    return resp


def response_to_messages(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """The Response's output as Chat Completions messages (to continue the conversation later)."""
    text = output_text(resp)
    calls = [{"id": it["call_id"], "type": "function", "function": {"name": it["name"], "arguments": it["arguments"]}}
             for it in resp.get("output", []) if it.get("type") == "function_call"]
    if not text and not calls:
        return []
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = calls
    return [msg]


# --------------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------------


class ResponsesStreamTranslator:
    """Turns OpenAI `chat.completion.chunk` objects into Responses API stream events."""

    def __init__(self, *, resp_id: str, model: str, request: dict[str, Any]) -> None:
        self.resp = base_response(resp_id, model, request)
        self.seq = 0
        self.current: Optional[dict[str, Any]] = None  # the output item being streamed
        self.tool_items: dict[int, dict[str, Any]] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Optional[dict[str, Any]] = None

    def _event(self, kind: str, **data: Any) -> str:
        payload = {"type": kind, "sequence_number": self.seq, **data}
        self.seq += 1
        return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def start(self) -> str:
        snap = dict(self.resp)
        return self._event("response.created", response=snap) + self._event("response.in_progress", response=snap)

    def _index(self, item: dict[str, Any]) -> int:
        return self.resp["output"].index(item)

    def _close(self) -> str:
        item, self.current = self.current, None
        if item is None:
            return ""
        idx = self._index(item)
        out = ""
        if item["type"] == "message":
            text = item["content"][0]["text"]
            out += self._event("response.output_text.done", item_id=item["id"], output_index=idx, content_index=0, text=text, logprobs=[])
            out += self._event("response.content_part.done", item_id=item["id"], output_index=idx, content_index=0, part=item["content"][0])
        elif item["type"] == "reasoning":
            text = item["content"][0]["text"]
            out += self._event("response.reasoning_text.done", item_id=item["id"], output_index=idx, content_index=0, text=text)
        elif item["type"] == "function_call":
            out += self._event("response.function_call_arguments.done", item_id=item["id"], output_index=idx, arguments=item["arguments"])
        item["status"] = "completed"
        return out + self._event("response.output_item.done", output_index=idx, item=item)

    def _open(self, item: dict[str, Any]) -> str:
        out = self._close()
        self.resp["output"].append(item)
        self.current = item
        idx = self._index(item)
        shown = json.loads(json.dumps(item))
        out += self._event("response.output_item.added", output_index=idx, item=shown)
        if item["type"] == "message":
            out += self._event("response.content_part.added", item_id=item["id"], output_index=idx, content_index=0,
                               part={"type": "output_text", "text": "", "annotations": []})
        return out

    def feed(self, chunk: dict[str, Any]) -> str:
        out = ""
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                if self.current is None or self.current["type"] != "reasoning":
                    out += self._open({"type": "reasoning", "id": _new_id("rs"), "summary": [], "status": "in_progress",
                                       "content": [{"type": "reasoning_text", "text": ""}]})
                self.current["content"][0]["text"] += reasoning
                out += self._event("response.reasoning_text.delta", item_id=self.current["id"],
                                   output_index=self._index(self.current), content_index=0, delta=reasoning)
            text = delta.get("content")
            if text:
                if self.current is None or self.current["type"] != "message":
                    out += self._open({"type": "message", "id": _new_id("msg"), "status": "in_progress", "role": "assistant",
                                       "content": [{"type": "output_text", "text": "", "annotations": []}]})
                self.current["content"][0]["text"] += text
                out += self._event("response.output_text.delta", item_id=self.current["id"],
                                   output_index=self._index(self.current), content_index=0, delta=text, logprobs=[])
            for call in delta.get("tool_calls") or []:
                key = int(call.get("index") or 0)
                fn = call.get("function") or {}
                item = self.tool_items.get(key)
                if item is None:
                    item = {"type": "function_call", "id": _new_id("fc"), "call_id": str(call.get("id") or _new_id("call")),
                            "name": str(fn.get("name") or ""), "arguments": "", "status": "in_progress"}
                    self.tool_items[key] = item
                    out += self._open(item)
                elif self.current is not item:
                    continue  # interleaved tool deltas never come from llama-server; ignore rather than corrupt
                args = fn.get("arguments")
                if args:
                    item["arguments"] += args
                    out += self._event("response.function_call_arguments.delta", item_id=item["id"],
                                       output_index=self._index(item), delta=args)
            if choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])
        return out

    def finish(self) -> str:
        out = self._close()
        _finish(self.resp, self.finish_reason)
        self.resp["usage"] = _usage(self.usage)
        kind = "response.completed" if self.resp["status"] == "completed" else "response.incomplete"
        return out + self._event(kind, response=self.resp)

    def fail(self, message: str, code: str = "server_error") -> str:
        out = self._close()
        self.resp["status"] = "failed"
        self.resp["error"] = {"code": code, "message": message}
        return out + self._event("response.failed", response=self.resp)


# --------------------------------------------------------------------------------------------
# Stored responses (previous_response_id)
# --------------------------------------------------------------------------------------------


class ResponseStore:
    """The last responses in memory, so `previous_response_id` can continue a conversation.

    Kept in RAM only (a restart forgets them): a client that needs durable history sends the whole input.
    """

    def __init__(self, limit: int = 200) -> None:
        self.limit = limit
        self._items: "OrderedDict[str, tuple[dict[str, Any], list[dict[str, Any]]]]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, resp: dict[str, Any], conversation: list[dict[str, Any]]) -> None:
        """`conversation`: the messages that led to this response (without instructions) plus its output."""
        with self._lock:
            self._items[resp["id"]] = (resp, conversation)
            self._items.move_to_end(resp["id"])
            while len(self._items) > self.limit:
                self._items.popitem(last=False)

    def get(self, resp_id: str) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
        with self._lock:
            return self._items.get(resp_id)

    def delete(self, resp_id: str) -> bool:
        with self._lock:
            return self._items.pop(resp_id, None) is not None
