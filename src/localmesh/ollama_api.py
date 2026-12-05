"""Ollama's API (`/api/tags`, `/api/chat`, `/api/show`, `/api/version`) on top of LocalMesh's direct path.

Apps that only speak Ollama (e.g. the qwen-mobile bridge for models chosen by hand) can point at LocalMesh
instead of a separate Ollama server: requests then go through the GPU governor like every other chat, instead of
Ollama loading its own copy of a model next to the one already on the card.

Ollama's chat format differs from OpenAI's in a few places handled here:
  * images are a list of bare base64 strings on the message (not content parts);
  * tool calls carry no id and their arguments are an object (not a JSON string); tool results name the tool;
  * reasoning is `think: true | false | "low" | "medium" | "high"` and comes back in `message.thinking`;
  * sampling and the reply length live in `options` (`num_predict`, `temperature`, `top_p`, `top_k`, `stop`, `seed`);
  * streaming is NDJSON (one JSON object per line), the last one with `done: true` and token counts.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Optional


def strip_tag(name: str) -> str:
    """'qwen4-35b-a3b:latest' -> 'qwen4-35b-a3b' (Ollama names carry a tag; LocalMesh ids do not)."""
    return (name or "").split(":", 1)[0].strip()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _image_part(b64: str) -> dict[str, Any]:
    data = b64 if b64.startswith("data:") else f"data:image/png;base64,{b64}"
    return {"type": "image_url", "image_url": {"url": data}}


def messages_to_openai(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama chat messages as OpenAI messages (tool calls get ids so tool results can refer to them)."""
    out: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []  # (call id, tool name) of the last assistant turn, in order
    n = 0
    for m in messages:
        role = m.get("role") or "user"
        content = m.get("content") or ""
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if m.get("thinking"):
                msg["reasoning_content"] = m["thinking"]
            calls = []
            pending = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                n += 1
                cid = c.get("id") or f"call_{n}"
                args = fn.get("arguments")
                calls.append({"id": cid, "type": "function", "function": {
                    "name": fn.get("name") or "", "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
                pending.append((cid, fn.get("name") or ""))
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif role == "tool":
            name = m.get("tool_name") or m.get("name") or ""
            match = next((i for i, (_, nm) in enumerate(pending) if nm == name), 0 if pending else None)
            cid = pending.pop(match)[0] if match is not None else (m.get("tool_call_id") or f"call_{n}")
            out.append({"role": "tool", "tool_call_id": cid, "content": content if isinstance(content, str) else json.dumps(content)})
        else:
            images = m.get("images") or []
            if images and role == "user":
                parts: list[dict[str, Any]] = [{"type": "text", "text": content}] if content else []
                parts += [_image_part(i) for i in images if isinstance(i, str)]
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": role, "content": content})
    return out


def think_setting(think: Any) -> tuple[Optional[bool], Optional[str]]:
    """(thinking on/off or None if unsaid, reasoning effort)."""
    if isinstance(think, bool):
        return think, None
    if isinstance(think, str) and think.strip():
        t = think.strip().lower()
        if t in {"false", "off", "none"}:
            return False, None
        return True, t if t in {"low", "medium", "high"} else None
    return None, None


def options_to_extra(options: Optional[dict[str, Any]], fmt: Any) -> tuple[dict[str, Any], Optional[int], Optional[float], Any]:
    """Ollama options -> (extra fields, max_tokens, temperature, stop)."""
    o = options or {}
    extra: dict[str, Any] = {}
    for src, dst in (("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"), ("seed", "seed"),
                     ("presence_penalty", "presence_penalty"), ("frequency_penalty", "frequency_penalty"),
                     ("repeat_penalty", "repeat_penalty")):
        if o.get(src) is not None:
            extra[dst] = o[src]
    if fmt == "json":
        extra["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        extra["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt}}
    num_predict = o.get("num_predict")
    max_tokens = int(num_predict) if isinstance(num_predict, (int, float)) and num_predict > 0 else None
    temperature = o.get("temperature")
    return extra, max_tokens, (float(temperature) if temperature is not None else None), o.get("stop")


def _tool_calls_out(calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in calls:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        try:
            parsed = json.loads(args) if isinstance(args, str) else (args or {})
        except ValueError:
            parsed = {"_raw": args}
        out.append({"function": {"name": fn.get("name") or "", "arguments": parsed}})
    return out


def _done_reason(finish: Optional[str]) -> str:
    return {"length": "length", "tool_calls": "stop", "stop": "stop"}.get(finish or "stop", "stop")


def chat_response(data: dict[str, Any], model: str, t0: float) -> dict[str, Any]:
    """A non-streaming OpenAI chat.completion as Ollama's /api/chat answer."""
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    out_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    thinking = msg.get("reasoning_content") or msg.get("reasoning")
    if thinking:
        out_msg["thinking"] = thinking
    if msg.get("tool_calls"):
        out_msg["tool_calls"] = _tool_calls_out(msg["tool_calls"])
    usage = data.get("usage") or {}
    return {"model": model, "created_at": now_iso(), "message": out_msg, "done": True,
            "done_reason": _done_reason(choice.get("finish_reason")),
            "total_duration": int((time.perf_counter() - t0) * 1e9),
            "prompt_eval_count": int(usage.get("prompt_tokens") or 0), "eval_count": int(usage.get("completion_tokens") or 0)}


def chat_stream(chunks: Iterator[dict[str, Any]], model: str, t0: float) -> Iterator[str]:
    """OpenAI chat.completion chunks as Ollama NDJSON lines (tool calls are sent whole, in the last content line)."""
    calls: dict[int, dict[str, Any]] = {}
    finish: Optional[str] = None
    usage: dict[str, Any] = {}
    for chunk in chunks:
        if isinstance(chunk.get("usage"), dict):
            usage.update(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            msg: dict[str, Any] = {"role": "assistant", "content": delta.get("content") or ""}
            thinking = delta.get("reasoning_content") or delta.get("reasoning")
            if thinking:
                msg["thinking"] = thinking
            for c in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(c.get("index") or 0), {"function": {"name": "", "arguments": ""}})
                fn = c.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            if msg["content"] or thinking:
                yield json.dumps({"model": model, "created_at": now_iso(), "message": msg, "done": False}) + "\n"
    if calls:
        yield json.dumps({"model": model, "created_at": now_iso(), "done": False, "message": {
            "role": "assistant", "content": "", "tool_calls": _tool_calls_out(calls[i] for i in sorted(calls))}}) + "\n"
    yield json.dumps({"model": model, "created_at": now_iso(), "message": {"role": "assistant", "content": ""},
                      "done": True, "done_reason": _done_reason(finish), "total_duration": int((time.perf_counter() - t0) * 1e9),
                      "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
                      "eval_count": int(usage.get("completion_tokens") or 0)}) + "\n"


def tag_entry(name: str, spec: Any) -> dict[str, Any]:
    """One /api/tags entry for a LocalMesh model."""
    return {"name": name, "model": name, "modified_at": now_iso(), "size": int((getattr(spec, "est_vram_gb", 0) or 0) * 1e9),
            "digest": (getattr(spec, "sha256", None) or "")[:64],
            "details": {"format": "gguf", "family": getattr(spec, "family", "") or "",
                        "families": [getattr(spec, "family", "") or ""],
                        "parameter_size": f"{getattr(spec, 'params_b', 0):g}B",
                        "quantization_level": getattr(spec, "quantization", "") or ""}}
