"""Wire-format tests for /v1/chat/completions and /v1/messages in direct (IDE/agent) mode.

A fake OpenAI-compatible upstream (standing in for llama-server) returns text and tool calls; the
official `anthropic` / `openai` SDKs are used as clients when installed, so the SSE events and JSON
shapes are validated by real parsers.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import pytest
import uvicorn

from localmesh.api import create_app
from localmesh.compat import AnthropicStreamTranslator, anthropic_to_openai_messages
from localmesh.hardware.profiler import HardwareTier
from localmesh.runtime.backend import MockBackend

RECEIVED: list[dict] = []


def _chunk(delta: dict, finish: Optional[str] = None, usage: Optional[dict] = None) -> bytes:
    obj: dict = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        obj["usage"] = usage
    return f"data: {json.dumps(obj)}\n\n".encode()


class _FakeLlama(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        RECEIVED.append(body)
        wants_tool = bool(body.get("tools")) and body["messages"][-1]["role"] != "tool"
        if "OVERFLOW" in json.dumps(body["messages"]):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "the request exceeds the available context size"}}).encode())
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if wants_tool:
                self.wfile.write(_chunk({"content": "Let me check."}))
                self.wfile.write(_chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}))
                self.wfile.write(_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path": '}}]}))
                self.wfile.write(_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"main.py"}'}}]}))
                self.wfile.write(_chunk({}, "tool_calls", {"prompt_tokens": 50, "completion_tokens": 12}))
            else:
                if (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
                    for piece in ["Let me", " think."]:
                        self.wfile.write(_chunk({"reasoning_content": piece}))
                for piece in ["Hello", " from", " local"]:
                    self.wfile.write(_chunk({"content": piece}))
                self.wfile.write(_chunk({}, "stop", {"prompt_tokens": 40, "completion_tokens": 3}))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        msg: dict = {"role": "assistant", "content": "Hello from local"}
        if (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
            msg["reasoning_content"] = "Let me think."
        finish = "stop"
        if wants_tool:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}],
            }
            finish = "tool_calls"
        data = {"choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 30, "completion_tokens": 5}}
        out = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    fake = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlama)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    upstream = f"http://127.0.0.1:{fake.server_address[1]}/v1"

    class UpstreamBackend(MockBackend):
        def openai_base_url(self, model_id):
            return upstream if self.is_loaded(model_id) else None

    tmp = tmp_path_factory.mktemp("v1")
    app = create_app(mock=True, override_tier=HardwareTier.TIER_1_CONSUMER, models_dir=tmp, bin_dir=tmp, db_path=tmp / "s.db")
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(config)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    import time

    import httpx

    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.05)
    # Swap the live pool's backend for one that exposes the fake upstream (state lives in route closures).
    state = _find_state(app)
    state["pool"].backend = UpstreamBackend()
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(5)
    fake.shutdown()


def _find_state(app) -> dict:
    for route in app.routes:
        fn = getattr(route, "endpoint", None)
        for cell in (getattr(fn, "__closure__", None) or ()):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, dict) and "pool" in val and "profile" in val:
                return val
    raise RuntimeError("state not found")


TOOLS_ANTHROPIC = [
    {
        "name": "read_file",
        "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }
]


def test_anthropic_streaming_tool_use_with_official_sdk(server):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(base_url=server, api_key="localmesh")
    with client.messages.stream(
        model="claude-sonnet-4-5",
        max_tokens=512,
        system=[{"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
        tools=TOOLS_ANTHROPIC,
        messages=[{"role": "user", "content": "open main.py"}],
    ) as stream:
        final = stream.get_final_message()
    assert final.stop_reason == "tool_use"
    kinds = [b.type for b in final.content]
    assert kinds == ["text", "tool_use"]
    tool = final.content[1]
    assert tool.name == "read_file" and tool.input == {"path": "main.py"}
    assert final.usage.output_tokens == 12
    sent = RECEIVED[-1]
    assert sent["tools"][0]["function"]["name"] == "read_file"
    assert sent["messages"][0] == {"role": "system", "content": "You are a coding agent."}


def test_reasoning_reaches_anthropic_clients_as_thinking_blocks(server):
    """Claude Code asks for adaptive thinking: the model's reasoning streams as a thinking block (progress while it
    reasons), and a thinking block sent back in the history returns to the model as its reasoning_content."""
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(base_url=server, api_key="localmesh")
    common = dict(model="claude-sonnet-4-5", max_tokens=256, messages=[{"role": "user", "content": "hello"}],
                  extra_body={"thinking": {"type": "adaptive", "display": "omitted"}})
    with client.messages.stream(**common) as stream:
        final = stream.get_final_message()
    assert [b.type for b in final.content] == ["thinking", "text"]
    assert final.content[0].thinking == "Let me think." and final.content[0].signature
    assert final.content[1].text == "Hello from local"
    plain = client.messages.create(**common)
    assert [b.type for b in plain.content] == ["thinking", "text"] and plain.content[0].thinking == "Let me think."
    client.messages.create(model="claude-sonnet-4-5", max_tokens=64, messages=[
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "secret", "signature": "x"},
                                          {"type": "text", "text": "hi"}]},
        {"role": "user", "content": "again"}])
    # the model's own earlier reasoning goes back as reasoning_content (the template decides what it keeps)
    assert RECEIVED[-1]["messages"][1] == {"role": "assistant", "content": "hi", "reasoning_content": "secret"}


def test_anthropic_tool_result_roundtrip_non_streaming(server):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(base_url=server, api_key="localmesh")
    msg = client.messages.create(
        model="localmesh-coder",
        max_tokens=256,
        tools=TOOLS_ANTHROPIC,
        messages=[
            {"role": "user", "content": "open a.py"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"}]},
        ],
    )
    assert msg.content[0].type == "text" and "Hello" in msg.content[0].text
    sent = RECEIVED[-1]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == "toolu_1"
    assert sent[-1] == {"role": "tool", "tool_call_id": "toolu_1", "content": "print(1)"}


def test_openai_streaming_with_history_and_tools_official_sdk(server):
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(base_url=f"{server}/v1", api_key="localmesh")
    stream = client.chat.completions.create(
        model="localmesh-auto",
        stream=True,
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "say it again"},
        ],
    )
    text = "".join((c.choices[0].delta.content or "") for c in stream if c.choices)
    assert text == "Hello from local"
    sent = RECEIVED[-1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]  # full history kept


def test_openai_non_streaming_tool_calls(server):
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(base_url=f"{server}/v1", api_key="localmesh")
    resp = client.chat.completions.create(
        model="localmesh-coder",
        messages=[{"role": "user", "content": "read a.py"}],
        tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}}}],
    )
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.choices[0].message.tool_calls[0].function.name == "read_file"


def test_structured_output_and_sampling_reach_the_model_server(server):
    import httpx

    schema = {"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}}
    RECEIVED.clear()
    r = httpx.post(f"{server}/v1/chat/completions", timeout=30, json={
        "model": "localmesh-coder", "messages": [{"role": "user", "content": "give me json"}],
        "response_format": schema, "seed": 7, "top_p": 0.5, "grammar": 'root ::= "x"', "not_a_real_field": 1,
    })
    assert r.status_code == 200
    sent = RECEIVED[-1]
    assert sent["response_format"] == schema and sent["seed"] == 7 and sent["top_p"] == 0.5 and sent["grammar"] == 'root ::= "x"'
    assert "not_a_real_field" not in sent


def test_context_overflow_becomes_actionable_http_error(server):
    import httpx

    r = httpx.post(
        f"{server}/v1/messages",
        json={"model": "x", "max_tokens": 10, "stream": True, "messages": [{"role": "user", "content": "OVERFLOW"}]},
        timeout=10,
    )
    assert r.status_code == 400
    body = r.json()
    assert body["type"] == "error" and "Extended" in body["error"]["message"]
    r = httpx.post(f"{server}/v1/chat/completions", json={"model": "x", "messages": "nope"}, timeout=10)
    assert r.status_code == 400 and "error" in r.json()


def test_count_tokens(server):
    import httpx

    r = httpx.post(
        f"{server}/v1/messages/count_tokens",
        json={"model": "x", "messages": [{"role": "user", "content": "hello world " * 50}]},
        timeout=5,
    )
    assert r.status_code == 200 and r.json()["input_tokens"] > 50


def test_translator_unit_sequence():
    tr = AnthropicStreamTranslator(model="m")
    out = tr.start() + tr.feed({"choices": [{"delta": {"content": "hi"}}]}) + tr.finish()
    events = [line.split(": ", 1)[1] for line in out.splitlines() if line.startswith("event: ")]
    assert events == ["message_start", "ping", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]


def test_image_blocks_become_image_url_parts():
    msgs = anthropic_to_openai_messages(
        None,
        [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}, {"type": "text", "text": "what?"}]}],
    )
    assert msgs[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_direct_mode_without_upstream_falls_back_to_backend(tmp_path):
    """MockBackend has no OpenAI server: direct mode must still answer (non-stream and stream)."""
    from fastapi.testclient import TestClient

    app = create_app(mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT, models_dir=tmp_path, bin_dir=tmp_path, db_path=tmp_path / "s.db")
    with TestClient(app) as c:
        r = c.post("/v1/messages", json={"model": "claude-x", "max_tokens": 64, "tools": TOOLS_ANTHROPIC, "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200 and r.json()["content"][0]["type"] == "text"
        with c.stream("POST", "/v1/chat/completions", json={"model": "localmesh-coder", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as s:
            body = "".join(s.iter_text())
        assert body.rstrip().endswith("data: [DONE]")


def test_client_fidelity_for_agents(server):
    """Same family as the adaptive-thinking bug: what agents send must reach the model, what they read must be right."""
    import httpx

    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 400_000}}
    # an image inside a tool result reaches the model (as a user image right after the tool results)
    RECEIVED.clear()
    r = httpx.post(f"{server}/v1/messages", timeout=30, json={
        "model": "localmesh-coder", "max_tokens": 64, "tools": TOOLS_ANTHROPIC,
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}, "top_k": 7,
        "messages": [
            {"role": "user", "content": "look at shot.png"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "shot.png"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [png]}]},
        ]})
    assert r.status_code == 200, r.text
    sent = RECEIVED[-1]
    roles = [m["role"] for m in sent["messages"]]
    assert roles[-2:] == ["tool", "user"] and sent["messages"][-1]["content"][1]["type"] == "image_url"
    assert sent["parallel_tool_calls"] is False and sent["top_k"] == 7  # the client's choices win
    # no limit from the client: the context budget; tools: several calls per turn allowed
    RECEIVED.clear()
    httpx.post(f"{server}/v1/chat/completions", timeout=30, json={
        "model": "localmesh-coder", "messages": [{"role": "system", "content": "A"}, {"role": "user", "content": "hi"},
                                                 {"role": "system", "content": "B"}],
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]})
    sent = RECEIVED[-1]
    assert sent["parallel_tool_calls"] is True and sent["max_tokens"] > 1024  # the context budget, not a fixed cap
    assert [m["role"] for m in sent["messages"]] == ["system", "user"] and sent["messages"][0]["content"] == "A\n\nB"
    # images are counted as images, not as their base64 text
    n = httpx.post(f"{server}/v1/messages/count_tokens", timeout=10, json={
        "model": "x", "messages": [{"role": "user", "content": [png, {"type": "text", "text": "what is it?"}]}]}).json()
    assert n["input_tokens"] < 2000
    # the real prompt size reaches the client at the end of the stream
    with httpx.stream("POST", f"{server}/v1/messages", timeout=30, json={
            "model": "localmesh-coder", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as s:
        body = "".join(s.iter_text())
    delta = next(json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ") and '"message_delta"' in line)
    assert delta["usage"]["input_tokens"] == 40


def test_context_overflow_uses_the_shapes_clients_compact_on(server):
    import httpx

    r = httpx.post(f"{server}/v1/messages", timeout=10, json={
        "model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "OVERFLOW"}]})
    assert r.status_code == 400 and r.json()["error"]["message"].startswith("prompt is too long")
    r = httpx.post(f"{server}/v1/chat/completions", timeout=10, json={
        "model": "localmesh-coder", "messages": [{"role": "user", "content": "OVERFLOW"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"


def test_a_tool_call_cut_by_the_token_limit_is_reported_as_cut():
    from localmesh.compat import openai_to_anthropic_response

    data = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "write", "arguments": '{"path": "a'}}]}, "finish_reason": "length"}]}
    assert openai_to_anthropic_response(data, model="m")["stop_reason"] == "max_tokens"
    tr = AnthropicStreamTranslator(model="m")
    tr.feed({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "write", "arguments": "{"}}]}}]})
    tr.feed({"choices": [{"delta": {}, "finish_reason": "length"}]})
    assert '"stop_reason": "max_tokens"' in tr.finish()


def _tiny_pdf(text: str) -> bytes:
    """A one-page PDF with `text` (hand-built: no PDF writer needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def test_stop_sequences_pdfs_and_rich_auto_requests(server):
    import base64

    import httpx

    pytest.importorskip("pypdf")
    # the stop sequence that fired is reported, streaming and not
    body = {"model": "localmesh-coder", "max_tokens": 64, "stop_sequences": [" local", " from"],
            "messages": [{"role": "user", "content": "hi"}]}
    r = httpx.post(f"{server}/v1/messages", timeout=30, json=body).json()
    assert r["content"][0]["text"] == "Hello" and r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == " from"
    assert "stop" not in RECEIVED[-1]
    with httpx.stream("POST", f"{server}/v1/messages", timeout=30, json={**body, "stream": True}) as s:
        text = "".join(s.iter_text())
    assert '"stop_sequence": " from"' in text and '"stop_reason": "stop_sequence"' in text and " local" not in text
    # a PDF document reaches the model as its text; an image by file id is a clear 400, not silently dropped
    pdf = base64.b64encode(_tiny_pdf("Invoice total 42 EUR")).decode()
    RECEIVED.clear()
    r = httpx.post(f"{server}/v1/messages", timeout=30, json={"model": "localmesh-coder", "max_tokens": 32, "messages": [
        {"role": "user", "content": [{"type": "document", "title": "invoice", "source": {
            "type": "base64", "media_type": "application/pdf", "data": pdf}}, {"type": "text", "text": "total?"}]}]})
    assert r.status_code == 200 and "Invoice total 42 EUR" in json.dumps(RECEIVED[-1]["messages"])
    r = httpx.post(f"{server}/v1/messages", timeout=30, json={"model": "localmesh-coder", "max_tokens": 32, "messages": [
        {"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f1"}}]}]})
    assert r.status_code == 400 and "file id" in r.json()["error"]["message"]
    # localmesh-auto with a system prompt (an SDK default) goes to one model with the prompt, not the pipeline
    RECEIVED.clear()
    httpx.post(f"{server}/v1/chat/completions", timeout=30, json={"model": "localmesh-auto", "messages": [
        {"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "hi"}]})
    assert RECEIVED and RECEIVED[-1]["messages"][0] == {"role": "system", "content": "Answer in JSON."}


def test_claude_code_billing_header_does_not_break_the_prompt_cache():
    """Claude Code's first system block changes on every request: dropped, so the prompt prefix stays stable."""
    a = anthropic_to_openai_messages([{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.332.9a2; cc_entrypoint=cli;"},
                                      {"type": "text", "text": "You are a coding agent."}], [{"role": "user", "content": "hi"}])
    b = anthropic_to_openai_messages([{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.332.ef6; cc_entrypoint=cli;"},
                                      {"type": "text", "text": "You are a coding agent."}], [{"role": "user", "content": "hi"}])
    assert a == b and a[0] == {"role": "system", "content": "You are a coding agent."}
    s = anthropic_to_openai_messages("x-anthropic-billing-header: cc_version=1.2.3;\nBe brief.", [{"role": "user", "content": "x"}])
    assert s[0]["content"] == "Be brief."


def test_ollama_api_chat_tags_tools_images_and_think(server):
    """Apps that only speak Ollama: same direct path (and GPU governor) as /v1."""
    import httpx

    tags = httpx.get(f"{server}/api/tags", timeout=10).json()["models"]
    assert tags and all(t["name"].endswith(":latest") for t in tags)
    RECEIVED.clear()
    r = httpx.post(f"{server}/api/chat", timeout=30, json={
        "model": "localmesh-coder:latest", "stream": False, "think": True, "options": {"num_predict": 99, "temperature": 0.3},
        "messages": [{"role": "user", "content": "what is this?", "images": ["AAAA"]}]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["done"] is True and d["message"]["content"] == "Hello from local" and d["message"]["thinking"] == "Let me think."
    sent = RECEIVED[-1]
    assert sent["max_tokens"] == 99 and sent["temperature"] == 0.3 and sent["chat_template_kwargs"]["enable_thinking"] is True
    assert sent["messages"][-1]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"
    # streaming NDJSON with a tool call, then the tool result goes back with a matching id
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}}}]
    with httpx.stream("POST", f"{server}/api/chat", timeout=30, json={
            "model": "localmesh-coder", "tools": tools, "messages": [{"role": "user", "content": "open main.py"}]}) as s:
        lines = [json.loads(x) for x in s.iter_lines() if x.strip()]
    assert lines[-1]["done"] is True
    call = next(x["message"]["tool_calls"][0] for x in lines if x["message"].get("tool_calls"))
    assert call["function"] == {"name": "read_file", "arguments": {"path": "main.py"}}
    RECEIVED.clear()
    httpx.post(f"{server}/api/chat", timeout=30, json={"model": "localmesh-coder", "stream": False, "tools": tools, "messages": [
        {"role": "user", "content": "open main.py"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_name": "read_file", "content": "print(1)"}]})
    msgs = RECEIVED[-1]["messages"]
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == msgs[-2]["tool_calls"][0]["id"]
    assert json.loads(msgs[-2]["tool_calls"][0]["function"]["arguments"]) == {"path": "main.py"}
