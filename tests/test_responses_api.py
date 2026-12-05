"""/v1/responses (OpenAI Responses API) and /v1/completions on top of the direct chat path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.responses_api import (
    ResponsesInputError,
    ResponsesStreamTranslator,
    chat_to_response,
    input_to_messages,
    response_to_messages,
    text_format_to_chat,
    tools_to_chat,
)


def _events(raw: str) -> list[dict]:
    out = []
    for block in raw.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        data = json.loads(lines["data"])
        assert data["type"] == lines["event"]
        out.append(data)
    return out


def test_input_items_become_chat_messages() -> None:
    msgs = input_to_messages([
        {"role": "developer", "content": "Be brief."},
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "What is in it?"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ]},
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Roma"}'},
        {"type": "function_call", "call_id": "call_2", "name": "get_time", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "18 C"},
        {"type": "function_call_output", "call_id": "call_2", "output": [{"type": "input_text", "text": "10:00"}]},
    ])
    assert msgs[0] == {"role": "system", "content": "Be brief."}
    assert msgs[1]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert msgs[2]["role"] == "assistant" and [c["id"] for c in msgs[2]["tool_calls"]] == ["call_1", "call_2"]
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": "18 C"}
    assert msgs[4]["content"] == "10:00"
    assert input_to_messages("ciao") == [{"role": "user", "content": "ciao"}]
    with pytest.raises(ResponsesInputError):
        input_to_messages([{"type": "computer_call"}])


def test_tools_and_formats_translate() -> None:
    tools = tools_to_chat([{"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}},
                           {"type": "web_search"}])
    assert tools == [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    rf = text_format_to_chat({"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}, "strict": True}})
    assert rf == {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}, "strict": True}}


def test_chat_answer_becomes_response_items() -> None:
    data = {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "Checking.", "reasoning_content": "need weather",
        "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Roma"}'}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    resp = chat_to_response(data, resp_id="resp_1", model="m", request={})
    assert [i["type"] for i in resp["output"]] == ["reasoning", "message", "function_call"]
    assert resp["output"][2]["call_id"] == "call_9" and resp["status"] == "completed"
    assert resp["output_text"] == "Checking." and resp["usage"]["total_tokens"] == 15
    assert response_to_messages(resp)[0]["tool_calls"][0]["id"] == "call_9"
    cut = chat_to_response({"choices": [{"finish_reason": "length", "message": {"content": "abc"}}]},
                           resp_id="r", model="m", request={})
    assert cut["status"] == "incomplete" and cut["incomplete_details"] == {"reason": "max_output_tokens"}


def test_stream_translator_emits_typed_events() -> None:
    tr = ResponsesStreamTranslator(resp_id="resp_1", model="m", request={})
    raw = tr.start()
    for chunk in [
        {"choices": [{"delta": {"reasoning_content": "think"}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "f", "arguments": '{"a"'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 3, "completion_tokens": 4}},
    ]:
        raw += tr.feed(chunk)
    raw += tr.finish()
    ev = _events(raw)
    kinds = [e["type"] for e in ev]
    assert kinds[:2] == ["response.created", "response.in_progress"] and kinds[-1] == "response.completed"
    assert [e["sequence_number"] for e in ev] == list(range(len(ev)))
    assert "response.reasoning_text.delta" in kinds and kinds.count("response.output_text.delta") == 2
    assert kinds.count("response.output_item.added") == 3 == kinds.count("response.output_item.done")
    done = next(e for e in ev if e["type"] == "response.function_call_arguments.done")
    assert done["arguments"] == '{"a":1}'
    final = ev[-1]["response"]
    assert [i["type"] for i in final["output"]] == ["reasoning", "message", "function_call"]
    assert final["output"][1]["content"][0]["text"] == "Hello" and final["usage"]["output_tokens"] == 4


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))


def test_api_responses_store_and_continue(client: TestClient) -> None:
    r = client.post("/v1/responses", json={"model": "localmesh-coder", "input": "Write hello world in Python",
                                           "instructions": "Answer with code."})
    assert r.status_code == 200, r.text
    first = r.json()
    assert first["object"] == "response" and first["status"] == "completed" and first["output_text"]
    assert client.get(f"/v1/responses/{first['id']}").json()["id"] == first["id"]
    r2 = client.post("/v1/responses", json={"model": "localmesh-coder", "input": "Now in Rust", "previous_response_id": first["id"]})
    assert r2.status_code == 200 and r2.json()["previous_response_id"] == first["id"]
    assert client.post("/v1/responses", json={"input": "x", "previous_response_id": "resp_missing"}).status_code == 404
    assert client.delete(f"/v1/responses/{first['id']}").json()["deleted"] is True
    assert client.get(f"/v1/responses/{first['id']}").status_code == 404
    assert client.post("/v1/responses", json={"input": [{"type": "input_file"}]}).status_code == 400


def test_api_responses_stream(client: TestClient) -> None:
    with client.stream("POST", "/v1/responses", json={"input": "Say hi", "stream": True}) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    ev = _events(raw)
    assert ev[0]["type"] == "response.created" and ev[-1]["type"] == "response.completed"
    text = "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta")
    assert text and ev[-1]["response"]["output"][0]["content"][0]["text"] == text


def test_api_text_completions(client: TestClient) -> None:
    r = client.post("/v1/completions", json={"prompt": "def fib(n):", "max_tokens": 32})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["object"] == "text_completion" and data["choices"][0]["text"]
    with client.stream("POST", "/v1/completions", json={"prompt": "def fib(n):", "stream": True}) as s:
        raw = "".join(s.iter_text())
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
    assert chunks and all(c["object"] == "text_completion" for c in chunks) and "text" in chunks[0]["choices"][0]
    assert client.post("/v1/completions", json={"prompt": ["a", "b"]}).status_code == 400


def test_official_openai_sdk_talks_to_responses(client: TestClient) -> None:
    openai = pytest.importorskip("openai")
    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=client)
    resp = sdk.responses.create(model="localmesh-coder", input="Say hi")
    assert resp.status == "completed" and resp.output_text
    stream = sdk.responses.create(model="localmesh-coder", input="Say hi", stream=True)
    kinds = [e.type for e in stream]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
