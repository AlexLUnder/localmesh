"""Agent fidelity suite: does a LocalMesh node (or any OpenAI/Anthropic-compatible server) behave the way
coding agents such as Claude Code, Codex and OpenAI SDK apps expect?

Each check sends the kind of request those agents send and verifies the part of the answer they rely on:

  anthropic-stream     /v1/messages streaming: event order, text, real usage (input_tokens > 0)
  anthropic-thinking   thinking enabled: thinking blocks stream before the text
  anthropic-tools      tool_use with valid JSON input, stop_reason tool_use, then a tool_result round trip
  anthropic-stop       stop_sequences: stop_reason stop_sequence and the sequence that fired
  openai-no-max        chat without max_tokens (Codex, SDKs): the answer finishes (finish_reason stop)
  openai-parallel      two independent tool calls in one turn
  responses-tools      /v1/responses (Codex): a function_call item with JSON arguments
  count-tokens         /v1/messages/count_tokens answers a positive number
  cache-reuse          a long prompt sent twice with a different Claude Code billing header: the second
                       first-token time must be much lower (llama.cpp prompt cache reused)

    python scripts/agent_fidelity.py --url http://node:8000 --model qwen4-35b-a3b [--token-file F] [--json out.json]

The token comes from --token-file, LOCALMESH_TOKEN, or ~/.localmesh/token. Exit code 1 when a check fails.
Results are model-dependent (a model that ignores tools fails the tool checks): run it on the model you use.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
OPENAI_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                      "parameters": WEATHER_TOOL["input_schema"]}},
    {"type": "function", "function": {"name": "get_time", "description": "Current local time for a city.",
                                      "parameters": WEATHER_TOOL["input_schema"]}},
]


class Suite:
    def __init__(self, url: str, model: str, token: str | None, timeout: float) -> None:
        self.url = url.rstrip("/")
        self.model = model
        headers = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
        if token:
            headers["authorization"] = f"Bearer {token}"
            headers["x-api-key"] = token
        self.http = httpx.Client(headers=headers, timeout=timeout)
        self.results: list[dict[str, Any]] = []

    # -- helpers -------------------------------------------------------------------------------
    def post(self, path: str, body: dict, **kw) -> dict:
        r = self.http.post(self.url + path, json=body, **kw)
        if r.status_code >= 400:
            raise AssertionError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def stream_events(self, path: str, body: dict, headers: dict | None = None) -> tuple[list[dict], float]:
        """SSE events (parsed JSON) and the time to the first content delta."""
        events: list[dict] = []
        t0 = time.perf_counter()
        first = 0.0
        with self.http.stream("POST", self.url + path, json=body, headers=headers or {}) as r:
            if r.status_code >= 400:
                raise AssertionError(f"HTTP {r.status_code}: {r.read()[:300]!r}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if not first and ev.get("type") == "content_block_delta":
                    first = time.perf_counter() - t0
                events.append(ev)
        return events, first

    def check(self, name: str, fn: Callable[[], str]) -> None:
        t0 = time.perf_counter()
        try:
            note = fn() or ""
            ok = True
        except Exception as exc:  # a failed assertion or a transport error: report and go on
            note, ok = f"{type(exc).__name__}: {exc}", False
        secs = time.perf_counter() - t0
        self.results.append({"check": name, "ok": ok, "seconds": round(secs, 2), "note": note})
        print(f"{'PASS' if ok else 'FAIL'} {name:<20} {secs:6.1f} s  {note}", flush=True)

    def msg(self, content: Any, **extra) -> dict:
        return {"model": self.model, "max_tokens": extra.pop("max_tokens", 1024),
                "messages": [{"role": "user", "content": content}], **extra}

    # -- checks --------------------------------------------------------------------------------
    def anthropic_stream(self) -> str:
        events, ttft = self.stream_events("/v1/messages", self.msg("Reply with the single word: pong", stream=True))
        types = [e.get("type") for e in events]
        assert types[0] == "message_start" and types[-1] == "message_stop", f"event order {types[:3]}…{types[-2:]}"
        text = "".join(e["delta"].get("text", "") for e in events if e.get("type") == "content_block_delta")
        assert "pong" in text.lower(), f"text {text[:80]!r}"
        usage = next(e for e in events if e.get("type") == "message_delta").get("usage", {})
        start_usage = events[0]["message"].get("usage", {})
        inp = usage.get("input_tokens") or start_usage.get("input_tokens") or 0
        assert inp > 0 and usage.get("output_tokens", 0) > 0, f"usage {usage} / {start_usage}"
        return f"first token {ttft:.2f} s, input_tokens {inp}"

    def anthropic_thinking(self) -> str:
        body = self.msg("What is 17 * 23? Answer with the number.", stream=True, max_tokens=4096,
                        thinking={"type": "enabled", "budget_tokens": 2048})
        events, _ = self.stream_events("/v1/messages", body)
        blocks = [e["content_block"]["type"] for e in events if e.get("type") == "content_block_start"]
        assert "thinking" in blocks, f"blocks {blocks}"
        assert blocks.index("thinking") < blocks.index("text"), f"thinking after text: {blocks}"
        text = "".join(e["delta"].get("text", "") for e in events if e.get("type") == "content_block_delta")
        assert "391" in text, f"answer {text[-80:]!r}"
        return f"blocks {blocks}"

    def anthropic_tools(self) -> str:
        first = self.post("/v1/messages", self.msg("What's the weather in Rome? Use the tool.", tools=[WEATHER_TOOL]))
        assert first.get("stop_reason") == "tool_use", f"stop_reason {first.get('stop_reason')}"
        use = next(b for b in first["content"] if b["type"] == "tool_use")
        assert use["name"] == "get_weather" and "rome" in str(use["input"].get("city", "")).lower(), f"tool_use {use}"
        follow = {"model": self.model, "max_tokens": 1024, "tools": [WEATHER_TOOL], "messages": [
            {"role": "user", "content": "What's the weather in Rome? Use the tool."},
            {"role": "assistant", "content": first["content"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"],
                                          "content": "Sunny, 31 degrees Celsius."}]},
        ]}
        second = self.post("/v1/messages", follow)
        text = " ".join(b.get("text", "") for b in second["content"] if b["type"] == "text")
        assert "31" in text and second.get("stop_reason") == "end_turn", f"after tool_result: {second.get('stop_reason')} {text[:100]!r}"
        return f"input {use['input']}"

    def anthropic_stop(self) -> str:
        res = self.post("/v1/messages", self.msg("Count from 1 to 10 separated by commas.", stop_sequences=["5"]))
        assert res.get("stop_reason") == "stop_sequence" and res.get("stop_sequence") == "5", \
            f"stop_reason {res.get('stop_reason')} stop_sequence {res.get('stop_sequence')}"
        return ""

    def openai_no_max(self) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": "Explain in three sentences why the sky is blue."}]}
        res = self.post("/v1/chat/completions", body)
        choice = res["choices"][0]
        assert choice["finish_reason"] == "stop", f"finish_reason {choice['finish_reason']}"
        assert len(choice["message"].get("content") or "") > 40, "empty answer"
        return f"{res.get('usage', {}).get('completion_tokens', '?')} tokens"

    def openai_parallel(self) -> str:
        body = {"model": self.model, "tools": OPENAI_TOOLS, "max_tokens": 2048, "messages": [
            {"role": "user", "content": "I need both the weather and the local time in Tokyo. Call both tools now."}]}
        res = self.post("/v1/chat/completions", body)
        calls = res["choices"][0]["message"].get("tool_calls") or []
        names = sorted(c["function"]["name"] for c in calls)
        assert names == ["get_time", "get_weather"], f"tool calls {names}"
        for c in calls:
            json.loads(c["function"]["arguments"])
        return ""

    def responses_tools(self) -> str:
        body = {"model": self.model, "input": "What's the weather in Oslo? Use the tool.", "max_output_tokens": 2048,
                "tools": [{"type": "function", "name": "get_weather", "description": "Current weather for a city.",
                           "parameters": WEATHER_TOOL["input_schema"]}]}
        res = self.post("/v1/responses", body)
        calls = [o for o in res.get("output", []) if o.get("type") == "function_call"]
        assert calls and calls[0]["name"] == "get_weather", f"output types {[o.get('type') for o in res.get('output', [])]}"
        args = json.loads(calls[0]["arguments"])
        assert "oslo" in str(args.get("city", "")).lower(), f"arguments {args}"
        return ""

    def count_tokens(self) -> str:
        res = self.post("/v1/messages/count_tokens", {"model": self.model, "messages": [{"role": "user", "content": "Hello there"}]})
        assert res.get("input_tokens", 0) > 0, f"{res}"
        return f"{res['input_tokens']} tokens"

    def cache_reuse(self) -> str:
        filler = "\n".join(f"Line {i}: the quick brown fox jumps over the lazy dog near the river bank." for i in range(500))
        system_base = "You are a careful assistant. Reference document follows.\n" + filler

        def run(nonce: str) -> float:
            # Claude Code puts a per-request billing line at the top of the system prompt
            system = [{"type": "text", "text": f"x-anthropic-billing-header: cc_version=2.1; cch={nonce};"},
                      {"type": "text", "text": system_base}]
            body = {"model": self.model, "max_tokens": 16, "stream": True, "system": system,
                    "messages": [{"role": "user", "content": "Reply with: ok"}]}
            _, ttft = self.stream_events("/v1/messages", body)
            return ttft

        cold = run(f"a{time.time_ns()}")
        warm = run(f"b{time.time_ns()}")
        assert warm < cold * 0.6 or warm < 0.5, f"cold {cold:.2f} s, warm {warm:.2f} s: prompt cache not reused"
        return f"cold {cold:.2f} s -> warm {warm:.2f} s"

    def run(self, only: list[str] | None) -> int:
        checks = {
            "anthropic-stream": self.anthropic_stream, "anthropic-thinking": self.anthropic_thinking,
            "anthropic-tools": self.anthropic_tools, "anthropic-stop": self.anthropic_stop,
            "openai-no-max": self.openai_no_max, "openai-parallel": self.openai_parallel,
            "responses-tools": self.responses_tools, "count-tokens": self.count_tokens, "cache-reuse": self.cache_reuse,
        }
        for name, fn in checks.items():
            if not only or name in only:
                self.check(name, fn)
        failed = [r["check"] for r in self.results if not r["ok"]]
        print(f"\n{len(self.results) - len(failed)}/{len(self.results)} passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
        return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--token-file")
    ap.add_argument("--only", nargs="*", help="run only these checks")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json", help="write the results to this file")
    a = ap.parse_args()
    token = os.environ.get("LOCALMESH_TOKEN")
    path = Path(a.token_file) if a.token_file else Path.home() / ".localmesh" / "token"
    if a.token_file or not token:
        token = path.read_text(encoding="utf-8").strip() if path.exists() else None
    suite = Suite(a.url, a.model, token, a.timeout)
    code = suite.run(a.only)
    if a.json:
        Path(a.json).write_text(json.dumps({"url": a.url, "model": a.model, "results": suite.results}, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
