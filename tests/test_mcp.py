"""Tests for LocalMesh MCP Server (stdio + Streamable HTTP) and MCP Client (stdio + HTTP)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import httpx
from starlette.requests import Request

from localmesh.api import create_app, is_request_authorized
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.mcp.client import MCPClientManager, MCPServerConfig
from localmesh.mcp.server import LocalMeshMCPServer
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def test_mcp_server_stdio_and_tool_calls() -> None:
    profile = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    with ModelPoolManager(MockBackend(), profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        server = LocalMeshMCPServer(pipeline=pipeline, profile=profile, pool=pool)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "localmesh_ask", "arguments": {"prompt": "Explain local AI"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "localmesh_mesh_status", "arguments": {}},
            },
        ]
        stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout_buf = io.StringIO()
        server.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

    responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    assert len(responses) == 4  # notification emits no response
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "localmesh"

    tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
    assert {"localmesh_ask", "localmesh_code", "localmesh_vision", "localmesh_mesh_status"}.issubset(set(tool_names))

    assert responses[2]["result"]["isError"] is False
    assert responses[2]["result"]["content"][0]["text"].strip()

    status_json = json.loads(responses[3]["result"]["content"][0]["text"])
    assert "tier" in status_json
    assert "safe_memory_budget_gb" in status_json


def test_mcp_http_endpoint_and_token_auth(tmp_path: Path) -> None:
    req_unauth = Request({"type": "http", "method": "POST", "path": "/mcp", "query_string": b"", "headers": []})
    req_auth = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer mcp-tok")],
        }
    )
    assert is_request_authorized(req_unauth, "mcp-tok") is False
    assert is_request_authorized(req_auth, "mcp-tok") is True

    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    resp = routes["/mcp"]({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    data = json.loads(resp.body.decode("utf-8"))
    assert data["id"] == 10
    assert len(data["result"]["tools"]) == 4


def test_mcp_client_http_and_live_stdio_subprocess() -> None:
    # 1. HTTP transport via MockTransport
    def http_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2024-11-05"}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"tools": [{"name": "ping_tool", "description": "Returns pong", "inputSchema": {}}]},
                },
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"content": [{"type": "text", "text": "pong!"}], "isError": False},
                },
            )
        return httpx.Response(404)

    http_mgr = MCPClientManager(
        servers=[MCPServerConfig(name="remote-http", transport="http", url="http://100.64.0.50:8000/mcp")]
    )
    with httpx.Client(transport=httpx.MockTransport(http_handler)) as client:
        tools = http_mgr.list_tools(client=client)
        assert len(tools) == 1
        assert tools[0].name == "ping_tool"
        call_res = http_mgr.call_tool("remote-http", "ping_tool", {}, client=client)
        assert call_res["content"][0]["text"] == "pong!"

    # 2. Live stdio transport against LocalMesh's own CLI MCP server (--mock --tier 0)
    stdio_mgr = MCPClientManager(
        servers=[
            MCPServerConfig(
                name="self-stdio",
                transport="stdio",
                command=sys.executable,
                args=["-m", "localmesh.cli", "mcp", "--mock", "--tier", "0"],
            )
        ]
    )
    stdio_tools = stdio_mgr.list_tools()
    assert any(t.name == "localmesh_ask" for t in stdio_tools)
    stdio_res = stdio_mgr.call_tool("self-stdio", "localmesh_mesh_status", {})
    assert stdio_res["isError"] is False
    assert "Tier 0" in stdio_res["content"][0]["text"]


def test_think_stripping_web_search_parser_and_agentic_mcp_pipeline() -> None:
    from localmesh.orchestrator.handoff import HandoffPacket
    from localmesh.orchestrator.web_search import format_search_context, parse_ddg_html
    from localmesh.registry.catalog import SpecialistRole
    from localmesh.runtime.backend import GenerationResult, InferenceBackend

    # 1. <think> blocks must be stripped from handoff summaries
    summary = HandoffPacket.compress_text("<think>long internal chain of thought...</think>\nFinal clean conclusion.")
    assert "internal chain" not in summary
    assert "Final clean conclusion." in summary

    # 2. DuckDuckGo HTML parser extracts title, url, snippet cleanly
    sample_html = (
        '<a class="result__a" href="https://example.org/ai">Local AI Guide</a>'
        '<a class="result__snippet">Run open-weight models privately on consumer PCs.</a>'
    )
    parsed = parse_ddg_html(sample_html)
    assert len(parsed) == 1
    assert parsed[0].title == "Local AI Guide"
    assert "example.org/ai" in format_search_context(parsed)

    # 3. Agentic MCP tool-calling inside CollaborationPipeline
    class _FakeMCPClient:
        servers = [MCPServerConfig(name="demo", transport="http", url="http://127.0.0.1:9999/mcp")]

        def list_tools(self):
            from localmesh.mcp.client import MCPToolInfo
            return [MCPToolInfo(server="demo", name="get_weather", description="Get city weather")]

        def call_tool(self, server_name: str, tool_name: str, arguments: dict):
            return {"content": [{"type": "text", "text": f"{arguments.get('city')}: 22C sunny"}], "isError": False}

    class _ToolEmittingBackend(InferenceBackend):
        def __init__(self) -> None:
            self.loaded: set[str] = set()
            self.writer_prompt = ""

        def load(self, model, profile) -> float:
            self.loaded.add(model.id)
            return 1.0

        def unload(self, model_id: str) -> None:
            self.loaded.discard(model_id)

        def is_loaded(self, model_id: str) -> bool:
            return model_id in self.loaded

        def generate(self, model, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
            if model.role == SpecialistRole.REASONER:
                content = '<mcp_call>{"server": "demo", "tool": "get_weather", "arguments": {"city": "Rome"}}</mcp_call>'
            else:
                self.writer_prompt = user_prompt
                content = "Rome is 22C and sunny."
            return GenerationResult(
                content=content,
                model_id=model.id,
                prompt_tokens=10,
                completion_tokens=10,
                ttft_ms=5.0,
                total_time_ms=10.0,
                tokens_per_second=100.0,
            )

        def close(self) -> None:
            self.loaded.clear()

    profile = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    backend = _ToolEmittingBackend()
    with ModelPoolManager(backend, profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool, mcp_client=_FakeMCPClient())
        res = pipeline.run("Weather in Rome?", explicit_roles=[SpecialistRole.REASONER, SpecialistRole.WRITER])

    assert res.handoff.artifacts.get("mcp::demo/get_weather") == "Rome: 22C sunny"
    assert "Rome: 22C sunny" in backend.writer_prompt
