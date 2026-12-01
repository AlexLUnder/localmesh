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
