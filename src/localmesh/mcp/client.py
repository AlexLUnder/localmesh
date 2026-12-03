"""LocalMesh MCP Client for discovering and invoking external MCP servers (stdio and HTTP)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Literal, Optional

import httpx
import yaml
from pydantic import BaseModel, Field


class MCPServerConfig(BaseModel):
    """Configuration entry for an external MCP server in config/mcp.yaml."""

    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: Optional[str] = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: Optional[str] = None
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class MCPConfigFile(BaseModel):
    version: str = "1.0"
    servers: list[MCPServerConfig] = Field(default_factory=list)


class MCPToolInfo(BaseModel):
    """Discovered tool metadata from an external MCP server."""

    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MCPClientManager:
    """Connects to configured stdio or Streamable HTTP MCP servers to list and call tools."""

    def __init__(self, servers: Optional[list[MCPServerConfig]] = None, *, timeout_s: float = 20.0) -> None:
        self.servers = [s for s in (servers or []) if s.enabled]
        self._by_name = {s.name: s for s in self.servers}
        self.timeout_s = timeout_s

    @classmethod
    def from_file(cls, path: Path) -> MCPClientManager:
        if not path.exists():
            return cls(servers=[])
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and raw.get("servers") is None:
            raw["servers"] = []
        cfg = MCPConfigFile.model_validate(raw)
        return cls(servers=cfg.servers)

    @classmethod
    def load_default(cls) -> MCPClientManager:
        candidates = [
            Path.home() / ".localmesh" / "mcp.yaml",
            Path.cwd() / "config" / "mcp.yaml",
            Path(__file__).resolve().parents[3] / "config" / "mcp.yaml",
        ]
        for p in candidates:
            if p.exists():
                return cls.from_file(p)
        return cls(servers=[])

    def _rpc_http(
        self,
        server: MCPServerConfig,
        messages: list[dict[str, Any]],
        *,
        client: Optional[httpx.Client] = None,
    ) -> dict[str, Any]:
        if not server.url:
            raise ValueError(f"MCP HTTP server '{server.name}' is missing 'url'.")
        owns = client is None
        http = client or httpx.Client(timeout=self.timeout_s)
        last_resp: dict[str, Any] = {}
        try:
            for msg in messages:
                resp = http.post(
                    server.url,
                    headers={"Content-Type": "application/json", **server.headers},
                    json=msg,
                )
                resp.raise_for_status()
                if msg.get("id") is not None:
                    last_resp = resp.json()
        finally:
            if owns:
                http.close()
        return last_resp

    def _rpc_stdio(self, server: MCPServerConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if not server.command:
            raise ValueError(f"MCP stdio server '{server.name}' is missing 'command'.")
        env = {**os.environ, **server.env}
        payload = "\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n"
        proc = subprocess.run(
            [server.command, *server.args],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=self.timeout_s,
            check=False,
        )
        responses: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                responses.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if not responses:
            detail = (proc.stderr or "").strip()[-300:]
            raise RuntimeError(f"No valid JSON-RPC response from MCP server '{server.name}' ({detail})")
        return responses[-1]

    def _exchange(
        self,
        server: MCPServerConfig,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        client: Optional[httpx.Client] = None,
    ) -> dict[str, Any]:
        handshake = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "localmesh-client", "version": "0.2.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}},
        ]
        if server.transport == "http":
            resp = self._rpc_http(server, handshake, client=client)
        else:
            resp = self._rpc_stdio(server, handshake)
        if "error" in resp and resp["error"]:
            raise RuntimeError(f"MCP error from '{server.name}': {resp['error']}")
        return resp.get("result") or {}

    def list_tools(self, *, client: Optional[httpx.Client] = None) -> list[MCPToolInfo]:
        tools: list[MCPToolInfo] = []
        for srv in self.servers:
            try:
                res = self._exchange(srv, "tools/list", client=client)
                for item in res.get("tools") or []:
                    tools.append(
                        MCPToolInfo(
                            server=srv.name,
                            name=str(item.get("name", "")),
                            description=str(item.get("description", "")),
                            input_schema=dict(item.get("inputSchema") or {}),
                        )
                    )
            except Exception:
                continue
        return tools

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        client: Optional[httpx.Client] = None,
    ) -> dict[str, Any]:
        srv = self._by_name.get(server_name)
        if srv is None:
            raise KeyError(f"Unknown or disabled MCP server: '{server_name}'")
        return self._exchange(
            srv,
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            client=client,
        )
