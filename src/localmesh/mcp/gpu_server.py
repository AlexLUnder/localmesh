"""Stdio MCP server for the GPU governor: lets an agent or another program take the card through LocalMesh.

Run ``localmesh gpu-mcp --url http://<node>:8000`` from an MCP client (Claude Code, Codex, Claude Desktop…).
The tools call the node's lease API (``/api/gpu/leases``) with the owner token or a device token of scope
``api``; see docs/GPU_GOVERNOR.md.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Optional, TextIO

import httpx

from localmesh.mcp.server import MCP_PROTOCOL_VERSION

TOOLS: list[dict[str, Any]] = [
    {
        "name": "gpu_status",
        "description": "Who holds the GPU now (chat model, images, video, an external program), who waits, and the "
        "active external leases.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gpu_acquire",
        "description": "Take the GPU for a program outside LocalMesh (training, a benchmark, another app's test). "
        "Blocks until LocalMesh has freed the card (stopping the chat model, unloading images and Ollama) or "
        "wait_s passes. Returns a lease_id: renew it before it expires and release it when done.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "program": {"type": "string", "description": "Name shown in LocalMesh while you hold the card."},
                "ttl_s": {"type": "number", "description": "Lease length in seconds (default 600, max 3600)."},
                "wait_s": {"type": "number", "description": "How long to wait for the card (default 600, max 1800)."},
            },
            "required": ["program"],
        },
    },
    {
        "name": "gpu_renew",
        "description": "Extend a GPU lease (call it before expires_in_s reaches 0 while the job runs).",
        "inputSchema": {
            "type": "object",
            "properties": {"lease_id": {"type": "string"}, "ttl_s": {"type": "number"}},
            "required": ["lease_id"],
        },
    },
    {
        "name": "gpu_release",
        "description": "Give the GPU back (free the VRAM first). The chat model returns after a short idle time.",
        "inputSchema": {"type": "object", "properties": {"lease_id": {"type": "string"}}, "required": ["lease_id"]},
    },
]


class GpuMCPServer:
    def __init__(self, url: str, token: Optional[str] = None, *, client: Optional[httpx.Client] = None) -> None:
        self.url = url.rstrip("/")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = client or httpx.Client(headers=headers, timeout=30.0)
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "gpu_status": lambda a: self._call("GET", "/api/gpu"),
            "gpu_acquire": self._acquire,
            "gpu_renew": lambda a: self._call(
                "POST", f"/api/gpu/leases/{self._id(a)}/renew", json={"ttl_s": a.get("ttl_s")}
            ),
            "gpu_release": lambda a: self._call("DELETE", f"/api/gpu/leases/{self._id(a)}"),
        }

    @staticmethod
    def _id(args: dict[str, Any]) -> str:
        lease_id = str(args.get("lease_id") or "").strip()
        if not lease_id.isalnum():
            raise ValueError("lease_id is required")
        return lease_id

    def _acquire(self, args: dict[str, Any]) -> Any:
        wait = float(args.get("wait_s") or 600)
        body = {"program": args.get("program"), "ttl_s": args.get("ttl_s"), "wait_s": wait}
        return self._call("POST", "/api/gpu/leases", json=body, timeout=min(wait, 1800) + 60)

    def _call(self, method: str, path: str, *, json: Any = None, timeout: float = 30.0) -> Any:
        r = self.http.request(method, f"{self.url}{path}", json=json, timeout=timeout)
        try:
            data = r.json()
        except ValueError:
            data = {"detail": r.text[:300]}
        if r.status_code >= 400:
            raise RuntimeError(f"{r.status_code}: {data.get('detail', data) if isinstance(data, dict) else data}")
        return data

    def handle_message(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}
        if req_id is None and method.startswith("notifications/"):
            return None
        if method == "initialize":
            result: Any = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "localmesh-gpu", "version": "1"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            handler = self._handlers.get(str(params.get("name") or ""))
            if handler is None:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Unknown tool"}}
            try:
                text = json.dumps(handler(params.get("arguments") or {}), indent=2)
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            except Exception as exc:
                result = {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def serve_stdio(self, *, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        inp, out = stdin or sys.stdin, stdout or sys.stdout
        for raw in inp:
            line = raw.strip()
            if not line:
                continue
            try:
                resp = self.handle_message(json.loads(line))
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
