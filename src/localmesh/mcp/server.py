"""LocalMesh MCP Server (JSON-RPC 2.0 over stdio and Streamable HTTP).

Exposes LocalMesh's local multi-specialist pipeline and Tailscale/LAN Mesh as standard MCP tools
usable from Claude Desktop, Cursor, VS Code, Antigravity, or any MCP-compatible host.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional, TextIO

from localmesh import __version__
from localmesh.hardware.profiler import HardwareProfile
from localmesh.mesh.coordinator import MeshCoordinator
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import SpecialistRole
from localmesh.runtime.pool import ModelPoolManager


MCP_PROTOCOL_VERSION = "2024-11-05"


class LocalMeshMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server backed by a LocalMesh CollaborationPipeline."""

    def __init__(
        self,
        *,
        pipeline: CollaborationPipeline,
        profile: HardwareProfile,
        pool: ModelPoolManager,
        mesh: Optional[MeshCoordinator] = None,
        server_name: str = "localmesh",
        server_version: str = __version__,
    ) -> None:
        self.pipeline = pipeline
        self.profile = profile
        self.pool = pool
        self.mesh = mesh
        self.server_name = server_name
        self.server_version = server_version
        self._tool_handlers: dict[str, Callable[[dict[str, Any]], str]] = {
            "localmesh_ask": self._tool_ask,
            "localmesh_code": self._tool_code,
            "localmesh_vision": self._tool_vision,
            "localmesh_mesh_status": self._tool_mesh_status,
        }

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "localmesh_ask",
                "description": "Run a prompt through LocalMesh's local/Mesh multi-specialist AI pipeline (100% private, zero cloud cost).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "User prompt or question."},
                        "roles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional explicit specialist sequence (e.g. ['reasoner', 'writer']).",
                        },
                        "max_tokens": {"type": "integer", "default": 1024},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "localmesh_code",
                "description": "Delegate coding, debugging, or CSV/data scripting to LocalMesh's Coder -> Writer specialists with local Python sandbox execution.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Coding or data analysis task."},
                        "files": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Optional filename -> text content map available in the sandbox.",
                        },
                        "max_tokens": {"type": "integer", "default": 1536},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "localmesh_vision",
                "description": "Inspect a local image or screenshot using LocalMesh's multimodal Vision specialist.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Question about the image."},
                        "image_path": {"type": "string", "description": "Local filesystem path to an image (.png/.jpg/.webp)."},
                        "image_data_url": {"type": "string", "description": "Optional data:image/...;base64,... URL."},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "localmesh_mesh_status",
                "description": "Inspect LocalMesh hardware tier, loaded VRAM models, and online Tailscale/LAN Mesh peers.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
        ]

    def _tool_ask(self, args: dict[str, Any]) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("'prompt' is required.")
        raw_roles = args.get("roles")
        explicit_roles = [SpecialistRole(str(r).strip().lower()) for r in raw_roles] if raw_roles else None
        max_tokens = int(args.get("max_tokens", 1024))
        res = self.pipeline.run(prompt, explicit_roles=explicit_roles, max_tokens=max_tokens)
        return res.final_answer

    def _tool_code(self, args: dict[str, Any]) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("'prompt' is required.")
        files = args.get("files") if isinstance(args.get("files"), dict) else None
        max_tokens = int(args.get("max_tokens", 1536))
        res = self.pipeline.run(
            prompt,
            attached_files=files,
            explicit_roles=[SpecialistRole.CODER, SpecialistRole.WRITER],
            max_tokens=max_tokens,
        )
        exec_out = res.handoff.artifacts.get("coder_execution_output", "").strip()
        if exec_out:
            return f"{res.final_answer}\n\n[Sandbox Output]\n{exec_out}"
        return res.final_answer

    def _tool_vision(self, args: dict[str, Any]) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("'prompt' is required.")
        data_url = str(args.get("image_data_url") or "").strip()
        if not data_url:
            img_path = str(args.get("image_path") or "").strip()
            if not img_path:
                raise ValueError("Provide either 'image_path' or 'image_data_url'.")
            p = Path(img_path)
            if not p.exists():
                raise FileNotFoundError(f"Image not found: {img_path}")
            ext = p.suffix.lower().lstrip(".") or "png"
            mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            data_url = f"data:{mime};base64,{b64}"

        res = self.pipeline.run(
            prompt,
            attached_images=[data_url],
            explicit_roles=[SpecialistRole.VISION],
            max_tokens=1024,
        )
        return res.final_answer

    def _tool_mesh_status(self, _args: dict[str, Any]) -> str:
        pool_stats = self.pool.stats()
        payload: dict[str, Any] = {
            "tier": self.profile.tier.label,
            "safe_memory_budget_gb": self.profile.safe_memory_budget_gb,
            "loaded_models": pool_stats.loaded_model_ids,
            "used_memory_gb": pool_stats.used_memory_gb,
            "peers": [p.model_dump() for p in self.mesh.probe_all()] if self.mesh and self.mesh.peers else [],
        }
        return json.dumps(payload, indent=2)

    def handle_message(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}

        # Notifications have no 'id' and require no response
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tool_definitions()}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = params.get("arguments") or {}
                handler = self._tool_handlers.get(tool_name)
                if handler is None:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    }
                try:
                    text = handler(arguments)
                    result = {"content": [{"type": "text", "text": text}], "isError": False}
                except Exception as tool_exc:
                    result = {"content": [{"type": "text", "text": f"Error: {tool_exc}"}], "isError": True}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(self, *, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                out.flush()
                continue

            response = self.handle_message(msg)
            if response is not None:
                out.write(json.dumps(response, ensure_ascii=False) + "\n")
                out.flush()
