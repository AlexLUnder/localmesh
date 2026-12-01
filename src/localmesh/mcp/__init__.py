"""Model Context Protocol (MCP) Server & Client support for LocalMesh."""

from localmesh.mcp.client import MCPClientManager, MCPConfigFile, MCPServerConfig, MCPToolInfo
from localmesh.mcp.server import LocalMeshMCPServer

__all__ = [
    "LocalMeshMCPServer",
    "MCPClientManager",
    "MCPConfigFile",
    "MCPServerConfig",
    "MCPToolInfo",
]
