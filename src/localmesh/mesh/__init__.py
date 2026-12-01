"""Multi-node Tailscale/LAN Mesh coordination with automatic local fallback."""

from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, PeerHealth

__all__ = ["MeshCoordinator", "MeshPeer", "PeerHealth"]
