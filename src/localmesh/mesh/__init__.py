"""Multi-node Tailscale / LAN Mesh coordination, discovery, and PIN pairing."""

from localmesh.mesh.coordinator import MeshConfigFile, MeshCoordinator, MeshPeer, PeerHealth
from localmesh.mesh.discovery import DiscoveredPeer, LANDiscoveryResponder, PairingManager, discover_lan_peers

__all__ = [
    "DiscoveredPeer",
    "LANDiscoveryResponder",
    "MeshConfigFile",
    "MeshCoordinator",
    "MeshPeer",
    "PairingManager",
    "PeerHealth",
    "discover_lan_peers",
]
