"""Hardware-aware Mesh Advisor: automatically recommends optimal mode, tier, and setup across devices."""

from __future__ import annotations

from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile, HardwareTier
from localmesh.mesh.coordinator import PeerHealth
from localmesh.registry.catalog import ModelRegistry, SpecialistRole


class MeshRecommendation(BaseModel):
    """Actionable Strata-style recommendation derived from local + mesh hardware."""

    mode: Literal["single_node", "smart_mesh", "lan_rpc_pool"]
    mode_label: str
    recommended_tier: int
    recommended_tier_label: str
    local_memory_gb: float
    combined_memory_gb: float
    online_peer_count: int
    lan_peer_count: int
    rpc_workers_active: int
    rpc_supported: bool
    headline: str
    rationale: str
    suggested_command: Optional[str] = None
    recommended_models: list[str] = Field(default_factory=list)


_TIER_MEM_EST_GB = {0: 4.0, 1: 8.0, 2: 24.0, 3: 48.0}


def _tier_for_combined_memory(mem_gb: float) -> HardwareTier:
    if mem_gb >= 44.0:
        return HardwareTier.TIER_3_CLUSTER
    if mem_gb >= 16.0:
        return HardwareTier.TIER_2_PROSUMER
    if mem_gb >= 8.0:
        return HardwareTier.TIER_1_CONSUMER
    return HardwareTier.TIER_0_ULTRALIGHT


def _estimate_peer_memory_gb(peer: PeerHealth) -> float:
    if peer.vram_free_gb is not None and peer.vram_free_gb > 1.0:
        return round(float(peer.vram_free_gb), 1)
    lvl = peer.tier_level if peer.tier_level is not None else 1
    return _TIER_MEM_EST_GB.get(int(lvl), 8.0)


def _extract_peer_host(url: str) -> str:
    try:
        parsed = urlparse(url)
        return parsed.hostname or url
    except Exception:
        return url


def recommend_mesh_setup(
    profile: HardwareProfile,
    peer_healths: Optional[list[PeerHealth]] = None,
    *,
    rpc_workers: Optional[list[str]] = None,
    rpc_supported: bool = False,
    registry: Optional[ModelRegistry] = None,
) -> MeshRecommendation:
    """Analyze local hardware, online mesh peers, latency, and RPC workers to recommend the best setup."""
    peers = [p for p in (peer_healths or []) if p.online]
    workers = [w for w in (rpc_workers or []) if w and w.strip()]

    if profile.primary_gpu and profile.use_gpu:
        local_mem_gb = round(float(profile.primary_gpu.vram_total_gb), 1)
    elif profile.os_name.lower() == "darwin" and profile.cpu_arch.lower() in {"arm64", "aarch64"}:
        local_mem_gb = round(float(profile.ram_total_gb), 1)
    else:
        local_mem_gb = round(float(profile.safe_memory_budget_gb), 1)

    peer_mems = [_estimate_peer_memory_gb(p) for p in peers]
    combined_mem_gb = round(local_mem_gb + sum(peer_mems), 1)

    # Low-latency peers (<= 6 ms) indicate wired/local LAN where llama.cpp RPC pooling is viable
    lan_peers = [p for p in peers if p.latency_ms <= 6.0]
    lan_combined_gb = round(local_mem_gb + sum(_estimate_peer_memory_gb(p) for p in lan_peers), 1)

    # If RPC workers are already active without LocalMesh peers probed, assume at least +16 GB per worker
    rpc_effective_gb = max(combined_mem_gb, round(local_mem_gb + len(workers) * 16.0, 1))
    lan_unlocked_tier = _tier_for_combined_memory(lan_combined_gb)
    rpc_unlocked_tier = _tier_for_combined_memory(rpc_effective_gb)

    suggested_cmd: Optional[str] = None
    if workers:
        rec_tier = HardwareTier(max(int(profile.tier), int(rpc_unlocked_tier)))
        mode: Literal["single_node", "smart_mesh", "lan_rpc_pool"] = "lan_rpc_pool"
        mode_label = "LAN VRAM Pooling (RPC)"
        headline = f"LAN VRAM Pool active ({len(workers)} worker) — {rec_tier.label} unlocked"
        rationale = (
            f"Pooling local {local_mem_gb:.0f} GB with {len(workers)} RPC worker(s) (~{rpc_effective_gb:.0f} GB est.). "
            "Switch Tier in the top bar to load larger single models across your wired LAN GPUs."
        )
        if not rpc_supported:
            rationale += " Note: current llama-server binary was not built with GGML_RPC=ON."
    elif lan_peers and int(lan_unlocked_tier) > int(profile.tier):
        rec_tier = lan_unlocked_tier
        mode = "lan_rpc_pool"
        mode_label = "LAN VRAM Pooling (RPC) Recommended"
        best_lan = min(lan_peers, key=lambda p: p.latency_ms)
        lan_host = _extract_peer_host(best_lan.url)
        headline = f"Wired LAN detected ({best_lan.latency_ms:.1f} ms) · ~{lan_combined_gb:.0f} GB combined → Unlock {rec_tier.label}"
        rationale = (
            f"Your local node ({local_mem_gb:.0f} GB) + LAN peer '{best_lan.name}' have ~{lan_combined_gb:.0f} GB combined memory "
            f"over a fast LAN link ({best_lan.latency_ms:.1f} ms). Enable LAN VRAM Pooling to run larger models across both machines, "
            "or keep Smart Mesh for 0s warm-model specialist switching."
        )
        suggested_cmd = f"localmesh rpc-worker --port 50052  # on {best_lan.name}, then add {lan_host}:50052 in Mesh -> Save RPC"
    elif peers:
        max_peer_tier = max(int(p.tier_level) for p in peers if p.tier_level is not None) if any(p.tier_level is not None for p in peers) else int(profile.tier)
        rec_tier = HardwareTier(max(int(profile.tier), max_peer_tier))
        mode = "smart_mesh"
        mode_label = "Smart Mesh (Multi-Specialist)"
        avg_lat = round(sum(p.latency_ms for p in peers) / len(peers), 1)
        headline = f"Smart Mesh active ({len(peers)} online peer, {avg_lat} ms) — 0s Warm-Model Routing"
        rationale = (
            f"Combined mesh memory ~{combined_mem_gb:.0f} GB. With {avg_lat} ms network latency (Tailscale / Wi-Fi), "
            "Smart Mesh specialist routing is much faster than token-by-token RPC splitting: heavy Coder/Reasoner steps "
            "automatically offload to your strongest GPU node with zero swap overhead."
        )
    else:
        rec_tier = profile.tier
        mode = "single_node"
        mode_label = "Single-Node Auto-Tuned"
        if profile.tier == HardwareTier.TIER_3_CLUSTER:
            headline = f"Workstation / Cluster Ready ({local_mem_gb:.0f} GB) — {rec_tier.label}"
            rationale = "Your machine natively fits 70B+ cluster specialists in memory with high-context KV cache."
        elif profile.tier == HardwareTier.TIER_2_PROSUMER:
            gpu_name = profile.primary_gpu.name if profile.primary_gpu else "Unified Memory"
            headline = f"Optimal Single-Node: {gpu_name} ({local_mem_gb:.0f} GB) → {rec_tier.label}"
            rationale = (
                "Qwen 3.8 27B (Coder/Reasoner/Vision) and Gemma 4 26B-A4B MoE fit 100% in VRAM for peak speed. "
                "Add a second wired LAN PC via RPC Pooling if you want to unlock Tier 3 (70B+)."
            )
        else:
            headline = f"Single-Node ({local_mem_gb:.0f} GB) → {rec_tier.label}"
            rationale = (
                "Auto-tuned for fast local responses on this device. Connect a stronger GPU desktop via "
                "Scan LAN / Tailscale to offload heavy coding and reasoning to 27B+ models."
            )

    rec_models: list[str] = []
    if registry is not None:
        # Build a synthetic profile at rec_tier with combined memory to list recommended lineup
        synth = profile.model_copy(
            update={
                "tier": rec_tier,
                "safe_memory_budget_gb": max(profile.safe_memory_budget_gb, combined_mem_gb if mode != "single_node" else local_mem_gb),
            }
        )
        lineup = registry.recommend_for_profile(synth)
        for role in (SpecialistRole.CODER, SpecialistRole.REASONER, SpecialistRole.WRITER):
            if role in lineup:
                m = lineup[role]
                rec_models.append(f"{role.value}: {m.name} ({m.quantization})")

    return MeshRecommendation(
        mode=mode,
        mode_label=mode_label,
        recommended_tier=int(rec_tier),
        recommended_tier_label=rec_tier.label,
        local_memory_gb=local_mem_gb,
        combined_memory_gb=combined_mem_gb,
        online_peer_count=len(peers),
        lan_peer_count=len(lan_peers),
        rpc_workers_active=len(workers),
        rpc_supported=rpc_supported,
        headline=headline,
        rationale=rationale,
        suggested_command=suggested_cmd,
        recommended_models=rec_models,
    )
