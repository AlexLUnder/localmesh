"""Tailscale/LAN Multi-Node Mesh coordinator for offloading heavy specialists to stronger peers."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Optional

import httpx
import yaml
from pydantic import BaseModel, Field

from localmesh.orchestrator.handoff import HandoffPacket, StepResult
from localmesh.registry.catalog import SpecialistRole


class MeshPeer(BaseModel):
    """Remote LocalMesh node reachable over Tailscale or LAN."""

    name: str
    url: str
    tier: int = Field(default=1, ge=0, le=2)
    roles: list[SpecialistRole] = Field(
        default_factory=lambda: [SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER]
    )
    enabled: bool = True

    @property
    def base_url(self) -> str:
        return self.url.rstrip("/")


class MeshConfigFile(BaseModel):
    version: str = "1.0"
    peers: list[MeshPeer] = Field(default_factory=list)


class PeerHealth(BaseModel):
    """Health check result for a remote LocalMesh peer."""

    name: str
    url: str
    online: bool
    latency_ms: float = 0.0
    tier_label: str = ""
    tier_level: Optional[int] = None
    backend: str = ""
    error: Optional[str] = None


class MeshCoordinator:
    """Routes specialist steps to stronger online Tailscale/LAN peers with local fallback."""

    def __init__(
        self,
        peers: Optional[list[MeshPeer]] = None,
        *,
        health_timeout_s: float = 1.5,
        inference_timeout_s: float = 180.0,
    ) -> None:
        self.peers = [p for p in (peers or []) if p.enabled]
        self.health_timeout_s = health_timeout_s
        self.inference_timeout_s = inference_timeout_s

    @classmethod
    def from_file(cls, path: Path) -> MeshCoordinator:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = MeshConfigFile.model_validate(raw)
        return cls(peers=cfg.peers)

    @classmethod
    def from_peer_urls(cls, urls: list[str]) -> MeshCoordinator:
        peers = [
            MeshPeer(
                name=f"peer-{idx + 1}",
                url=url.strip(),
                tier=2,
            )
            for idx, url in enumerate(urls)
            if url.strip()
        ]
        return cls(peers=peers)

    def probe_peer(self, peer: MeshPeer, *, client: Optional[httpx.Client] = None) -> PeerHealth:
        owns = client is None
        http = client or httpx.Client(timeout=self.health_timeout_s)
        t0 = time.perf_counter()
        try:
            resp = http.get(f"{peer.base_url}/health")
            resp.raise_for_status()
            data = resp.json()
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            return PeerHealth(
                name=peer.name,
                url=peer.base_url,
                online=True,
                latency_ms=latency,
                tier_label=str(data.get("tier", "")),
                tier_level=data.get("tier_level"),
                backend=str(data.get("backend", "")),
            )
        except Exception as exc:
            return PeerHealth(
                name=peer.name,
                url=peer.base_url,
                online=False,
                error=str(exc),
            )
        finally:
            if owns:
                http.close()

    def probe_all(self, *, client: Optional[httpx.Client] = None) -> list[PeerHealth]:
        return [self.probe_peer(p, client=client) for p in self.peers]

    def select_remote_peer(
        self,
        role: SpecialistRole,
        local_tier: int,
        *,
        client: Optional[httpx.Client] = None,
    ) -> Optional[MeshPeer]:
        """Return the highest-tier online peer that supports `role` and outranks `local_tier`."""
        candidates = sorted(
            [p for p in self.peers if role in p.roles and p.tier > local_tier],
            key=lambda p: p.tier,
            reverse=True,
        )
        for peer in candidates:
            health = self.probe_peer(peer, client=client)
            if health.online:
                return peer
        return None

    def invoke_remote(
        self,
        peer: MeshPeer,
        role: SpecialistRole,
        prompt: str,
        *,
        max_tokens: int = 1024,
        client: Optional[httpx.Client] = None,
    ) -> StepResult:
        """Delegate a single specialist role to a remote LocalMesh peer via OpenAI API."""
        owns = client is None
        http = client or httpx.Client(timeout=self.inference_timeout_s)
        t0 = time.perf_counter()
        try:
            resp = http.post(
                f"{peer.base_url}/v1/chat/completions",
                json={
                    "model": f"role:{role.value}",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns:
                http.close()

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        telemetry = data.get("localmesh_telemetry", {})
        remote_steps = telemetry.get("steps") or []
        remote_tps = float(remote_steps[0].get("tokens_per_second", 0.0)) if remote_steps else 0.0
        remote_swap = float(telemetry.get("total_swap_time_ms", 0.0))

        return StepResult(
            role=role,
            model_id=f"{peer.name}/{role.value}",
            output=content,
            compressed_summary=HandoffPacket.compress_text(content),
            ttft_ms=round(total_ms * 0.2, 2),
            generation_time_ms=total_ms,
            swap_time_ms=remote_swap,
            tokens_per_second=remote_tps,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )
