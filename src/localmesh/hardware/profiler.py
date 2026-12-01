"""Hardware detection and automatic tier classification for consumer devices."""

from __future__ import annotations

import platform
import subprocess
from enum import IntEnum
from typing import Optional

import psutil
from pydantic import BaseModel, Field


class HardwareTier(IntEnum):
    """Hardware capability tiers used to auto-select specialist models."""

    TIER_0_ULTRALIGHT = 0  # <= 8-10 GB RAM, CPU-only or tiny GPU
    TIER_1_CONSUMER = 1    # 16 GB RAM or 6-11 GB dedicated VRAM
    TIER_2_PROSUMER = 2    # >= 12 GB VRAM or >= 24 GB unified memory

    @property
    def label(self) -> str:
        labels = {
            HardwareTier.TIER_0_ULTRALIGHT: "Tier 0 — Ultra-Light (0.5B–3B)",
            HardwareTier.TIER_1_CONSUMER: "Tier 1 — Consumer Standard (3B–8B)",
            HardwareTier.TIER_2_PROSUMER: "Tier 2 — Prosumer (8B–14B+)",
        }
        return labels[self]


class GPUInfo(BaseModel):
    """Detected GPU summary."""

    name: str
    vendor: str = "unknown"
    vram_total_gb: float = Field(ge=0.0)
    vram_free_gb: float = Field(ge=0.0)


class HardwareProfile(BaseModel):
    """Snapshot of the local machine's compute and memory resources."""

    os_name: str
    cpu_arch: str
    cpu_cores_physical: int = Field(ge=1)
    cpu_cores_logical: int = Field(ge=1)
    ram_total_gb: float = Field(ge=0.0)
    ram_available_gb: float = Field(ge=0.0)
    gpus: list[GPUInfo] = Field(default_factory=list)
    tier: HardwareTier
    use_gpu: bool
    safe_memory_budget_gb: float = Field(ge=0.5)
    recommended_max_concurrent_models: int = Field(ge=1)

    @property
    def primary_gpu(self) -> Optional[GPUInfo]:
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda g: g.vram_total_gb)


class LiveGPUTelemetry(BaseModel):
    """Real-time GPU metrics from nvidia-smi."""

    name: str
    temp_c: Optional[float] = None
    util_pct: Optional[float] = None
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    power_w: Optional[float] = None


class LiveNodeTelemetry(BaseModel):
    """Real-time system telemetry snapshot for the Diagnostics card."""

    hostname: str
    cpu_pct: float
    ram_used_gb: float
    ram_total_gb: float
    ram_pct: float
    disk_free_gb: float
    gpus: list[LiveGPUTelemetry] = Field(default_factory=list)


class HardwareProfiler:
    """Detects local CPU, RAM, and GPU specs and computes safe execution budgets."""

    SAFETY_MARGIN_GPU = 0.82
    SAFETY_MARGIN_RAM = 0.70

    @classmethod
    def detect(cls, override_tier: Optional[HardwareTier] = None) -> HardwareProfile:
        """Inspect the current machine and return a classified HardwareProfile."""
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_available_gb = round(vm.available / (1024**3), 2)

        physical_cores = psutil.cpu_count(logical=False) or 1
        logical_cores = psutil.cpu_count(logical=True) or physical_cores
        gpus = cls._detect_nvidia_gpus()

        return cls.classify(
            os_name=platform.system(),
            cpu_arch=platform.machine() or "unknown",
            cpu_cores_physical=physical_cores,
            cpu_cores_logical=logical_cores,
            ram_total_gb=ram_total_gb,
            ram_available_gb=ram_available_gb,
            gpus=gpus,
            override_tier=override_tier,
        )

    @classmethod
    def classify(
        cls,
        *,
        os_name: str,
        cpu_arch: str,
        cpu_cores_physical: int,
        cpu_cores_logical: int,
        ram_total_gb: float,
        ram_available_gb: float,
        gpus: Optional[list[GPUInfo]] = None,
        override_tier: Optional[HardwareTier] = None,
    ) -> HardwareProfile:
        """Pure classification logic (easy to unit-test across virtual hardware profiles)."""
        detected_gpus = gpus or []
        best_gpu = max(detected_gpus, key=lambda g: g.vram_total_gb) if detected_gpus else None
        is_apple_silicon = os_name.lower() == "darwin" and cpu_arch.lower() in {"arm64", "aarch64"}

        # Determine GPU usage and tier
        use_gpu = False
        if best_gpu and best_gpu.vram_total_gb >= 4.0:
            use_gpu = True
        elif is_apple_silicon and ram_total_gb >= 8.0:
            use_gpu = True

        if override_tier is not None:
            tier = override_tier
        elif best_gpu and best_gpu.vram_total_gb >= 12.0:
            tier = HardwareTier.TIER_2_PROSUMER
        elif is_apple_silicon and ram_total_gb >= 24.0:
            tier = HardwareTier.TIER_2_PROSUMER
        elif (best_gpu and best_gpu.vram_total_gb >= 6.0) or ram_total_gb >= 14.0:
            tier = HardwareTier.TIER_1_CONSUMER
        else:
            tier = HardwareTier.TIER_0_ULTRALIGHT

        # Compute safe memory budget (leaving headroom for OS + KV cache)
        if best_gpu and use_gpu:
            # Prefer free VRAM if reported, otherwise fallback to total VRAM
            base_vram = best_gpu.vram_free_gb if best_gpu.vram_free_gb > 1.0 else best_gpu.vram_total_gb
            budget = round(max(1.5, base_vram * cls.SAFETY_MARGIN_GPU), 2)
        else:
            # For CPU / unified memory, bound by both available RAM and total RAM
            effective_ram = min(ram_available_gb, ram_total_gb * 0.85) if ram_available_gb > 0 else ram_total_gb * 0.6
            budget = round(max(1.5, effective_ram * cls.SAFETY_MARGIN_RAM), 2)

        # If user explicitly simulates a lower tier, cap budget accordingly for realistic testing
        if override_tier == HardwareTier.TIER_0_ULTRALIGHT:
            budget = min(budget, 4.0)
        elif override_tier == HardwareTier.TIER_1_CONSUMER:
            budget = min(budget, 8.0)

        max_concurrent = 2 if tier >= HardwareTier.TIER_2_PROSUMER and budget >= 12.0 else 1

        return HardwareProfile(
            os_name=os_name,
            cpu_arch=cpu_arch,
            cpu_cores_physical=max(1, cpu_cores_physical),
            cpu_cores_logical=max(1, cpu_cores_logical),
            ram_total_gb=ram_total_gb,
            ram_available_gb=ram_available_gb,
            gpus=detected_gpus,
            tier=tier,
            use_gpu=use_gpu,
            safe_memory_budget_gb=budget,
            recommended_max_concurrent_models=max_concurrent,
        )

    @staticmethod
    def _detect_nvidia_gpus() -> list[GPUInfo]:
        """Query nvidia-smi if available. Fails gracefully on non-NVIDIA machines."""
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []

            gpus: list[GPUInfo] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                name = parts[0]
                total_mb = float(parts[1])
                free_mb = float(parts[2])
                gpus.append(
                    GPUInfo(
                        name=name,
                        vendor="nvidia",
                        vram_total_gb=round(total_mb / 1024.0, 2),
                        vram_free_gb=round(free_mb / 1024.0, 2),
                    )
                )
            return gpus
        except (FileNotFoundError, subprocess.SubprocessError, ValueError):
            return []

    @classmethod
    def live_telemetry(cls) -> LiveNodeTelemetry:
        """Collect lightweight real-time CPU, RAM, disk, and GPU metrics."""
        vm = psutil.virtual_memory()
        ram_total = round(vm.total / (1024**3), 2)
        ram_used = round((vm.total - vm.available) / (1024**3), 2)
        cpu_pct = round(psutil.cpu_percent(interval=0.05), 1)
        try:
            disk = psutil.disk_usage(".")
            disk_free = round(disk.free / (1024**3), 1)
        except OSError:
            disk_free = 0.0

        gpus = cls._live_nvidia_telemetry()
        return LiveNodeTelemetry(
            hostname=platform.node() or "local-node",
            cpu_pct=cpu_pct,
            ram_used_gb=ram_used,
            ram_total_gb=ram_total,
            ram_pct=round(vm.percent, 1),
            disk_free_gb=disk_free,
            gpus=gpus,
        )

    @staticmethod
    def _live_nvidia_telemetry() -> list[LiveGPUTelemetry]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []

            def _opt_float(val: str) -> Optional[float]:
                try:
                    return round(float(val.strip()), 1)
                except ValueError:
                    return None

            out: list[LiveGPUTelemetry] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    continue
                used_mb = _opt_float(parts[3]) or 0.0
                total_mb = _opt_float(parts[4]) or 0.0
                out.append(
                    LiveGPUTelemetry(
                        name=parts[0],
                        temp_c=_opt_float(parts[1]),
                        util_pct=_opt_float(parts[2]),
                        vram_used_gb=round(used_mb / 1024.0, 2),
                        vram_total_gb=round(total_mb / 1024.0, 2),
                        power_w=_opt_float(parts[5]),
                    )
                )
            return out
        except (FileNotFoundError, subprocess.SubprocessError, ValueError):
            return []
