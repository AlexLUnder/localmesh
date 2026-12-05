"""Hardware detection and automatic tier classification for consumer devices."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import time
from enum import IntEnum
from typing import Optional

import psutil
from pydantic import BaseModel, Field


class HardwareTier(IntEnum):
    """Hardware capability tiers used to auto-select specialist models."""

    TIER_0_ULTRALIGHT = 0  # <= 8-10 GB RAM, CPU-only or tiny GPU
    TIER_1_CONSUMER = 1    # 16 GB RAM or 6-11 GB dedicated VRAM
    TIER_2_PROSUMER = 2    # 12-40 GB VRAM or 24-48 GB unified memory
    TIER_3_CLUSTER = 3     # >= 44 GB VRAM (multi-GPU / LAN RPC pool) or >= 64 GB unified memory

    @property
    def label(self) -> str:
        labels = {
            HardwareTier.TIER_0_ULTRALIGHT: "Tier 0 — Ultra-Light (0.5B–4B)",
            HardwareTier.TIER_1_CONSUMER: "Tier 1 — Consumer Standard (4B–9B)",
            HardwareTier.TIER_2_PROSUMER: "Tier 2 — Prosumer (26B–27B)",
            HardwareTier.TIER_3_CLUSTER: "Tier 3 — Cluster / Workstation (70B+)",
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


# Windows display adapters: the driver writes the real 64-bit VRAM size here (Win32_VideoController.AdapterRAM
# is a uint32 and saturates at 4 GB, so a 24 GB Radeon used to look like a 4 GB card).
_WIN_DISPLAY_CLASS_KEY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def parse_windows_adapter_vram(entries: list[dict]) -> dict[str, float]:
    """Map adapter description (lowercase) -> dedicated VRAM in GB from registry values.

    `entries` items: {"DriverDesc": str, "HardwareInformation.qwMemorySize": int | None,
    "HardwareInformation.MemorySize": int | bytes | None}. Pure function (unit-tested on any OS).
    """
    out: dict[str, float] = {}
    for e in entries:
        desc = str(e.get("DriverDesc") or "").strip()
        if not desc:
            continue
        size = e.get("HardwareInformation.qwMemorySize")
        if not isinstance(size, int) or size <= 0:
            legacy = e.get("HardwareInformation.MemorySize")
            if isinstance(legacy, (bytes, bytearray)) and legacy:
                size = int.from_bytes(bytes(legacy[:8]), "little")
            elif isinstance(legacy, int):
                size = legacy
            else:
                size = 0
        if size > 0:
            gb = round(size / (1024**3), 2)
            key = desc.lower()
            out[key] = max(out.get(key, 0.0), gb)
    return out


def _read_windows_adapter_registry() -> list[dict]:
    """Read display-adapter entries from the Windows registry (empty list elsewhere or on error)."""
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    entries: list[dict] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WIN_DISPLAY_CLASS_KEY) as cls:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(cls, idx)
                except OSError:
                    break
                idx += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(cls, sub) as k:
                        entry: dict = {}
                        for name in ("DriverDesc", "HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                entry[name] = winreg.QueryValueEx(k, name)[0]
                            except OSError:
                                pass
                        entries.append(entry)
                except OSError:
                    continue
    except OSError:
        return []
    return entries


# GPU clients that hold little VRAM (WDDM lists every desktop app; per-process memory is not reported there)
_DESKTOP_GPU_PATH_MARKERS = (
    "/windows/system32/",
    "/windows/systemapps/",
    "/windowsapps/",
    "/windows/explorer.exe",
    "edgewebview",
    "/microsoft/edge/",
    "microsoft shared/ink/",
    "nvidia app/cef/",
)
_HEAVY_GPU_NAMES = ("llama", "ollama", "python", "comfy", "flux", "strata", "lmstudio", "lm studio", "vllm", "koboldcpp")


class HardwareProfiler:
    """Detects local CPU, RAM, and GPU specs and computes safe execution budgets."""

    SAFETY_MARGIN_GPU = 0.82  # kept for backwards compatibility (no longer used for free-VRAM budgets)
    SAFETY_MARGIN_FREE_VRAM = 0.95
    SAFETY_MARGIN_RAM = 0.70

    @classmethod
    def detect(cls, override_tier: Optional[HardwareTier] = None) -> HardwareProfile:
        """Inspect the current machine and return a classified HardwareProfile."""
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_available_gb = round(vm.available / (1024**3), 2)

        physical_cores = psutil.cpu_count(logical=False) or 1
        logical_cores = psutil.cpu_count(logical=True) or physical_cores
        os_name = platform.system()
        gpus = cls._detect_nvidia_gpus()
        existing_names = {g.name.lower() for g in gpus}
        for other in cls._detect_non_nvidia_gpus(os_name):
            if other.name.lower() not in existing_names:
                gpus.append(other)

        return cls.classify(
            os_name=os_name,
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
        # llama.cpp splits layers across all GPUs of the same backend: treat them as one VRAM pool.
        if best_gpu is not None:
            same_vendor = [g for g in detected_gpus if g.vendor == best_gpu.vendor and g.vram_total_gb >= 4.0]
            if len(same_vendor) > 1:
                best_gpu = GPUInfo(
                    name=f"{len(same_vendor)}x {best_gpu.name}",
                    vendor=best_gpu.vendor,
                    vram_total_gb=round(sum(g.vram_total_gb for g in same_vendor), 2),
                    vram_free_gb=round(sum(g.vram_free_gb for g in same_vendor), 2),
                )
        is_apple_silicon = os_name.lower() == "darwin" and cpu_arch.lower() in {"arm64", "aarch64"}

        # Determine GPU usage and tier
        use_gpu = False
        if best_gpu and best_gpu.vram_total_gb >= 4.0:
            use_gpu = True
        elif is_apple_silicon and ram_total_gb >= 8.0:
            use_gpu = True

        if override_tier is not None:
            tier = override_tier
        elif best_gpu and best_gpu.vram_total_gb >= 44.0:
            tier = HardwareTier.TIER_3_CLUSTER
        elif is_apple_silicon and ram_total_gb >= 64.0:
            tier = HardwareTier.TIER_3_CLUSTER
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
            # Free VRAM already excludes the desktop/other apps, so only a small margin is needed
            # (model estimates already include KV cache). The old x0.82 kept 8 GB cards off the 9B tier.
            if best_gpu.vram_free_gb > 1.0:
                base_vram = best_gpu.vram_free_gb * cls.SAFETY_MARGIN_FREE_VRAM - 0.2
            else:
                base_vram = best_gpu.vram_total_gb - (0.8 + 0.04 * best_gpu.vram_total_gb)
            budget = round(max(1.5, base_vram), 2)
        elif is_apple_silicon and use_gpu:
            # Metal may wire ~75% of unified memory on >=36 GB Macs (~66% below); keep 1 GB for macOS,
            # and never plan far beyond what is currently reclaimable.
            frac = 0.75 if ram_total_gb >= 36.0 else 0.66
            metal_cap = ram_total_gb * frac - 1.0
            reclaimable = ram_available_gb * 0.95 + ram_total_gb * 0.15
            budget = round(max(1.5, min(metal_cap, reclaimable)), 2)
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

    @staticmethod
    def _detect_non_nvidia_gpus(os_name: str) -> list[GPUInfo]:
        """Detect AMD (Vulkan/ROCm) and Intel (Arc/Iris) GPUs on Windows and Linux."""
        system = os_name.lower()
        gpus: list[GPUInfo] = []
        if system == "windows":
            registry_vram = parse_windows_adapter_vram(_read_windows_adapter_registry())
            try:
                proc = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    raw = json.loads(proc.stdout.strip())
                    items = raw if isinstance(raw, list) else [raw]
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        name = str(item.get("Name") or "").strip()
                        lower = name.lower()
                        if not name or "nvidia" in lower or "microsoft basic" in lower:
                            continue
                        vendor = "amd" if ("amd" in lower or "radeon" in lower) else ("intel" if "intel" in lower else "unknown")
                        if vendor == "unknown":
                            continue
                        raw_ram = item.get("AdapterRAM") or 0
                        vram_gb = round(float(raw_ram) / (1024**3), 2) if raw_ram else 0.0
                        reg_match = registry_vram.get(lower)
                        if reg_match is None:
                            # WMI Name and registry DriverDesc normally match; tolerate small differences
                            reg_match = next((v for k, v in registry_vram.items() if k in lower or lower in k), None)
                        if reg_match:
                            # exact 64-bit value written by the driver
                            vram_gb = reg_match
                        elif vram_gb >= 3.9 and any(k in lower for k in ("rx ", "arc ", "pro ", "radeon")):
                            # last resort: AdapterRAM saturates at 4 GB on discrete 8+ GB GPUs
                            vram_gb = max(vram_gb, 8.0)
                        gpus.append(
                            GPUInfo(
                                name=name,
                                vendor=vendor,
                                vram_total_gb=vram_gb,
                                vram_free_gb=round(vram_gb * 0.85, 2),
                            )
                        )
            except (FileNotFoundError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
                return []
            return gpus

        if system == "linux":
            # Read AMD/Intel VRAM from sysfs when available
            drm_root = Path("/sys/class/drm")
            if drm_root.exists():
                for vram_file in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
                    try:
                        total_bytes = int(vram_file.read_text(encoding="utf-8").strip())
                        vram_gb = round(total_bytes / (1024**3), 2)
                        vendor_file = vram_file.parent / "vendor"
                        vendor_hex = vendor_file.read_text(encoding="utf-8").strip().lower() if vendor_file.exists() else ""
                        vendor = "amd" if vendor_hex == "0x1002" else ("intel" if vendor_hex == "0x8086" else "unknown")
                        if vendor != "unknown" and vram_gb > 0:
                            label = "AMD Radeon GPU (Vulkan)" if vendor == "amd" else "Intel GPU (Vulkan)"
                            gpus.append(
                                GPUInfo(
                                    name=label,
                                    vendor=vendor,
                                    vram_total_gb=vram_gb,
                                    vram_free_gb=round(vram_gb * 0.85, 2),
                                )
                            )
                    except (OSError, ValueError):
                        continue
            if gpus:
                return gpus
            try:
                proc = subprocess.run(["lspci"], capture_output=True, text=True, timeout=2, check=False)
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        lower = line.lower()
                        if not any(tag in lower for tag in ("vga compatible", "3d controller", "display controller")):
                            continue
                        if "nvidia" in lower:
                            continue
                        if "amd" in lower or "radeon" in lower:
                            gpus.append(GPUInfo(name=line.split(":", 2)[-1].strip(), vendor="amd", vram_total_gb=4.0, vram_free_gb=3.4))
                        elif "intel" in lower and ("arc" in lower or "iris" in lower):
                            gpus.append(GPUInfo(name=line.split(":", 2)[-1].strip(), vendor="intel", vram_total_gb=4.0, vram_free_gb=3.4))
            except (FileNotFoundError, subprocess.SubprocessError):
                return []
        return gpus

    @staticmethod
    def gpu_processes() -> list[dict]:
        """Processes holding NVIDIA GPU memory: [{pid, name, used_gb|None}] (Windows WDDM reports no per-process size)."""
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            return []
        if proc.returncode != 0:
            return []
        out: list[dict] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            try:
                used_gb: Optional[float] = round(float(parts[2]) / 1024.0, 2)
            except ValueError:
                used_gb = None
            path = parts[1].replace("\\", "/")
            if any(marker in path.lower() for marker in _DESKTOP_GPU_PATH_MARKERS):
                continue  # Windows shell / browsers / overlays: a few MB each, never the culprit
            out.append({"pid": pid, "name": Path(path).name or parts[1], "path": parts[1], "used_gb": used_gb})

        def _weight(p: dict) -> tuple:
            name = p["name"].lower()
            heavy = any(k in name for k in _HEAVY_GPU_NAMES)
            return (0 if heavy else 1, -(p["used_gb"] or 0.0))

        out.sort(key=_weight)
        return out

    @staticmethod
    def gpu_contention(profile: HardwareProfile) -> Optional[dict]:
        """How much dedicated VRAM other apps held when the budget was computed (None = GPU was mostly free).

        The model budget follows the VRAM free at startup, so an app such as Ollama holding 20 GB of a 24 GB
        card silently pushes LocalMesh down to small models; the UI shows this with a "detect again" action.
        """
        gpu = profile.primary_gpu
        if gpu is None or not profile.use_gpu or gpu.vendor != "nvidia" or gpu.vram_total_gb <= 0:
            return None
        used_by_others = round(max(0.0, gpu.vram_total_gb - gpu.vram_free_gb), 2)
        if used_by_others < max(3.0, 0.2 * gpu.vram_total_gb):
            return None
        return {
            "gpu": gpu.name,
            "total_gb": gpu.vram_total_gb,
            "free_gb": gpu.vram_free_gb,
            "used_by_others_gb": used_by_others,
            "budget_gb": profile.safe_memory_budget_gb,
        }

    _telemetry_cache: Optional[tuple[float, "LiveNodeTelemetry"]] = None

    @classmethod
    def live_telemetry(cls) -> LiveNodeTelemetry:
        """Real-time CPU, RAM, disk and GPU metrics, cached for 2 s: /health is polled by the UI and by every peer,
        and each uncached call spawned nvidia-smi."""
        cached = cls._telemetry_cache
        if cached is not None and time.monotonic() - cached[0] < 2.0:
            return cached[1]
        out = cls._live_telemetry_uncached()
        cls._telemetry_cache = (time.monotonic(), out)
        return out

    @classmethod
    def _live_telemetry_uncached(cls) -> LiveNodeTelemetry:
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
