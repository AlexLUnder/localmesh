"""Canonical machines must get the lineup their tier advertises (README / models.yaml)."""

from __future__ import annotations

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler, HardwareTier
from localmesh.registry.catalog import ModelRegistry, SpecialistRole

REGISTRY = ModelRegistry.load_default()


def _nv(total: float, free: float) -> GPUInfo:
    return GPUInfo(name="NVIDIA GeForce", vendor="nvidia", vram_total_gb=total, vram_free_gb=free)


def _profile(*, os_name="linux", arch="x86_64", ram=32.0, avail=24.0, gpus=None):
    return HardwareProfiler.classify(
        os_name=os_name,
        cpu_arch=arch,
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=ram,
        ram_available_gb=avail,
        gpus=gpus or [],
    )


def _coder(profile):
    return REGISTRY.select_best_model(SpecialistRole.CODER, profile)


@pytest.mark.parametrize(
    "label, kwargs, tier, coder_params_min",
    [
        ("8 GB card (RTX 4060)", {"gpus": [_nv(8.0, 7.5)]}, HardwareTier.TIER_1_CONSUMER, 9.0),
        ("12 GB card", {"gpus": [_nv(12.0, 11.3)]}, HardwareTier.TIER_2_PROSUMER, 9.0),
        ("24 GB card (RTX 4090)", {"gpus": [_nv(24.0, 23.2)]}, HardwareTier.TIER_2_PROSUMER, 27.0),
        ("48 GB card", {"gpus": [_nv(48.0, 47.0)]}, HardwareTier.TIER_3_CLUSTER, 70.0),
        ("2x 24 GB cards", {"gpus": [_nv(24.0, 23.2), _nv(24.0, 23.2)]}, HardwareTier.TIER_3_CLUSTER, 70.0),
        ("Mac 16 GB", {"os_name": "Darwin", "arch": "arm64", "ram": 16.0, "avail": 9.0}, HardwareTier.TIER_1_CONSUMER, 9.0),
        ("Mac 64 GB", {"os_name": "Darwin", "arch": "arm64", "ram": 64.0, "avail": 40.0}, HardwareTier.TIER_3_CLUSTER, 70.0),
    ],
)
def test_canonical_machine_gets_its_tier_lineup(label, kwargs, tier, coder_params_min):
    profile = _profile(**kwargs)
    assert profile.tier == tier, label
    coder = _coder(profile)
    assert coder.params_b >= coder_params_min, f"{label}: got {coder.id} with budget {profile.safe_memory_budget_gb} GB"
    assert coder.estimated_memory_gb(profile.use_gpu) <= profile.safe_memory_budget_gb


def test_busy_gpu_falls_back_to_smaller_model():
    profile = _profile(gpus=[_nv(8.0, 5.0)])  # desktop/game holding 3 GB
    assert _coder(profile).estimated_memory_gb(True) <= profile.safe_memory_budget_gb
