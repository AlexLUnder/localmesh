"""Shared test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """Never read the developer's real ~/.localmesh (paired peers, token, models, catalog override).

    Without this, a test app built without an explicit db_path loaded the real mesh_state.json and
    delegated requests to a real paired machine, hanging the suite whenever that peer was busy.
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for var in ("LOCALMESH_MODELS_YAML", "LOCALMESH_TOKEN", "OLLAMA_MODELS", "LOCALMESH_MTP"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture()
def fixed_hardware(monkeypatch):
    """A fixed machine (16 GB x86 Linux, no GPU) for tests whose budgets would otherwise depend on the CI runner
    (macOS runners have 7 GB, so a Tier 1 budget there is smaller than on Linux)."""
    from localmesh.hardware.profiler import HardwareProfiler

    def _detect(cls=None, override_tier=None):
        return HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                         ram_total_gb=16.0, ram_available_gb=12.0, gpus=[], override_tier=override_tier)

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_detect))
