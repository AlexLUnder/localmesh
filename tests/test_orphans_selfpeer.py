"""Orphaned llama-server cleanup, self-peer rejection, and downloaded-model preference."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler, HardwareTier
from localmesh.mesh.coordinator import is_self_url
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import terminate_orphan_servers


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="builds a tiny native fake llama-server")
def test_orphan_llama_server_is_killed_but_owned_one_is_kept(tmp_path):
    psutil = pytest.importorskip("psutil")
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("no C compiler to build a fake llama-server binary")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    src = tmp_path / "fake.c"
    src.write_text("#include <unistd.h>\n#include <stdlib.h>\nint main(int c, char **v){ sleep(c > 1 ? atoi(v[1]) : 60); return 0; }\n")
    fake = bin_dir / "llama-server"
    subprocess.run([cc, "-o", str(fake), str(src)], check=True)

    owned = subprocess.Popen([str(fake), "60"])  # parent = this test process (alive)
    # orphan: started by an intermediate process that exits immediately -> reparented to init/systemd
    subprocess.run(
        [sys.executable, "-c", f"import subprocess; subprocess.Popen([{str(fake)!r}, '61'], start_new_session=True)"],
        check=True,
    )
    time.sleep(0.5)
    orphan = next(
        p for p in psutil.process_iter(["exe", "cmdline"])
        if (p.info.get("exe") or "") == str(fake) and (p.info.get("cmdline") or [])[-1:] == ["61"]
    )
    killed = terminate_orphan_servers(bin_dir)
    try:
        assert orphan.pid in killed
        assert owned.pid not in killed and owned.poll() is None
    finally:
        owned.kill()
        owned.wait()
        try:
            orphan.kill()
        except Exception:
            pass


def test_self_url_detection():
    mine = {"127.0.0.1", "192.168.178.23", "100.96.72.125"}
    assert is_self_url("http://192.168.178.23:8000", 8000, addresses=mine)
    assert is_self_url("http://100.96.72.125:8000", 8000, addresses=mine)
    assert is_self_url("https://100.96.72.125", 8000, addresses=mine)  # tailscale serve in front of us
    assert not is_self_url("http://192.168.178.23:8800", 8000, addresses=mine)  # another service on this box
    assert not is_self_url("http://192.168.178.126:8800", 8000, addresses=mine)  # another machine


def test_api_rejects_adding_this_node_as_peer(tmp_path):
    from fastapi import HTTPException

    from localmesh.api import AddMeshPeerRequest, create_app

    app = create_app(mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT, models_dir=tmp_path, bin_dir=tmp_path, db_path=tmp_path / "s.db", advertise_port=8765)
    add = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/mesh/peers" and "POST" in r.methods)
    with pytest.raises(HTTPException) as exc:
        add(AddMeshPeerRequest(name="me", url="http://127.0.0.1:8765"))
    assert exc.value.status_code == 400


def test_running_prefers_downloaded_model_over_missing_ideal():
    registry = ModelRegistry.load_default()
    # 24 GB GPU but only ~6.5 GB free (another app holds VRAM): ideal coder is a 4B that is NOT downloaded
    profile = HardwareProfiler.classify(
        os_name="windows", cpu_arch="AMD64", cpu_cores_physical=8, cpu_cores_logical=16,
        ram_total_gb=32.0, ram_available_gb=20.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=6.57)],
    )
    ideal = registry.select_best_model(SpecialistRole.CODER, profile)
    downloaded = {m.filename for m in registry.models if m.params_b >= 27 and m.role == SpecialistRole.CODER}
    registry.availability = lambda m: m.filename in downloaded
    chosen = registry.select_best_model(SpecialistRole.CODER, profile, prefer_available=True)
    assert ideal.filename not in downloaded
    assert chosen.filename in downloaded  # uses what is on disk instead of failing "GGUF not found"
    # the recommended lineup still shows the ideal model (so the UI keeps suggesting the download)
    assert registry.select_best_model(SpecialistRole.CODER, profile).id == ideal.id
