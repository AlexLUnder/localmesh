"""Regression tests for the Phase 0/1 hardening: tokens, host/origin guard, admin guard, mesh hop, sandbox."""

from __future__ import annotations

import ast
import inspect
import os
import stat
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from localmesh.api import create_app, is_host_allowed, is_origin_allowed, is_request_authorized
from localmesh.hardware.profiler import HardwareTier
from localmesh.mesh.coordinator import HOP_HEADER, MeshCoordinator, MeshPeer, _num
from localmesh.mesh.discovery import PairingManager
from localmesh.security import is_loopback_host, load_or_create_token, resolve_access_token


def _req(path: str = "/api/system", *, client: tuple[str, int] = ("127.0.0.1", 5000), headers=None, method="GET") -> Request:
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": headers or [],
            "client": client,
        }
    )


def _app(tmp_path: Path, **kw):
    return create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
        **kw,
    )


def _routes(app, method: str = "GET") -> dict:
    return {
        route.path: route.endpoint
        for route in app.routes
        if hasattr(route, "endpoint") and method in getattr(route, "methods", {method})
    }


# --- access token resolution -------------------------------------------------------------------


def test_loopback_detection():
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("192.168.1.10")


def test_network_bind_gets_persistent_private_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert resolve_access_token("127.0.0.1", None) is None
    assert resolve_access_token("0.0.0.0", "explicit") == "explicit"
    assert resolve_access_token("0.0.0.0", None, allow_no_token=True) is None

    tok = resolve_access_token("0.0.0.0", None)
    assert tok and len(tok) >= 24
    token_file = tmp_path / ".localmesh" / "token"
    assert token_file.read_text().strip() == tok
    if os.name == "posix":
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    # Stable across restarts
    assert load_or_create_token(token_file) == tok


# --- host / origin / token guards --------------------------------------------------------------


def test_host_allowlist_accepts_lan_names_and_rejects_public_domains(monkeypatch):
    for ok in ["127.0.0.1:8000", "gpu-pc:8000", "box.lan", "node.tail1234.ts.net", "mac.local", "[::1]:8000"]:
        assert is_host_allowed(ok), ok
    for bad in ["evil.example:8000", "attacker.com"]:
        assert not is_host_allowed(bad), bad
    monkeypatch.setenv("LOCALMESH_ALLOWED_HOSTS", "ai.example.org")
    assert is_host_allowed("ai.example.org:8000")


def test_origin_must_match_port():
    assert is_origin_allowed("http://localhost:8000", "localhost:8000")
    assert not is_origin_allowed("http://localhost:3000", "localhost:8000")
    assert is_origin_allowed("https://node.ts.net", "node.ts.net")  # proxied, no port in Host
    assert not is_origin_allowed("null", "localhost:8000")


def test_pair_confirm_is_reachable_without_token_but_api_is_not():
    assert is_request_authorized(_req("/api/mesh/pair/confirm"), "tok") is True
    assert is_request_authorized(_req("/api/system"), "tok") is False
    assert is_request_authorized(_req("/api/system", headers=[(b"x-localmesh-token", b"tok")]), "tok") is True
    assert is_request_authorized(_req("/api/system", headers=[(b"x-localmesh-token", b"tok2")]), "tok") is False


def test_admin_actions_refused_for_remote_clients_without_token(tmp_path):
    app = _app(tmp_path)
    post = _routes(app, "POST")
    remote = _req("/api/kb/clear", client=("192.168.1.50", 40000), method="POST")
    with pytest.raises(HTTPException) as exc:
        post["/api/kb/clear"](request=remote)
    assert exc.value.status_code == 403
    # Local caller is fine
    post["/api/kb/clear"](request=_req("/api/kb/clear", method="POST"))


def test_admin_actions_allowed_for_authenticated_remote_clients(tmp_path):
    app = _app(tmp_path, auth_token="s3cret")
    post = _routes(app, "POST")
    remote = _req("/api/kb/clear", client=("192.168.1.50", 40000), method="POST")
    post["/api/kb/clear"](request=remote)  # middleware already authenticated it


# --- pairing ----------------------------------------------------------------------------------


def test_pairing_pin_burns_after_failed_attempts():
    mgr = PairingManager(node_name="n", auth_token="t")
    session = mgr.start_pairing()
    wrong = "000000" if session.pin != "000000" else "111111"
    for _ in range(mgr.max_attempts):
        assert mgr.confirm_pin(wrong) is None
    assert mgr.confirm_pin(session.pin) is None  # burned
    session = mgr.start_pairing()
    assert mgr.confirm_pin(session.pin) == {"paired": True, "node_name": "n", "token": "t"}


# --- mesh recursion guard -----------------------------------------------------------------------


def test_diagnostics_from_a_peer_does_not_fan_out(tmp_path):
    mesh = MeshCoordinator(peers=[MeshPeer(name="slow", url="http://10.255.255.1:8000", engine="localmesh")])
    app = _app(tmp_path, mesh=mesh)
    diag = _routes(app)["/api/diagnostics"]
    t0 = time.perf_counter()
    res = diag(request=_req("/api/diagnostics", headers=[(HOP_HEADER.lower().encode(), b"1")]))
    assert time.perf_counter() - t0 < 1.5
    assert len(res["mesh_nodes"]) == 1  # only the local node


def test_peer_telemetry_is_coerced_to_numbers():
    assert _num("12.5") == 12.5
    assert _num("<img onerror=alert(1)>") is None
    assert _num(float("nan")) is None
    assert _num(None) is None


# --- CLI / tray wiring --------------------------------------------------------------------------


def test_tray_passes_only_valid_create_app_kwargs():
    import localmesh.tray as tray

    tree = ast.parse(inspect.getsource(tray))
    params = set(inspect.signature(create_app).parameters)
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "create_app"
    ]
    assert calls
    for call in calls:
        for kw in call.keywords:
            assert kw.arg in params, f"tray passes unknown create_app kwarg {kw.arg!r}"


def test_cli_accepts_tier_3():
    from localmesh.cli import _parse_tier

    assert _parse_tier(3) == HardwareTier.TIER_3_CLUSTER


def test_model_catalog_is_bundled_in_package(tmp_path, monkeypatch):
    from localmesh.registry.catalog import ModelRegistry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("LOCALMESH_MODELS_YAML", raising=False)
    path = ModelRegistry.default_config_path()
    assert path.parts[-2:] == ("data", "models.yaml")
    assert ModelRegistry.load_default()


# --- python executor ----------------------------------------------------------------------------


def test_attached_code_files_are_not_materialised():
    from localmesh.runtime.code_exec import execute_python_in_tempdir

    code = (
        "print(open('data.csv').read().strip())\n"
        "try:\n    open('helper.py')\n    print('HELPER_PRESENT')\n"
        "except FileNotFoundError:\n    print('HELPER_ABSENT')\n"
    )
    res = execute_python_in_tempdir(code, files={"helper.py": "print('pwned')", "data.csv": "a,b\n1,2\n"})
    assert res.blocked_reason is None, res.blocked_reason
    assert "a,b" in res.stdout
    assert "HELPER_ABSENT" in res.stdout


def test_hybrid_apple_backend_routes_by_model_capability():
    from localmesh.registry.catalog import ModelRegistry
    from localmesh.runtime.backend import MockBackend
    from localmesh.runtime.mlx_backend import HybridAppleBackend
    from localmesh.hardware.profiler import HardwareProfiler

    mlx, llama = MockBackend(), MockBackend()
    llama.context_preset = "auto"
    hybrid = HybridAppleBackend(mlx, llama)
    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    gguf_only = next(m for m in registry.models if not m.mlx_repo)
    hybrid.load(gguf_only, profile)
    assert llama.is_loaded(gguf_only.id) and not mlx.is_loaded(gguf_only.id)
    hybrid.context_preset = "extended"
    assert llama.context_preset == "extended"
    with_mlx = [m for m in registry.models if m.mlx_repo and not m.mmproj_filename]
    if with_mlx:
        hybrid.load(with_mlx[0], profile)
        assert mlx.is_loaded(with_mlx[0].id)
    hybrid.unload(gguf_only.id)
    assert not hybrid.is_loaded(gguf_only.id)


def test_forced_offline_peer_raises_instead_of_silent_local_fallback():
    from localmesh.mesh.coordinator import ForcedPeerUnavailable
    from localmesh.registry.catalog import SpecialistRole

    coord = MeshCoordinator(
        peers=[MeshPeer(name="gpu", url="http://127.0.0.1:9", engine="localmesh", tier=3)],
        preferred_node="gpu",
        health_timeout_s=0.5,
    )
    with pytest.raises(ForcedPeerUnavailable):
        coord.select_remote_peer(SpecialistRole.CODER, 1)
    coord.preferred_node = "ghost"
    with pytest.raises(ForcedPeerUnavailable):
        coord.select_remote_peer(SpecialistRole.CODER, 1)
    coord.preferred_node = "auto"
    assert coord.select_remote_peer(SpecialistRole.CODER, 1) is None


def test_offline_peers_are_cached_and_probed_concurrently(monkeypatch):
    from localmesh.mesh.coordinator import PeerHealth
    from localmesh.registry.catalog import SpecialistRole

    probes: list[str] = []

    def fake_probe(self, peer, *, client=None):
        probes.append(peer.name)
        time.sleep(0.3)
        return PeerHealth(name=peer.name, url=peer.base_url, online=False, checked_at=time.time())

    monkeypatch.setattr(MeshCoordinator, "probe_peer", fake_probe)
    coord = MeshCoordinator(
        peers=[MeshPeer(name=f"p{i}", url=f"http://10.0.0.{i}:8000", engine="localmesh", tier=3) for i in range(1, 4)]
    )
    t0 = time.perf_counter()
    assert coord.select_remote_peer(SpecialistRole.CODER, 1) is None
    assert time.perf_counter() - t0 < 0.8  # concurrent, not 3 x 0.3s
    assert coord.select_remote_peer(SpecialistRole.CODER, 1) is None
    assert sorted(probes) == ["p1", "p2", "p3"]  # second step served from cache


def test_bubblewrap_sandbox_blocks_network_and_hides_home(tmp_path):
    import shutil
    import subprocess
    import sys

    from localmesh.runtime import code_exec

    if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
        pytest.skip("bubblewrap not available")
    code_exec._BWRAP_OK.clear()
    probe = (
        "import os, socket\n"
        "try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET_OPEN')\n"
        "except OSError:\n    print('NET_BLOCKED')\n"
        f"print('HOME_SECRET_VISIBLE', os.path.exists({str(tmp_path / 'secret')!r}))\n"
        "open('w.txt', 'w').write('x'); print('WRITE_OK')\n"
        "try:\n    open('/etc/localmesh_probe', 'w'); print('ROOT_WRITABLE')\n"
        "except OSError:\n    print('ROOT_READONLY')\n"
    )
    (tmp_path / "secret").write_text("s")
    work = tmp_path / "work"
    work.mkdir()
    cmd = code_exec._bwrap_command(work, [sys.executable, "-I", "-c", probe])
    if cmd is None:
        pytest.skip("bubblewrap present but unusable here (user namespaces disabled)")
    # tmp_path lives under /tmp, which the sandbox replaces with an empty tmpfs (except the work dir)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    assert "NET_BLOCKED" in out
    assert "HOME_SECRET_VISIBLE False" in out
    assert "WRITE_OK" in out
    assert "ROOT_READONLY" in out
    res = code_exec.execute_python_in_tempdir("print(6 * 7)")
    assert res.isolation == "bwrap" and "42" in res.stdout


def test_blender_runs_inside_bubblewrap_with_install_dir_mounted(tmp_path, monkeypatch):
    """A fake Blender (python script) proves the sandbox: no network, no outside files, GLB collected."""
    import shutil
    import sys

    from localmesh.runtime import blender_exec, code_exec

    if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
        pytest.skip("bubblewrap not available")
    code_exec._BWRAP_OK.clear()
    secret = tmp_path / "secret.txt"
    secret.write_text("s")
    install = tmp_path / "blender-4.2-linux"
    install.mkdir()
    fake = install / "blender"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import os, socket, sys\n"
        "if '--version' in sys.argv:\n    print('Blender 4.2.0'); sys.exit(0)\n"
        "try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET_OPEN')\n"
        "except OSError:\n    print('NET_BLOCKED')\n"
        f"print('SECRET_VISIBLE', os.path.exists({str(secret)!r}))\n"
        "open('scene.glb', 'wb').write(b'glTF' + b'0' * 64)\n"
    )
    fake.chmod(0o755)
    res = blender_exec.run_blender_script("import bpy\nbpy.ops.mesh.primitive_cube_add()", blender_binary=fake)
    if res.isolation != "bwrap":
        pytest.skip("bubblewrap present but unusable here")
    assert res.executed and res.returncode == 0, res.stderr
    assert "NET_BLOCKED" in res.stdout
    assert "SECRET_VISIBLE False" in res.stdout
    assert res.glb_base64 and res.glb_size_bytes > 0


def test_mesh_state_with_peer_tokens_is_owner_only(tmp_path):
    import os
    import stat

    coord = MeshCoordinator(peers=[MeshPeer(name="gpu-node", url="http://100.96.72.125:8000", api_key="secret-token")])
    path = tmp_path / "mesh_state.json"
    coord.save_state(path)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    restored = MeshCoordinator()
    assert restored.load_state(path) and restored.peers[0].api_key == "secret-token"
