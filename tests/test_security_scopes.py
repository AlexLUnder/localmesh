"""Phase A hardening: default-deny auth, device token scopes, owner-only actions, peer tokens, sandbox, logs."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens


def _app(tmp_path: Path, **kw):
    return create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b",
                      auth_token="owner-secret", devices_path=tmp_path / "devices.json", **kw)


def test_every_non_public_route_needs_a_token(tmp_path: Path) -> None:
    c = TestClient(_app(tmp_path))
    for path in ("/", "/health", "/manifest.json", "/sw.js"):
        assert c.get(path).status_code == 200, path
    # /flux was reachable without a token; /docs and /openapi.json too
    assert c.get("/flux/health").status_code == 401
    assert c.post("/flux/generate", json={"prompt": "x"}).status_code == 401
    assert c.get("/openapi.json").status_code == 401
    assert c.get("/api/system", params={"token": "owner-secret"}).status_code == 401  # no query tokens on the API
    assert c.get("/api/system", headers={"Authorization": "Bearer owner-secret"}).status_code == 200


def test_device_scopes_and_owner_only_actions(tmp_path: Path) -> None:
    store = DeviceTokens(tmp_path / "devices.json")
    _, phone = store.add("Phone")  # full
    _, game = store.add("Game", "api")
    _, peer = store.add("peer box", "peer")
    c = TestClient(_app(tmp_path))
    h = lambda t: {"Authorization": f"Bearer {t}"}  # noqa: E731
    # a full device uses the app, but cannot do the owner's actions
    assert c.get("/api/system", headers=h(phone)).status_code == 200
    for method, path in (("post", "/api/mesh/pair/start"), ("post", "/api/app/update"), ("post", "/api/engine/update"),
                         ("get", "/api/devices"), ("delete", "/api/mesh/peers/x")):
        assert getattr(c, method)(path, headers=h(phone)).status_code == 403, path
    # an api device: only the model APIs
    assert c.get("/v1/models", headers=h(game)).status_code == 200
    r = c.get("/api/system", headers=h(game))
    assert r.status_code == 403 and "scope 'api'" in r.json()["detail"]
    assert c.get("/flux/health", headers=h(game)).status_code != 401
    # a peer: status, diagnostics and the model APIs, nothing else
    assert c.get("/api/system", headers=h(peer)).status_code == 200
    assert c.get("/v1/models", headers=h(peer)).status_code == 200
    assert c.get("/api/sessions", headers=h(peer)).status_code == 403
    assert c.post("/api/mesh/peers", headers=h(peer), json={"name": "x", "url": "http://10.0.0.9:8000"}).status_code == 403
    # the owner pairs; the joining node gets a peer-scoped token, not the main one
    pin = c.post("/api/mesh/pair/start", headers=h("owner-secret")).json()["pin"]
    tok = c.post("/api/mesh/pair/confirm", json={"pin": pin, "name": "minipc"}).json()["token"]
    assert tok.startswith("lmd_") and tok != "owner-secret"
    joined = next(d for d in store.list() if d["name"].startswith("peer minipc"))
    assert joined["scope"] == "peer"
    assert c.get("/api/sessions", headers=h(tok)).status_code == 403


def test_blender_needs_its_own_opt_in(tmp_path: Path, monkeypatch) -> None:
    from localmesh import api as api_mod

    monkeypatch.setattr(api_mod, "find_blender_binary", lambda: Path("/usr/bin/blender"), raising=False)
    c = TestClient(_app(tmp_path))
    h = {"Authorization": "Bearer owner-secret", "X-LocalMesh-Hop": "1"}
    st = c.get("/api/tools/blender", headers=h).json()
    assert st["found"] is True and st["installed"] is False and st["allowed"] is False
    r = c.post("/api/tools/blender/run", headers=h, json={"code": "import bpy"})
    assert r.status_code in (403, 404)


def test_proxied_loopback_is_not_trusted_without_a_token(tmp_path: Path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b")
    c = TestClient(app)
    assert c.post("/api/bench/cancel").status_code != 403  # this machine, no proxy: allowed as before
    r = c.post("/api/bench/cancel", headers={"X-Forwarded-For": "100.64.0.9"})  # tailscale serve / nginx
    assert r.status_code == 403


def test_access_log_never_carries_a_token() -> None:
    from localmesh.security import _RedactTokens

    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4", "GET", "/?token=abc123&x=1", "1.1", 200), None)
    _RedactTokens().filter(rec)
    assert "abc123" not in rec.getMessage() and "token=***" in rec.getMessage()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bubblewrap is Linux-only")
def test_sandbox_hides_the_environment_and_the_session_bus(monkeypatch) -> None:
    import subprocess

    from localmesh.runtime.code_exec import _bwrap_command

    monkeypatch.setenv("LOCALMESH_TOKEN", "SECRET-IN-ENV")
    with tempfile.TemporaryDirectory() as d:
        cmd = _bwrap_command(Path(d), ["sh", "-c", "env; ls -A /run"], probe_argv=["sh", "-c", "true"])
        if cmd is None:
            pytest.skip("bubblewrap is not usable here")
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    assert "SECRET-IN-ENV" not in out and "dbus" not in out and "user" not in out.split()
    assert os.environ["LOCALMESH_TOKEN"] == "SECRET-IN-ENV"


def test_api_scope_reaches_the_ollama_endpoints(tmp_path: Path) -> None:
    store = DeviceTokens(tmp_path / "devices.json")
    _, app_tok = store.add("Bridge", "api")
    c = TestClient(_app(tmp_path))
    h = {"Authorization": f"Bearer {app_tok}"}
    assert c.get("/api/tags", headers=h).status_code == 200
    assert c.get("/api/version", headers=h).status_code == 200
    assert c.get("/api/sessions", headers=h).status_code == 403
    assert c.get("/api/tags").status_code == 401
