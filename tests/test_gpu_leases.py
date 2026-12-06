"""Programs outside LocalMesh take the GPU through leases (HTTP and the gpu-mcp server)."""

from __future__ import annotations

import io
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from localmesh.api import _scope_allows, create_app
from localmesh.mcp.gpu_server import GpuMCPServer
from localmesh.runtime.gpu_governor import ExternalLeases, ExternalProgramTenant, GpuBusy, GpuGovernor

from test_gpu_governor import Clock, FakeTenant  # tests/ is on sys.path (rootdir conftest)


def make():
    log: list[str] = []
    clock = Clock()
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "flux": FakeTenant("flux", log),
               "external": ExternalProgramTenant()}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, idle_release_s=60, clock=clock,
                      log=lambda m: None, background=False)
    leases = ExternalLeases(gov, clock=clock, background=False)
    return gov, leases, tenants, log, clock


def test_a_lease_frees_the_card_and_expiry_gives_it_back() -> None:
    gov, leases, t, log, clock = make()
    lease = leases.acquire("lora training", ttl_s=100)
    assert gov.holder == "external" and log == ["release llm"]
    assert gov.status()["active"]["external"] == 1 and leases.status()[0]["program"] == "lora training"
    clock.t += 50
    leases.renew(lease["lease_id"], ttl_s=100)
    clock.t += 60
    leases.reap()
    assert leases.status()  # renewed: still held
    clock.t += 41
    leases.reap()
    assert leases.status() == [] and gov.active["external"] == 0
    clock.t += 61
    gov.tick()  # idle external turn: the chat model comes back
    assert gov.holder == "llm" and log[-1] == "prepare llm"


def test_one_program_at_a_time_and_a_chat_waits_for_the_lease() -> None:
    gov, leases, t, log, clock = make()
    first = leases.acquire("bench A")
    with pytest.raises(GpuBusy, match="bench A"):
        leases.acquire("bench B", wait_s=1)
    with pytest.raises(GpuBusy):
        gov.acquire("llm", timeout_s=0)  # a leased external holder is never interrupted
    assert leases.release(first["lease_id"]) and not leases.release(first["lease_id"])
    second = leases.acquire("bench B", wait_s=1)
    assert second["program"] == "bench B"


def test_lease_values_are_clamped() -> None:
    gov, leases, *_ = make()
    lease = leases.acquire("", ttl_s=10**9)
    assert lease["program"] == "external program" and lease["expires_in_s"] == ExternalLeases.MAX_TTL_S
    with pytest.raises(KeyError):
        leases.renew("nope")


def test_http_lease_routes_and_api_scope(tmp_path) -> None:
    gov, leases, *_ = make()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    r = client.post("/api/gpu/leases", json={"program": "strata test", "ttl_s": 30, "wait_s": 5})
    assert r.status_code == 200, r.text
    lid = r.json()["lease_id"]
    st = client.get("/api/gpu").json()
    assert st["holder"] == "external" and st["leases"][0]["program"] == "strata test"
    assert client.post(f"/api/gpu/leases/{lid}/renew", json={"ttl_s": 60}).json()["expires_in_s"] == 60
    assert client.post("/api/gpu/leases", json={"program": "other", "wait_s": 1}).status_code == 409
    assert client.delete(f"/api/gpu/leases/{lid}").json() == {"released": True}
    assert client.delete(f"/api/gpu/leases/{lid}").status_code == 404
    assert _scope_allows("api", "POST", "/api/gpu/leases") and _scope_allows("api", "GET", "/api/gpu")
    assert not _scope_allows("api", "POST", "/api/gpu/variant") and not _scope_allows("peer", "POST", "/api/gpu/leases")


def test_without_the_governor_leases_are_404(tmp_path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    assert client.post("/api/gpu/leases", json={"program": "x"}).status_code == 404


def test_gpu_mcp_server_tools_call_the_lease_api() -> None:
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, req.headers.get("authorization")))
        if req.url.path == "/api/gpu/leases":
            return httpx.Response(200, json={"lease_id": "abc123", "program": "x", "expires_in_s": 600, "held_s": 0})
        if req.url.path.endswith("/renew"):
            return httpx.Response(404, json={"detail": "Unknown or expired lease."})
        return httpx.Response(200, json={"governor": True, "holder": "llm"})

    client = httpx.Client(transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer tok"})
    srv = GpuMCPServer("http://node:8000", client=client)
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "gpu_acquire", "arguments": {"program": "x"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "gpu_renew", "arguments": {"lease_id": "abc123"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "gpu_release", "arguments": {"lease_id": "../x"}}},
    ]
    out = io.StringIO()
    srv.serve_stdio(stdin=io.StringIO("\n".join(json.dumps(m) for m in lines) + "\n"), stdout=out)
    resp = {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}
    assert set(resp) == {1, 2, 3, 4, 5}
    assert [t["name"] for t in resp[2]["result"]["tools"]] == ["gpu_status", "gpu_acquire", "gpu_renew", "gpu_release"]
    assert json.loads(resp[3]["result"]["content"][0]["text"])["lease_id"] == "abc123"
    assert resp[4]["result"]["isError"] and "expired" in resp[4]["result"]["content"][0]["text"]
    assert resp[5]["result"]["isError"]  # a lease id that is not alphanumeric never reaches the URL
    assert seen[0] == ("POST", "/api/gpu/leases", "Bearer tok") and len(seen) == 2


def test_a_waiting_lease_gets_the_card_when_the_holder_finishes() -> None:
    gov, leases, t, log, clock = make()
    gov.acquire("flux")  # an image is rendering
    got = {}
    th = threading.Thread(target=lambda: got.setdefault("lease", leases.acquire("train", wait_s=30)))
    th.start()
    th.join(0.3)
    assert "lease" not in got  # the render is never interrupted
    gov.release("flux")
    th.join(5)
    assert got["lease"]["program"] == "train" and gov.holder == "external"
