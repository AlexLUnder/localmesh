"""Probes of services on this machine give up on the connection quickly (Windows retries a refused localhost
connection for ~2 s, which made /health take ~3 s on omen whenever a local service was off)."""

from __future__ import annotations

import httpx

from localmesh.runtime import external, gpu_governor, gpu_status
from localmesh.runtime.probe import LOOPBACK_CONNECT_S, probe_timeout


def test_loopback_probes_have_a_short_connect_timeout() -> None:
    for url in ("http://127.0.0.1:11460", "http://localhost:11435/api/ps", "http://[::1]:8000/health"):
        t = probe_timeout(url, 2.0)
        assert t.connect == LOOPBACK_CONNECT_S and t.read == 2.0
    remote = probe_timeout("http://100.96.72.125:11436/health", 2.0)
    assert remote.connect == 2.0  # another machine: the network may need the whole time
    assert probe_timeout("not a url", 1.5).connect == 1.5


def test_status_probes_use_it(monkeypatch) -> None:
    seen: list[tuple[str, object]] = []

    def fake_get(url, **kw):
        seen.append((url, kw.get("timeout")))
        raise httpx.ConnectTimeout("refused slowly")

    monkeypatch.setattr(httpx, "get", fake_get)
    assert external.ExternalServer("http://127.0.0.1:11460").healthy() is False
    assert gpu_status.GpuNeighbor("flux", "http://127.0.0.1:11436/health").status()["reachable"] is False
    assert gpu_governor.OllamaJanitor(["http://127.0.0.1:11435"]).loaded() == []
    assert len(seen) == 3
    for _url, timeout in seen:
        assert isinstance(timeout, httpx.Timeout) and timeout.connect == LOOPBACK_CONNECT_S


def test_a_down_server_is_asked_again_less_often(monkeypatch) -> None:
    calls: list[str] = []

    def refused(url, **kw):
        calls.append(url)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refused)
    clock = [1000.0]
    monkeypatch.setattr(external.time, "monotonic", lambda: clock[0])
    srv = external.ExternalServer("http://127.0.0.1:11460")
    assert srv.healthy() is False and len(calls) == 1
    clock[0] += 10  # past the 5 s of a healthy server, within the 30 s of a down one
    assert srv.healthy() is False and len(calls) == 1
    assert srv.healthy(fresh=True) is False and len(calls) == 2  # waits still ask at once
    clock[0] += 31
    srv.healthy()
    assert len(calls) == 3
