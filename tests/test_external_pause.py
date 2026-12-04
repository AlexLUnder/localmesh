"""--external-pause: wait for an external server stopped on purpose (FLUX GPU turn) instead of falling back."""

from __future__ import annotations

import socket
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime import external as external_mod
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.external import ExternalServer, parse_external_specs, paused_server_for_role
from localmesh.runtime.pool import ModelPoolManager

from test_external_server import _FakeLlama  # tests/ is on sys.path (rootdir conftest)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve_later(port: int, delay_s: float) -> list:
    holder: list = []

    def run() -> None:
        time.sleep(delay_s)
        srv = ThreadingHTTPServer(("127.0.0.1", port), _FakeLlama)
        holder.append(srv)
        srv.serve_forever()

    threading.Thread(target=run, daemon=True).start()
    return holder


def test_marker_makes_a_down_server_paused_and_wait_returns_when_it_is_back(tmp_path: Path) -> None:
    port = _free_port()
    marker = tmp_path / "turno-flux.txt"
    srv = ExternalServer(f"http://127.0.0.1:{port}", pause_file=marker)
    assert not srv.paused()  # down and no marker: a crash, fall back at once
    marker.write_text("x")
    assert srv.paused()
    holder = _serve_later(port, 0.6)
    try:
        t0 = time.monotonic()
        assert srv.wait_until_ready(10, poll_s=0.1) is True
        assert time.monotonic() - t0 < 5
        assert srv.healthy() and not srv.paused()
    finally:
        if holder:
            holder[0].shutdown()
            holder[0].server_close()


def test_wait_gives_up_when_the_marker_goes_and_nothing_comes_up(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(external_mod, "_DOWN_GRACE_S", 0.2)
    marker = tmp_path / "m"
    marker.write_text("x")
    srv = ExternalServer(f"http://127.0.0.1:{_free_port()}", pause_file=marker)
    threading.Timer(0.2, marker.unlink).start()
    assert srv.wait_until_ready(10, poll_s=0.05) is False


def test_wait_stops_on_cancel_and_on_timeout(tmp_path: Path) -> None:
    marker = tmp_path / "m"
    marker.write_text("x")
    srv = ExternalServer(f"http://127.0.0.1:{_free_port()}", pause_file=marker)
    ev = threading.Event()
    threading.Timer(0.2, ev.set).start()
    t0 = time.monotonic()
    assert srv.wait_until_ready(30, ev, poll_s=0.05) is False
    assert time.monotonic() - t0 < 5
    assert srv.wait_until_ready(0.3, poll_s=0.05) is False


def test_paused_server_for_role_maps_qwen4_roles(tmp_path: Path) -> None:
    reg = ModelRegistry.load_default()
    marker = tmp_path / "m"
    marker.write_text("x")
    ext = parse_external_specs([f"qwen4-35b-a3b=http://127.0.0.1:{_free_port()}"], reg, pause_file=marker)
    found = paused_server_for_role(SpecialistRole.CODER, reg, ext)
    assert found is not None and found[1].id == "qwen4-35b-a3b-coder"
    assert paused_server_for_role(SpecialistRole.ROUTER, reg, ext) is None
    marker.unlink()
    assert paused_server_for_role(SpecialistRole.CODER, reg, ext) is None


def test_pipeline_waits_before_choosing_the_model_and_shows_it() -> None:
    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)
    order: list[str] = []
    backend = MockBackend()
    real = backend.generate

    def spy(model, *a, **kw):
        order.append("generate")
        return real(model, *a, **kw)

    backend.generate = spy  # type: ignore[method-assign]

    def waiter(role, cancel_event, notify):
        order.append(f"wait:{role.value}")
        notify("qwen4-35b-a3b-coder · waiting for the GPU to be free")

    labels: list[str] = []
    pipe = CollaborationPipeline(ModelRegistry.load_default(), prof, ModelPoolManager(backend, prof), external_waiter=waiter)
    pipe.run("scrivi una funzione python che somma due numeri", explicit_roles=[SpecialistRole.CODER],
             on_step_start=lambda i, n, r, m: labels.append(m))
    assert order[:2] == ["wait:coder", "generate"]
    assert labels[0].endswith("waiting for the GPU to be free") and "waiting" not in labels[-1]


def test_cancel_during_the_wait_stops_the_run() -> None:
    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)
    backend = MockBackend()
    calls: list[str] = []
    backend.generate = lambda *a, **k: calls.append("gen")  # type: ignore[method-assign]
    ev = threading.Event()

    def waiter(role, cancel_event, notify):
        cancel_event.set()  # user pressed Stop while waiting

    pipe = CollaborationPipeline(ModelRegistry.load_default(), prof, ModelPoolManager(backend, prof), external_waiter=waiter)
    try:
        pipe.run("ciao", explicit_roles=[SpecialistRole.CODER], cancel_event=ev)
    except Exception:
        pass
    assert calls == []
