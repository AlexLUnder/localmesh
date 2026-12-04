"""Per-generation metrics: the pool logs every call, the API and CLI read them back."""

from __future__ import annotations

from pathlib import Path

import pytest

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager
from localmesh.storage.metrics import MetricsStore


def _profile():
    return HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)


def test_pool_records_success_and_failure(tmp_path: Path) -> None:
    store = MetricsStore(tmp_path / "metrics.db")
    backend = MockBackend()
    pool = ModelPoolManager(backend, _profile())
    pool.on_generation = store.record
    reg = ModelRegistry.load_default()
    coder = reg.select_best_model(SpecialistRole.CODER, _profile())
    pool.generate(coder, "sys", "write a function", max_tokens=64)
    pool.generate(coder, "sys", "write another", max_tokens=64)

    def boom(*a, **k):
        raise RuntimeError("llama-server HTTP 500")

    backend.generate = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        pool.generate(coder, "sys", "fail", max_tokens=64)

    data = store.summary(hours=1)
    assert data["generations"] == 3
    m = data["models"][0]
    assert (m["model_id"], m["source"], m["generations"], m["errors"]) == (coder.id, "local", 3, 1)
    assert m["tokens_per_second_median"] > 0 and m["completion_tokens"] > 0
    assert "HTTP 500" in data["problems"][-1]["error"]


def test_a_broken_metrics_hook_never_breaks_generation() -> None:
    pool = ModelPoolManager(MockBackend(), _profile())
    pool.on_generation = lambda **kw: 1 / 0
    coder = ModelRegistry.load_default().select_best_model(SpecialistRole.CODER, _profile())
    res, _ = pool.generate(coder, "sys", "hi", max_tokens=32)
    assert res.content


def test_api_metrics_endpoint_counts_a_run(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    app = api_mod.create_app(mock=True, db_path=tmp_path / "db.sqlite")
    client = TestClient(app)
    assert client.get("/api/metrics").json()["generations"] == 0
    r = client.post("/v1/chat/completions", json={"model": "localmesh", "messages": [{"role": "user", "content": "Scrivi una funzione Python"}]})
    assert r.status_code == 200
    data = client.get("/api/metrics?hours=1").json()
    assert data["available"] is True and data["generations"] >= 1
    assert all(m["errors"] == 0 for m in data["models"])
    assert (tmp_path / "metrics.db").exists()


def test_old_rows_are_pruned_on_start(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "metrics.db"
    MetricsStore(path).record(model_id="m")
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE generations SET ts = '2020-01-01T00:00:00Z'")
    assert MetricsStore(path).summary(hours=24 * 365 * 20)["generations"] == 0
