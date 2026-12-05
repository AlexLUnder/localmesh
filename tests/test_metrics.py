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


# -- dashboard: series per model and slowdowns after an engine update -------------------------

def test_speed_alert_after_engine_change(tmp_path) -> None:
    from localmesh.storage.metrics import MetricsStore

    builds = {"engine": "b100-aaa"}
    store = MetricsStore(tmp_path / "m.db", engine_for=lambda model_id, source: builds["engine"])
    for _ in range(6):
        store.record(model_id="qwen", source="external", completion_tokens=100, tokens_per_second=150.0)
    store.record(model_id="flux", role="image", source="external")  # not a generation: no engine asked
    assert store.speed_alerts() == []
    builds["engine"] = "b200-bbb"
    for _ in range(4):
        store.record(model_id="qwen", source="external", completion_tokens=100, tokens_per_second=90.0)
    assert store.speed_alerts() == []  # too few samples on the new build yet
    store.record(model_id="qwen", source="external", completion_tokens=100, tokens_per_second=90.0)
    (alert,) = store.speed_alerts()
    assert alert["engine_before"] == "b100-aaa" and alert["engine_after"] == "b200-bbb" and alert["drop_pct"] == 40
    assert store.summary(hours=1)["models"][0]["engine"] == "b200-bbb"
    # a faster build is not an alert
    builds["engine"] = "b300-ccc"
    for _ in range(5):
        store.record(model_id="qwen", source="external", completion_tokens=100, tokens_per_second=95.0)
    assert store.speed_alerts() == []


def test_timeseries_buckets_and_old_db_migrates(tmp_path) -> None:
    import sqlite3

    from localmesh.storage.metrics import MetricsStore

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:  # a database from before the engine column
        conn.execute("CREATE TABLE generations (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, model_id TEXT NOT NULL, "
                     "role TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'local', prompt_tokens INTEGER NOT NULL DEFAULT 0, "
                     "completion_tokens INTEGER NOT NULL DEFAULT 0, ttft_ms REAL NOT NULL DEFAULT 0, total_ms REAL NOT NULL DEFAULT 0, "
                     "tokens_per_second REAL NOT NULL DEFAULT 0, load_ms REAL NOT NULL DEFAULT 0, wait_ms REAL NOT NULL DEFAULT 0, "
                     "ok INTEGER NOT NULL DEFAULT 1, error TEXT NOT NULL DEFAULT '', notice TEXT NOT NULL DEFAULT '')")
    store = MetricsStore(db)
    store.record(model_id="a", tokens_per_second=10.0)
    store.record(model_id="a", tokens_per_second=30.0)
    store.record(model_id="a", ok=False, error="boom")
    ts = store.timeseries(hours=24, buckets=24)
    (series,) = ts["series"]
    last = series["points"][-1]
    assert len(series["points"]) == 24 and last == {**last, "n": 3, "errors": 1, "tps": 20.0}
    assert all(p["tps"] is None for p in series["points"][:-1])


def test_dashboard_endpoint(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    client.post("/v1/chat/completions", json={"model": "localmesh-coder", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "again"}]})
    d = client.get("/api/metrics/dashboard?hours=24").json()
    assert d["available"] and d["models"] and d["series"] and d["alerts"] == []
    assert len(d["series"][0]["points"]) == 24
