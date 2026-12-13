"""Benchmark results keyed by weights id, engine, test version and node (#160)."""

from __future__ import annotations

import time

import hashlib
import inspect
import json
import os
from pathlib import Path

from localmesh.benchmark import model_bench
from localmesh.benchmark.keys import (
    TEST_VERSION,
    BenchKey,
    BenchKeys,
    WeightsHashCache,
    backend_from,
    build_from,
    combine_digests,
)
from localmesh.benchmark.model_bench import BenchStore, ModelBenchResult
from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole

BIG, SMALL = "qwen3.8-27b-coder", "qwen3.5-9b-coder"

#: fingerprint of the benchmark's prompts and checks for each TEST_VERSION. When this test fails because the
#: tasks changed, bump TEST_VERSION in benchmark/keys.py and add the new fingerprint here.
KNOWN_FINGERPRINTS = {1: "9ab2f1568cbe"}


def _fingerprint() -> str:
    parts = [model_bench.SYSTEM, json.dumps([t.model_dump() for t in model_bench.TASKS], sort_keys=True),
             inspect.getsource(model_bench.long_read_prompt), inspect.getsource(model_bench.check_answer)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


def test_the_test_version_is_bumped_when_the_tasks_change() -> None:
    assert KNOWN_FINGERPRINTS.get(TEST_VERSION) == _fingerprint(), (
        "the benchmark tasks changed: bump TEST_VERSION in localmesh/benchmark/keys.py and record the fingerprint")


# -- weights hash cache ----------------------------------------------------------------------------------------

def test_weights_are_hashed_once_and_again_only_when_the_file_changes(tmp_path: Path) -> None:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF" + b"x" * 100_000)
    cache = WeightsHashCache(tmp_path / "weights_ids.json")
    assert cache.cached(gguf) is None  # selection never hashes: no entry, no digest
    want = hashlib.sha256(gguf.read_bytes()).hexdigest()
    assert cache.digest(gguf) == want and cache.hashed_files == 1
    assert cache.digest(gguf) == want and cache.cached(gguf) == want and cache.hashed_files == 1

    again = WeightsHashCache(tmp_path / "weights_ids.json")  # a restart reads the cache, not the file
    assert again.cached(gguf) == want and again.digest(gguf) == want and again.hashed_files == 0

    gguf.write_bytes(b"GGUF" + b"y" * 100_000)  # replaced: size equal, mtime different
    os.utime(gguf, ns=(1_000_000_000, 1_000_000_000))
    assert again.cached(gguf) is None
    assert again.digest(gguf) == hashlib.sha256(gguf.read_bytes()).hexdigest() != want and again.hashed_files == 1


def test_a_split_model_gets_one_id_from_its_parts() -> None:
    assert combine_digests(["a" * 64]) == "a" * 64
    two = combine_digests(["a" * 64, "b" * 64])
    assert two.startswith("parts:") and two != combine_digests(["b" * 64, "a" * 64])


# -- engine --------------------------------------------------------------------------------------------------

def test_build_and_backend_come_from_the_engine() -> None:
    out = ("load_backend: loaded RPC backend from x\nload_backend: loaded CUDA backend from ggml-cuda.dll\n"
           "load_backend: loaded CPU backend from ggml-cpu.dll\nversion: 12969 (3f9e2a1)\nbuilt with MSVC")
    assert build_from(out) == "b12969-3f9e2a1" and backend_from(out, None) == "CUDA"
    assert backend_from("version: 1 (abc)\nload_backend: loaded Vulkan backend", None) == "Vulkan"


def test_backend_from_the_libraries_next_to_the_binary(tmp_path: Path) -> None:
    for name in ("libggml-base.so", "libggml-cpu-haswell.so", "libggml-vulkan.so", "llama-server"):
        (tmp_path / name).write_bytes(b"")
    assert backend_from("version: 1 (abc)", tmp_path) == "Vulkan"


def _fake_engine(path: Path, build: int, commit: str, backend: str, mtime_s: int) -> Path:
    """A stand-in llama-server: the file holds what `--version` would print (read by the probe below)."""
    path.write_text(f"load_backend: loaded {backend} backend from x\nversion: {build} ({commit})\n", encoding="utf-8")
    os.utime(path, (mtime_s, mtime_s))
    return path


def _engine_now(keys: BenchKeys) -> None:
    """What the background probe does after an engine change (selection itself never waits for it)."""
    import time

    for _ in range(500):  # a probe a page load started finishes first
        if not keys._probing:
            break
        time.sleep(0.01)
    keys.local_engine(block=True)


def _setup(tmp_path: Path, *model_ids: str):
    reg = ModelRegistry.load_default()
    models = tmp_path / "models"
    models.mkdir()
    for mid in model_ids:
        (models / reg.get(mid).filename).write_bytes(mid.encode() * 1000)
    binary = _fake_engine(tmp_path / "llama-server", 12969, "3f9e2a1", "CUDA", 1_700_000_000)
    keys = BenchKeys(models_dir=models, bin_dir=tmp_path, cache_path=tmp_path / "weights_ids.json",
                     node="gpu-node", find_binary=lambda: binary, probe=lambda p: p.read_text(encoding="utf-8"))
    return reg, keys, binary


def test_a_different_engine_makes_a_different_key(tmp_path: Path) -> None:
    reg, keys, binary = _setup(tmp_path, SMALL)
    model = reg.get(SMALL)
    assert keys.key_for(model).weights_id == ""  # not hashed yet, and a page load does not hash it
    k1 = keys.key_for(model, compute=True)
    assert k1.complete() and k1.engine_build == "b12969-3f9e2a1" and k1.engine_backend == "CUDA"
    assert k1.weights_id == hashlib.sha256(SMALL.encode() * 1000).hexdigest() and k1.test_version == TEST_VERSION
    assert keys.key_for(model) == k1  # from the caches now
    _engine_now(keys)

    _fake_engine(binary, 12969, "3f9e2a1", "Vulkan", 1_700_000_100)  # same build, other backend
    assert keys.key_for(model).engine_build == ""  # a page load does not wait for the engine: unknown meanwhile
    _engine_now(keys)
    k2 = keys.key_for(model)
    assert k2.engine_backend == "Vulkan" and k2.store_key != k1.store_key and k1.differences(k2) == ["engine"]
    _fake_engine(binary, 13001, "aa11bb2", "CUDA", 1_700_000_200)  # an engine update
    _engine_now(keys)
    k3 = keys.key_for(model)
    assert k3.engine_build == "b13001-aa11bb2" and len({k1.store_key, k2.store_key, k3.store_key}) == 3


def test_an_external_server_is_part_of_the_engine(tmp_path: Path) -> None:
    reg, _keys, _binary = _setup(tmp_path, SMALL)
    model = reg.get(SMALL)

    class Srv:
        base_url = "http://10.0.0.5:8080"
        _build = None

        def build_info(self) -> str:
            self._build = "b12000-1234abc"
            return self._build

    ext = BenchKeys(models_dir=None, bin_dir=None, cache_path=tmp_path / "w.json", external={model.filename: Srv()},
                    node="gpu-node")
    first = ext.key_for(model)  # build not asked yet: asked in the background, nothing matches meanwhile
    assert not first.complete()
    for _ in range(100):
        if ext.key_for(model).complete():
            break
        time.sleep(0.01)
    assert ext.key_for(model).complete()  # after a restart its results are usable again without a benchmark run
    k = ext.key_for(model, compute=True)
    assert k.engine_server == "http://10.0.0.5:8080" and k.engine_backend == "external" and k.complete()
    assert "http://10.0.0.5:8080" in k.engine_id and ext.key_for(model) == k


# -- the store -----------------------------------------------------------------------------------------------

def _result(model, passed: int, tok_s: float, key: BenchKey | None, ts: str = "2026-12-13T10:00:00Z") -> ModelBenchResult:
    return ModelBenchResult(model_id=model.id, filename=model.filename, tasks_passed=passed, tasks_total=10,
                            write_tok_s=tok_s, timestamp_utc=ts, key=key)


def test_results_of_the_old_format_are_unknown_kept_and_never_used(tmp_path: Path) -> None:
    reg, keys, _ = _setup(tmp_path, SMALL)
    model = reg.get(SMALL)
    path = tmp_path / "model_bench.json"
    legacy = {"model_id": model.id, "filename": model.filename, "tasks_passed": 9, "tasks_total": 10,
              "write_tok_s": 50.0, "timestamp_utc": "2026-11-01T10:00:00Z"}
    path.write_text(json.dumps({"version": 1, "results": {model.filename: legacy}}), encoding="utf-8")
    store = BenchStore(path, keys=keys)
    assert store.get(model) is None  # never picks a model
    summary = store.summary(model)
    assert summary["key_status"] == "unknown" and summary["used_for_selection"] is False and summary["tasks_passed"] == 9
    payload = store.payload(reg)
    assert payload["results"][model.filename]["key_status"] == "unknown" and payload["test_version"] == TEST_VERSION

    new = _result(model, 7, 80.0, keys.key_for(model, compute=True), ts="2026-12-13T10:00:00Z")
    store.save(new)
    again = BenchStore(path, keys=keys)
    assert model.filename in again.all() and again.all()[model.filename].tasks_passed == 9  # never deleted
    assert again.get(model).tasks_passed == 7 and again.summary(model)["key_status"] == "current"
    statuses = sorted(h["key_status"] for h in again.payload(reg)["history"])
    assert statuses == ["current", "unknown"]
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2


def test_a_result_is_never_reused_across_keys(tmp_path: Path) -> None:
    reg, keys, binary = _setup(tmp_path, SMALL)
    model = reg.get(SMALL)
    store = BenchStore(tmp_path / "model_bench.json", keys=keys)
    store.save(_result(model, 8, 90.0, keys.key_for(model, compute=True)))
    assert store.get(model) is not None

    _fake_engine(binary, 13001, "aa11bb2", "CUDA", 1_700_000_300)
    assert store.get(model) is None  # engine not known yet
    _engine_now(keys)
    assert store.get(model) is None
    s = store.summary(model)
    assert s["key_status"] == "stale" and s["key_changed"] == ["engine"] and s["engine_build"] == "b12969-3f9e2a1"

    store.save(_result(model, 6, 95.0, keys.key_for(model, compute=True), ts="2026-12-13T11:00:00Z"))
    assert store.get(model).tasks_passed == 6 and len(store.all()) == 2  # the older engine's result stays

    stale_test = keys.key_for(model).model_copy(update={"test_version": TEST_VERSION - 1})
    other_node = keys.key_for(model).model_copy(update={"node": "laptop"})
    for k, why in ((stale_test, ["test"]), (other_node, ["node"])):
        assert store.status(_result(model, 10, 99.0, k), keys.key_for(model)) == ("stale", why)


def test_history_per_file_is_bounded_but_unknown_results_stay(tmp_path: Path) -> None:
    reg, keys, _ = _setup(tmp_path, SMALL)
    model = reg.get(SMALL)
    store = BenchStore(tmp_path / "model_bench.json", keys=keys)
    store.save(_result(model, 5, 10.0, None))
    base = keys.key_for(model, compute=True)
    for i in range(model_bench.KEEP_PER_FILE + 3):
        store.save(_result(model, 5, 10.0, base.model_copy(update={"engine_build": f"b{i}"}),
                           ts=f"2026-12-13T10:{i:02d}:00Z"))
    items = store.all()
    assert model.filename in items and len(items) == model_bench.KEEP_PER_FILE + 1
    assert {"b0", "b1", "b2"}.isdisjoint({r.key.engine_build for r in items.values() if r.key})


# -- model selection ------------------------------------------------------------------------------------------

def _4090():
    return HardwareProfiler.classify(
        os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=64.0,
        ram_available_gb=48.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=23.0)],
    )


def test_model_selection_ignores_stale_and_unknown_results(tmp_path: Path) -> None:
    reg, keys, binary = _setup(tmp_path, BIG, SMALL)
    big, small = reg.get(BIG), reg.get(SMALL)
    reg.availability = lambda m: m.id in {BIG, SMALL}
    store = BenchStore(tmp_path / "model_bench.json", keys=keys)
    reg.measured = store.get
    prof = _4090()

    def pick() -> str:
        return reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id

    # results from before keys existed: the small model looks much better, but its version is unknown
    store.save(_result(big, 6, 60.0, None))
    store.save(_result(small, 10, 120.0, None))
    assert pick() == BIG

    # measured on this engine: the small one is clearly better and wins
    store.save(_result(big, 6, 60.0, keys.key_for(big, compute=True)))
    store.save(_result(small, 10, 120.0, keys.key_for(small, compute=True)))
    assert pick() == SMALL

    # the engine was updated: both results are stale and the default choice comes back until measured again
    _fake_engine(binary, 13001, "aa11bb2", "CUDA", 1_700_000_400)
    assert pick() == BIG
    _engine_now(keys)
    assert pick() == BIG

    # the small model's file was replaced (new download): its result no longer counts either
    _fake_engine(binary, 12969, "3f9e2a1", "CUDA", 1_700_000_500)  # back to the measured engine: counts again
    _engine_now(keys)
    assert pick() == SMALL
    (keys.models_dir / small.filename).write_bytes(b"new upload" * 1000)
    assert pick() == BIG


def test_a_failed_engine_probe_is_not_repeated_on_every_selection(tmp_path) -> None:
    """Review of #205: a binary whose --version gives no build must not start a probe per request."""
    calls = {"n": 0}
    binary = tmp_path / "llama-server"
    binary.write_text("x")

    def probe(_path):
        calls["n"] += 1
        return "garbage"

    keys = BenchKeys(models_dir=None, bin_dir=None, cache_path=tmp_path / "w.json", find_binary=lambda: binary,
                     probe=probe, node="n")
    keys.local_engine(block=True)
    for _ in range(200):
        keys.local_engine(block=False)
    time.sleep(0.05)
    assert calls["n"] == 1
