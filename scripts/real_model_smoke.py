"""Nightly end-to-end check with a real (tiny) model: engine start, generation, streaming, structured output.

The unit tests use a mock backend, so nothing else notices when a llama.cpp update breaks model start-up or
the request format. Needs the model and engine first:
    localmesh pull --tier 0 --roles router --models-dir DIR/models --bin-dir DIR/bin
    python scripts/real_model_smoke.py DIR
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import LlamaServerBackend
from localmesh.runtime.pool import ModelPoolManager


def main(base: Path) -> int:
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_0_ULTRALIGHT)
    registry = ModelRegistry.load_default()
    model = registry.select_best_model(SpecialistRole.ROUTER, profile)
    backend = LlamaServerBackend(models_dir=base / "models", bin_dir=base / "bin", registry=registry)
    pool = ModelPoolManager(backend, profile)
    failures: list[str] = []

    def check(ok: bool, what: str) -> None:
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failures.append(what)

    try:
        t0 = time.perf_counter()
        res, load_ms = pool.generate(model, "You are a helpful assistant.", "Reply with one short sentence about the sea.", max_tokens=48)
        print(f"model {model.id}: load {load_ms:.0f} ms, {res.tokens_per_second:.1f} tok/s, total {time.perf_counter() - t0:.1f} s")
        check(bool(res.content.strip()) and res.completion_tokens > 0, "plain generation returns text")

        pieces: list[str] = []
        res2, _ = pool.generate(model, "You are a helpful assistant.", "Count from 1 to 5.", max_tokens=48, on_token=pieces.append)
        check(len(pieces) > 1 and "".join(pieces).strip() != "", "streaming delivers tokens")
        check(res2.ttft_ms > 0, "first-token time is measured")

        check((backend.slot_capacity(model) or 0) >= 1, "server reports its slot count")

        base_url = backend.openai_base_url(model.id)
        # only finite values (enum, boolean): checks that the grammar is applied without depending on a 0.5B
        # model ending a free string by itself (it rambles inside one until the token limit)
        schema = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "green", "blue"]},
                                                   "warm": {"type": "boolean"}},
                  "required": ["color", "warm"], "additionalProperties": False}
        # several seeds: the grammar must hold for every sample
        for seed in (1, 2, 3, 4, 5):
            r = httpx.post(f"{base_url}/chat/completions", timeout=120, json={
                "messages": [{"role": "user", "content": "Pick a color and say if it is warm, as JSON."}],
                "max_tokens": 256, "temperature": 0.7, "seed": seed,
                "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}},
            })
            raw = ""
            try:
                choice = r.json()["choices"][0]
                raw = choice["message"]["content"]
                obj = json.loads(raw)
                ok = obj.get("color") in {"red", "green", "blue"} and isinstance(obj.get("warm"), bool) and len(obj) == 2
            except (ValueError, KeyError, TypeError, AttributeError):
                ok = False
            check(r.status_code == 200 and ok, f"structured output follows the JSON schema (seed {seed})")
            if not ok:
                print(f"  HTTP {r.status_code}; body: {r.text[:400]!r}", flush=True)
    finally:
        pool.unload_all()
        backend.close()
    print("RESULT:", "ok" if not failures else f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser().resolve()))
