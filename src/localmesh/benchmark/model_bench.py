"""Per-machine model benchmark: what each model really does on this hardware.

For every model (one run per weights file, shared by the roles built on it) it measures:
  - code tasks with executable tests (run in the code sandbox): how many of the tasks pass;
  - writing speed (tokens/s, median) and first-token time;
  - reading speed on a long prompt, with a fact to find in it ("needle");
  - load time and the settings it ran with (context, MTP, KV cache).
Results are stored per machine in ~/.localmesh/model_bench.json and shown next to each model, each with the key
it was measured on (weights digest, engine, test version, node: see keys.py). Only a result whose key equals the
model's current key counts for model selection; older ones stay readable and are shown as such.
"""

from __future__ import annotations

import json
import re
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from localmesh.benchmark.keys import TEST_VERSION, UNHASHED_PREFIX, BenchKey, BenchKeys
from localmesh.registry.catalog import ModelRegistry, ModelSpec
from localmesh.runtime.code_exec import execute_python_in_tempdir
from localmesh.runtime.downloader import default_localmesh_dir
from localmesh.runtime.pool import ModelPoolManager

SYSTEM = (
    "You are a senior Python engineer. Reply with ONE ```python code block containing only the requested "
    "function or class, with no explanations, no examples and no tests."
)
_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class BenchTask(BaseModel):
    id: str
    prompt: str
    #: python statements that append one bool per check to the list `_bench`
    checks: list[str]


def _eq(expr: str, want: object) -> str:
    return f"try:\n    _bench.append(({expr}) == ({want!r}))\nexcept Exception:\n    _bench.append(False)"


def _raises(expr: str, exc: str) -> str:
    return (f"try:\n    {expr}\n    _bench.append(False)\nexcept {exc}:\n    _bench.append(True)\n"
            "except Exception:\n    _bench.append(False)")


TASKS: list[BenchTask] = [
    BenchTask(id="rle", prompt="Write `def rle(s: str) -> str` that run-length encodes a string: 'aaabcc' -> 'a3b1c2', '' -> ''.",
              checks=[_eq("rle('aaabcc')", "a3b1c2"), _eq("rle('')", ""), _eq("rle('z')", "z1"), _eq("rle('aabbaa')", "a2b2a2")]),
    BenchTask(id="roman", prompt="Write `def to_roman(n: int) -> str` converting 1..3999 to Roman numerals.",
              checks=[_eq("to_roman(1994)", "MCMXCIV"), _eq("to_roman(4)", "IV"), _eq("to_roman(3999)", "MMMCMXCIX"), _eq("to_roman(58)", "LVIII")]),
    BenchTask(id="merge", prompt="Write `def merge_intervals(xs: list[list[int]]) -> list[list[int]]` merging overlapping closed intervals, "
              "result sorted by start. Touching intervals like [1,2],[2,3] merge.",
              checks=[_eq("merge_intervals([[1,3],[2,6],[8,10],[15,18]])", [[1, 6], [8, 10], [15, 18]]), _eq("merge_intervals([[1,4],[4,5]])", [[1, 5]]),
                      _eq("merge_intervals([])", []), _eq("merge_intervals([[5,6],[1,2]])", [[1, 2], [5, 6]])]),
    BenchTask(id="lru", prompt="Write `class LRU` with `__init__(self, cap: int)`, `get(self, k)` returning the value or -1 and marking it "
              "most recent, and `put(self, k, v)` evicting the least recently used key when over capacity.",
              checks=["try:\n    _c = LRU(2); _c.put(1, 1); _c.put(2, 2); _a = _c.get(1); _c.put(3, 3)\n"
                      "    _bench.append((_a, _c.get(2), _c.get(3), _c.get(1)) == (1, -1, 3, 1))\nexcept Exception:\n    _bench.append(False)"]),
    BenchTask(id="duration", prompt="Write `def parse_duration(s: str) -> int` returning seconds for strings like '1h30m', '45s', '2h', '1h2m3s'. "
              "Invalid input raises ValueError.",
              checks=[_eq("parse_duration('1h30m')", 5400), _eq("parse_duration('45s')", 45), _eq("parse_duration('1h2m3s')", 3723),
                      _raises("parse_duration('abc')", "ValueError")]),
    BenchTask(id="topk", prompt="Write `def top_k_words(text: str, k: int) -> list[str]` returning the k most frequent lowercase words "
              "(letters only, split on non-letters), ties broken alphabetically.",
              checks=[_eq("top_k_words('b a c a b a', 2)", ["a", "b"]), _eq("top_k_words('Dog cat DOG cat bird', 3)", ["cat", "dog", "bird"]),
                      _eq("top_k_words('', 2)", [])]),
    BenchTask(id="expr", prompt="Write `def eval_expr(s: str) -> float` that evaluates an arithmetic expression with + - * /, parentheses, "
              "unary minus and the usual precedence, without using eval or exec. Spaces may appear anywhere.",
              checks=[_eq("eval_expr('2+3*4')", 14), _eq("eval_expr('(2+3)*4')", 20), _eq("eval_expr('-3 + 10/4')", -0.5),
                      _eq("eval_expr('2*(3+(4-1))*2')", 24), _eq("eval_expr('-(2+3)*-2')", 10)]),
    BenchTask(id="lcs", prompt="Write `def lcs(a: str, b: str) -> int` returning the length of the longest common subsequence.",
              checks=[_eq("lcs('ABCBDAB', 'BDCABA')", 4), _eq("lcs('', 'x')", 0), _eq("lcs('abc', 'abc')", 3), _eq("lcs('abc', 'def')", 0)]),
    BenchTask(id="spiral", prompt="Write `def spiral(matrix: list[list[int]]) -> list[int]` returning the elements in clockwise spiral order "
              "starting at the top-left. An empty matrix gives [].",
              checks=[_eq("spiral([[1,2,3],[4,5,6],[7,8,9]])", [1, 2, 3, 6, 9, 8, 7, 4, 5]), _eq("spiral([[1,2],[3,4],[5,6]])", [1, 2, 4, 6, 5, 3]),
                      _eq("spiral([])", []), _eq("spiral([[1,2,3,4]])", [1, 2, 3, 4])]),
    BenchTask(id="nextperm", prompt="Write `def next_permutation(xs: list[int]) -> list[int]` returning the next lexicographic permutation as a "
              "new list; the last permutation wraps around to the sorted one.",
              checks=[_eq("next_permutation([1,2,3])", [1, 3, 2]), _eq("next_permutation([3,2,1])", [1, 2, 3]),
                      _eq("next_permutation([1,1,5])", [1, 5, 1]), _eq("next_permutation([1,3,2])", [2, 1, 3])]),
]


def check_answer(answer: str, task: BenchTask) -> bool:
    """True when the code in the model's answer passes every check of the task (run in the code sandbox)."""
    m = _CODE_RE.search(answer or "")
    code = (m.group(1) if m else (answer or "")).strip()
    if not code:
        return False
    harness = code + "\n\n_bench = []\n" + "\n".join(task.checks) + "\nprint('BENCH_RESULT', sum(_bench), len(_bench))\n"
    res = execute_python_in_tempdir(harness, timeout_s=10.0)
    if not res.executed or res.returncode != 0:
        return False
    found = re.search(r"BENCH_RESULT (\d+) (\d+)", res.stdout or "")
    return bool(found) and int(found.group(2)) == len(task.checks) and found.group(1) == found.group(2)


def long_read_prompt(ctx_size: int, *, nonce: str = "") -> tuple[str, str]:
    """A long list of records with one to look up: (prompt, expected code). About 40% of the context, at most
    600 lines. `nonce` goes first so a repeated run is not answered from the server's prompt cache."""
    lines_n = max(40, min(600, int(ctx_size * 0.4 / 12)))
    target = (lines_n * 37) // 61
    lines = [f"record {i:04d}: code {(i * 7919 + 1237) % 100000:05d}" for i in range(lines_n)]
    want = f"{(target * 7919 + 1237) % 100000:05d}"
    head = f"List {nonce}\n" if nonce else ""
    prompt = head + "\n".join(lines) + f"\n\nWhat is the code of record {target:04d}? Answer with the five digits only."
    return prompt, want


class ModelBenchResult(BaseModel):
    model_id: str
    filename: str
    family: str = ""
    source: str = "local"  # local | external
    timestamp_utc: str = ""
    tasks_passed: int = 0
    tasks_total: int = 0
    failed_tasks: list[str] = Field(default_factory=list)
    write_tok_s: float = 0.0
    ttft_ms: float = 0.0
    read_tok_s: float = 0.0
    read_prompt_tokens: int = 0
    needle_ok: Optional[bool] = None
    load_ms: float = 0.0
    ctx_size: int = 0
    settings: str = ""
    duration_s: float = 0.0
    error: str = ""
    #: what it was measured on; None for results stored before #160 ("unknown version")
    key: Optional[BenchKey] = None

    @property
    def pass_rate(self) -> float:
        return self.tasks_passed / self.tasks_total if self.tasks_total else 0.0


def bench_model(
    pool: ModelPoolManager,
    model: ModelSpec,
    *,
    tasks: Optional[list[BenchTask]] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    key: Optional[BenchKey] = None,
) -> ModelBenchResult:
    """Run the task set and the long read on one model through the pool (queued with normal requests).
    `key` is what the result is measured on (BenchKeys.key_for(model, compute=True)); without one the
    result is stored as of unknown version and never used to pick models."""
    tasks = tasks if tasks is not None else TASKS
    t_start = time.perf_counter()
    backend = pool.backend
    external = bool(getattr(backend, "serves_externally", lambda m: False)(model))
    out = ModelBenchResult(model_id=model.id, filename=model.filename, family=model.family,
                           source="external" if external else "local", tasks_total=len(tasks),
                           timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), key=key)

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    try:
        speeds: list[float] = []
        ttfts: list[float] = []
        for i, task in enumerate(tasks, 1):
            if cancelled():
                out.error = "cancelled"
                break
            if on_progress:
                on_progress(f"{model.id}: task {i}/{len(tasks)}")
            res, load_ms = pool.generate(model, SYSTEM, task.prompt, max_tokens=900, temperature=0.2,
                                         on_token=lambda _t: None, cancel_event=cancel_event)
            out.load_ms = max(out.load_ms, load_ms)
            if res.tokens_per_second > 0:
                speeds.append(res.tokens_per_second)
            if res.ttft_ms > 0:
                ttfts.append(res.ttft_ms)
            if check_answer(res.content, task):
                out.tasks_passed += 1
            else:
                out.failed_tasks.append(task.id)
        out.write_tok_s = round(statistics.median(speeds), 1) if speeds else 0.0
        out.ttft_ms = round(statistics.median(ttfts), 1) if ttfts else 0.0

        tuned = getattr(backend, "last_tuned_config", None)
        srv = getattr(backend, "_servers", {}).get(model.id)
        out.ctx_size = int(getattr(srv, "ctx_size", 0) or model.ctx_size)
        if tuned is not None and getattr(tuned, "model_id", None) == model.id and not external:
            out.settings = ", ".join(filter(None, [f"KV {tuned.kv_quant}", f"MTP {tuned.draft_max_tokens}" if tuned.spec_type else "",
                                                   f"{tuned.gpu_layers} GPU layers"]))
        elif external:
            out.settings = "external server"

        if not cancelled() and not out.error:
            if on_progress:
                on_progress(f"{model.id}: long read")
            prompt, want = long_read_prompt(out.ctx_size, nonce=f"{time.time_ns():x}")
            res, _ = pool.generate(model, "Answer briefly.", prompt, max_tokens=24, temperature=0.0,
                                   on_token=lambda _t: None, cancel_event=cancel_event)
            out.read_prompt_tokens = res.prompt_tokens
            if res.ttft_ms > 0 and res.prompt_tokens > 0:
                out.read_tok_s = round(res.prompt_tokens / (res.ttft_ms / 1000.0), 1)
            out.needle_ok = want in re.sub(r"\D", "", res.content or "")
    except Exception as exc:  # one broken model must not stop the others
        out.error = f"{type(exc).__name__}: {exc}"[:400]
    out.duration_s = round(time.perf_counter() - t_start, 1)
    return out


def default_bench_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "model_bench.json"


#: keyed results kept per weights file (older engines, tests...); results without a key are never removed
KEEP_PER_FILE = 8

CURRENT, STALE, UNKNOWN = "current", "stale", "unknown"


def store_key(result: ModelBenchResult) -> str:
    """Where a result lives in the file: its full key, or (results from before #160) its weights file name."""
    return result.key.store_key if result.key is not None else result.filename


class BenchStore:
    """Benchmark results of this machine. Each result is stored under the key it was measured on (roles
    built on one GGUF share it); results written before keys existed stay under their file name."""

    def __init__(self, path: Optional[Path] = None, *, keys: Optional[BenchKeys] = None) -> None:
        self.path = path or default_bench_path()
        self.keys = keys
        self._lock = threading.Lock()

    def all(self) -> dict[str, ModelBenchResult]:
        try:
            st = self.path.stat()
        except OSError:
            return {}
        stamp = (st.st_mtime_ns, st.st_size)
        cached = getattr(self, "_cache", None)
        if cached is not None and cached[0] == stamp:
            return dict(cached[1])  # model selection asks on every request: do not re-read an unchanged file
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out: dict[str, ModelBenchResult] = {}
        for key, item in (raw.get("results") or {}).items():
            try:
                out[key] = ModelBenchResult.model_validate(item)
            except ValueError:
                continue
        self._cache = (stamp, out)
        return dict(out)

    # -- keys ----------------------------------------------------------------------------------------------
    def key_for(self, model: ModelSpec, *, compute: bool = False,
                cancel: Optional[threading.Event] = None) -> Optional[BenchKey]:
        """The model's key as installed now (None without a key provider). compute=False never hashes."""
        return self.keys.key_for(model, compute=compute, cancel=cancel) if self.keys is not None else None

    def status(self, result: ModelBenchResult, current: Optional[BenchKey]) -> tuple[str, list[str]]:
        """current | stale | unknown, and for a stale result what changed (weights, engine, test, node)."""
        if result.key is None:
            return UNKNOWN, []
        if current is None or not current.complete() or not result.key.complete():
            return STALE, (result.key.differences(current) if current is not None else [])
        diff = result.key.differences(current)
        if diff:
            return STALE, diff
        return CURRENT, []

    def results_for(self, model: ModelSpec) -> list[ModelBenchResult]:
        """Every stored result of the model's weights file, newest first."""
        found = [r for r in self.all().values() if r.filename == model.filename]
        return sorted(found, key=lambda r: r.timestamp_utc, reverse=True)

    def get(self, model: ModelSpec) -> Optional[ModelBenchResult]:
        """The result measured on exactly this model, engine, test version and node; None otherwise.
        This is what model selection uses: a result of another key is never reused."""
        current = self.key_for(model)
        if current is None or not current.complete():
            return None
        res = self.all().get(current.store_key)
        if res is None or res.error or self.status(res, current)[0] != CURRENT:
            return None
        return res

    def shown(self, model: ModelSpec) -> tuple[Optional[ModelBenchResult], str, list[str]]:
        """The result to show next to a model: the current one, else the newest older one (flagged)."""
        current = self.key_for(model)
        candidates = [r for r in self.results_for(model) if not r.error]
        best: Optional[tuple[ModelBenchResult, str, list[str]]] = None
        for r in candidates:
            st, diff = self.status(r, current)
            if st == CURRENT:
                return r, st, diff
            if best is None:
                best = (r, st, diff)
        return best if best is not None else (None, "", [])

    def summary(self, model: ModelSpec) -> Optional[dict]:
        """The compact form the model cards show (`bench` in /api/system and /api/custom-models)."""
        res, st, diff = self.shown(model)
        if res is None:
            return None
        return {
            "tasks_passed": res.tasks_passed, "tasks_total": res.tasks_total, "write_tok_s": res.write_tok_s,
            "ttft_ms": res.ttft_ms, "read_tok_s": res.read_tok_s, "needle_ok": res.needle_ok,
            "timestamp_utc": res.timestamp_utc, "source": res.source, **key_fields(res, st, diff),
        }

    def payload(self, registry: Optional[ModelRegistry] = None) -> dict:
        """GET /api/bench: per weights file the result shown (as before, plus its key), and every stored result."""
        items = self.all()
        current_by_file: dict[str, Optional[BenchKey]] = {}
        if registry is not None:
            for m in registry.models:
                if m.filename not in current_by_file:
                    current_by_file[m.filename] = self.key_for(m)
        rows = []
        for sk, r in items.items():
            st, diff = self.status(r, current_by_file.get(r.filename))
            rows.append({**r.model_dump(), **key_fields(r, st, diff), "store_key": sk})
        rows.sort(key=lambda d: d["timestamp_utc"], reverse=True)
        shown: dict[str, dict] = {}

        def rank(row: dict) -> tuple[bool, bool]:
            return bool(row["error"]), row["key_status"] != CURRENT

        for row in rows:  # newest first: the newest current one, else the newest that did not fail
            prev = shown.get(row["filename"])
            if prev is None or rank(row) < rank(prev):
                shown[row["filename"]] = row
        return {"test_version": TEST_VERSION, "results": shown, "history": rows}

    def save(self, result: ModelBenchResult) -> None:
        with self._lock:
            items = self.all()
            items[store_key(result)] = result
            # bound the history of each file: newest keyed results stay, results without a key always stay
            keyed = sorted((k for k, r in items.items() if r.key is not None and r.filename == result.filename),
                           key=lambda k: items[k].timestamp_utc, reverse=True)
            for old in keyed[KEEP_PER_FILE:]:
                items.pop(old, None)
            results = {k: v.model_dump() for k, v in items.items()}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": 2, "results": results}, indent=1), encoding="utf-8")
            tmp.replace(self.path)
            # the file's clock can be coarse (two saves in one tick keep one mtime on Windows): cache what was
            # written, or the next save would read the previous contents back and drop this result
            try:
                st = self.path.stat()
                self._cache = ((st.st_mtime_ns, st.st_size), dict(items))
            except OSError:
                self._cache = None


def key_fields(result: ModelBenchResult, status: str, diff: list[str]) -> dict:
    """The key of a result as the API shows it: every part in full, plus a status for the UI."""
    k = result.key
    return {
        "key_status": status,  # current | stale | unknown
        "key_changed": diff,  # for stale: weights, engine, test, node
        "used_for_selection": status == CURRENT,
        "weights_id": k.weights_id if k else "",
        "weights_hashed": bool(k and k.weights_id and not k.weights_id.startswith(UNHASHED_PREFIX)),
        "engine_id": k.engine_id if k else "",
        "engine_build": k.engine_build if k else "",
        "engine_backend": k.engine_backend if k else "",
        "engine_server": k.engine_server if k else "",
        "test_version": k.test_version if k else None,
        "node": k.node if k else "",
    }


BENCH_ROLES = ("coder", "reasoner", "writer")


def bench_candidates(registry, is_available: Callable[[ModelSpec], bool], *, model_ids: Optional[list[str]] = None,
                     fits: Optional[Callable[[ModelSpec], bool]] = None) -> list[ModelSpec]:
    """Models to measure: the ones named, else every usable (downloaded or externally served) text model.
    One per weights file; vision models are skipped (the tasks are text only). `fits` (optional) drops
    models that do not fit the memory that is free now."""
    seen: set[str] = set()
    out: list[ModelSpec] = []
    wanted = {m.lower() for m in model_ids} if model_ids else None
    for model in registry.models:
        if wanted is not None:
            if model.id.lower() not in wanted:
                continue
        elif model.role.value not in BENCH_ROLES or model.mmproj_filename:
            continue
        if model.filename in seen or not is_available(model):
            continue
        if fits is not None and not fits(model):
            continue  # would be loaded next to what already holds the memory: never measure by thrashing the machine
        seen.add(model.filename)
        out.append(model)
    return out
