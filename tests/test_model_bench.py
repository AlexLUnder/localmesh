"""Per-machine model benchmark: executable code tasks, speeds, stored results."""

from __future__ import annotations

from pathlib import Path


from localmesh.benchmark.model_bench import TASKS, BenchStore, ModelBenchResult, bench_model, check_answer, long_read_prompt
from localmesh.hardware.profiler import HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import GenerationResult, MockBackend
from localmesh.runtime.pool import ModelPoolManager

REFERENCE = {
    "rle": """
def rle(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i}")
        i = j
    return "".join(out)
""",
    "roman": """
def to_roman(n):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    out = ''
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out
""",
    "merge": """
def merge_intervals(xs):
    out = []
    for a, b in sorted(xs):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
""",
    "lru": """
from collections import OrderedDict
class LRU:
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()
    def get(self, k):
        if k not in self.d:
            return -1
        self.d.move_to_end(k)
        return self.d[k]
    def put(self, k, v):
        self.d[k] = v
        self.d.move_to_end(k)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
""",
    "duration": """
import re
def parse_duration(s):
    if not re.fullmatch(r'(\\d+h)?(\\d+m)?(\\d+s)?', s) or not s:
        raise ValueError(s)
    total = 0
    for n, u in re.findall(r'(\\d+)([hms])', s):
        total += int(n) * {'h': 3600, 'm': 60, 's': 1}[u]
    return total
""",
    "topk": """
import re
from collections import Counter
def top_k_words(text, k):
    c = Counter(re.findall(r'[a-z]+', text.lower()))
    return [w for w, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
""",
    "expr": """
def eval_expr(s):
    s = s.replace(' ', '')
    pos = 0
    def expr():
        nonlocal pos
        v = term()
        while pos < len(s) and s[pos] in '+-':
            op = s[pos]; pos += 1
            r = term()
            v = v + r if op == '+' else v - r
        return v
    def term():
        nonlocal pos
        v = factor()
        while pos < len(s) and s[pos] in '*/':
            op = s[pos]; pos += 1
            r = factor()
            v = v * r if op == '*' else v / r
        return v
    def factor():
        nonlocal pos
        if s[pos] == '-':
            pos += 1
            return -factor()
        if s[pos] == '(':
            pos += 1
            v = expr()
            pos += 1
            return v
        start = pos
        while pos < len(s) and (s[pos].isdigit() or s[pos] == '.'):
            pos += 1
        return float(s[start:pos])
    return expr()
""",
    "lcs": """
def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]
""",
    "spiral": """
def spiral(matrix):
    out, m = [], [row[:] for row in matrix]
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out
""",
    "nextperm": """
def next_permutation(xs):
    xs = list(xs)
    i = len(xs) - 2
    while i >= 0 and xs[i] >= xs[i + 1]:
        i -= 1
    if i < 0:
        return sorted(xs)
    j = len(xs) - 1
    while xs[j] <= xs[i]:
        j -= 1
    xs[i], xs[j] = xs[j], xs[i]
    xs[i + 1:] = reversed(xs[i + 1:])
    return xs
""",
}


def test_every_task_accepts_a_correct_solution_and_rejects_a_wrong_one() -> None:
    assert {t.id for t in TASKS} == set(REFERENCE)
    for task in TASKS:
        assert check_answer(f"Here you go:\n```python{REFERENCE[task.id]}```", task), task.id
        name = REFERENCE[task.id].split("def ")[1].split("(")[0] if "class LRU" not in REFERENCE[task.id] else None
        wrong = "class LRU:\n    def __init__(self, cap): pass\n    def get(self, k): return -1\n    def put(self, k, v): pass\n" if name is None \
            else f"def {name}(*a, **k):\n    return None\n"
        assert not check_answer(f"```python\n{wrong}```", task), task.id
    assert not check_answer("", TASKS[0]) and not check_answer("```python\nimport os\nos.system('x')\n```", TASKS[0])


def test_long_read_prompt_scales_with_context_and_has_the_answer() -> None:
    small, want_s = long_read_prompt(4096)
    big, want_b = long_read_prompt(65536)
    assert len(big) > len(small) and want_s in small and want_b in big and len(want_b) == 5


class _Solver(MockBackend):
    """Answers each task with its reference solution, except the ones listed in `fail`."""

    def __init__(self, fail: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.fail = fail

    def generate(self, model, system_prompt, user_prompt, **kw):
        task = next((t for t in TASKS if t.prompt == user_prompt), None)
        if task is None:  # long read: find the record asked for
            import re

            n = re.search(r"code of record (\d+)", user_prompt).group(1)
            content = re.search(rf"record {n}: code (\d+)", user_prompt).group(1)
        else:
            content = "```python\ndef nope(): pass\n```" if task.id in self.fail else f"```python{REFERENCE[task.id]}```"
        if kw.get("on_token"):
            kw["on_token"](content)
        return GenerationResult(content=content, model_id=model.id, prompt_tokens=2000, completion_tokens=120,
                                ttft_ms=400.0, total_time_ms=1400.0, tokens_per_second=120.0)


def _profile():
    return HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)


def test_bench_model_scores_speeds_and_store_roundtrip(tmp_path: Path) -> None:
    coder = ModelRegistry.load_default().select_best_model(SpecialistRole.CODER, _profile())
    progress: list[str] = []
    from localmesh.benchmark.keys import BenchKeys

    keys = BenchKeys(models_dir=None, bin_dir=None, cache_path=tmp_path / "w.json", mock=True)
    res = bench_model(ModelPoolManager(_Solver(fail=("expr", "lcs")), _profile()), coder, on_progress=progress.append,
                      key=keys.key_for(coder, compute=True))
    assert (res.tasks_passed, res.tasks_total, sorted(res.failed_tasks)) == (8, 10, ["expr", "lcs"])
    assert res.write_tok_s == 120.0 and res.ttft_ms == 400.0 and res.read_tok_s == 5000.0 and res.needle_ok is True
    assert res.error == "" and progress[0].endswith("task 1/10") and progress[-1].endswith("long read")
    store = BenchStore(tmp_path / "bench.json", keys=keys)
    store.save(res)
    store.save(ModelBenchResult(model_id="other", filename="other.gguf", tasks_passed=1, tasks_total=10))
    back = BenchStore(tmp_path / "bench.json", keys=keys)
    assert back.get(coder).tasks_passed == 8 and set(back.all()) == {res.key.store_key, "other.gguf"}


def test_a_failing_model_is_reported_not_raised() -> None:
    backend = MockBackend()

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    backend.generate = boom  # type: ignore[method-assign]
    coder = ModelRegistry.load_default().select_best_model(SpecialistRole.CODER, _profile())
    res = bench_model(ModelPoolManager(backend, _profile()), coder)
    assert "out of memory" in res.error and res.tasks_passed == 0


def test_api_runs_a_measurement_in_the_background_and_shows_it_on_the_specialist(tmp_path: Path, fixed_hardware) -> None:
    import time

    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    app = api_mod.create_app(mock=True, db_path=tmp_path / "db.sqlite")
    client = TestClient(app)
    assert client.get("/api/bench").json() == {"job": {"running": False, "progress": "", "done": 0, "total": 0, "error": ""},
                                               "results": {}, "history": [], "test_version": 1}
    coder = next(s for s in client.get("/api/system").json()["specialists"] if s["role"] == "coder")
    assert coder["bench"] is None
    r = client.post("/api/bench/run", json={"model_ids": [coder["model_id"]]})
    assert r.status_code == 200 and r.json()["job"]["total"] == 1
    for _ in range(200):
        data = client.get("/api/bench").json()
        if not data["job"]["running"]:
            break
        time.sleep(0.05)
    assert data["job"]["done"] == 1 and data["job"]["error"] == ""
    res = data["results"][coder["filename"]]
    assert res["tasks_total"] == 10 and res["model_id"] == coder["model_id"]
    # every result says what it was measured on (#160)
    assert res["key_status"] == "current" and res["used_for_selection"] is True and res["test_version"] == 1
    assert res["engine_build"] == "mock" and res["node"] and res["weights_id"].endswith(coder["filename"])
    assert [h["store_key"] for h in data["history"]] == [res["store_key"]]
    coder = next(s for s in client.get("/api/system").json()["specialists"] if s["role"] == "coder")
    assert coder["bench"]["tasks_total"] == 10 and coder["bench"]["key_status"] == "current"
    assert coder["bench"]["engine_id"].startswith("llama.cpp mock")
    assert client.post("/api/bench/run", json={"model_ids": ["no-such-model"]}).status_code == 400


def test_candidates_skip_models_that_do_not_fit_and_dedupe_shared_weights() -> None:
    from localmesh.benchmark.model_bench import bench_candidates

    reg = ModelRegistry.load_default()
    everything = bench_candidates(reg, lambda m: True)
    files = [m.filename for m in everything]
    assert len(files) == len(set(files)) and all(not m.mmproj_filename for m in everything)
    small_only = bench_candidates(reg, lambda m: True, fits=lambda m: m.params_b <= 9)
    assert small_only and all(m.params_b <= 9 for m in small_only) and len(small_only) < len(everything)
    assert bench_candidates(reg, lambda m: True, model_ids=["qwen3.8-27b-coder"], fits=lambda m: False) == []
    assert [m.id for m in bench_candidates(reg, lambda m: True, model_ids=["QWEN3.8-27B-CODER"])] == ["qwen3.8-27b-coder"]


def test_long_read_nonce_changes_the_prompt_start() -> None:
    a, _ = long_read_prompt(8192, nonce="aa")
    b, _ = long_read_prompt(8192, nonce="bb")
    assert a.split("\n", 1)[1] == b.split("\n", 1)[1] and a[:8] != b[:8]
