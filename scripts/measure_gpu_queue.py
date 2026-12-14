"""Measure the GPU queue estimates (1.0 threshold "GPU queue", docs/PLAN_1.0.md; decision D12).

    python scripts/measure_gpu_queue.py --base http://gpu-node:8000 --token-file ~/lm-token [--last 10] [--kind music]
    python scripts/measure_gpu_queue.py --base http://gpu-node:8000 --token-file ~/lm-token --run music --count 10
    python scripts/measure_gpu_queue.py --mock [--run music] [--count 10] [--port 18240]   # plumbing only

A media job is shown "Usually 2–3 min" once the node has timed at least 5 comparable jobs (same kind and settings);
the interval shown is kept with the job. This script reads, through the node's API (/api/jobs/estimates), the last
`--last` finished jobs that were shown an interval and counts how many real times fell inside it. Target: 8 of 10.

`--run music|video --count N` first submits N short real jobs one at a time (music: a 30 s instrumental, no lyrics
to write; video: the shortest draft clip), waits for each, then scores those N. Every library item it created is
deleted at the end, also after an error or Ctrl-C (a job still running is stopped first). The first jobs of a
settings bucket the node never made get no interval (fewer than 5 samples): they are listed, not scored.

`--mock` starts a LocalMesh server in mock mode on --port (18200-18299) with a temporary home under ~/.cache/lm-eta
(deleted afterwards) and stand-in music and video engines that take about a second: it checks the plumbing, the
numbers say nothing about a real GPU.

The token is read from --token-file (or LOCALMESH_TOKEN) and never printed. Exit code: 0 when the target is met
(in --mock mode: when the plumbing worked), 1 otherwise, 2 on a setup error.
"""

from __future__ import annotations

import argparse
import json
import os
import contextlib
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

TARGET = 0.8  # 8 of 10
WORK_ROOT = Path.home() / ".cache" / "lm-eta"
PROMPTS = {
    "music": {"prompt": "calm piano for a measurement", "caption": "calm solo piano, slow, soft", "instrumental": True,
              "lyrics": "[Instrumental]", "duration": 30},
    "video": {"prompt": "slow waves on a quiet beach at sunset", "seconds": 1, "quality": "draft"},
}
SUBMIT = {"music": "/api/music", "video": "/v1/videos"}
POLL = {"music": "/api/music/{id}", "video": "/v1/videos/{id}"}
DONE = {"completed", "failed", "cancelled", "interrupted", "stopped"}


# -- scoring (pure: tests/test_measure_gpu_queue.py) ------------------------------------------------------------
def fmt_s(s: Optional[float]) -> str:
    if s is None:
        return "-"
    s = float(s)
    return f"{s:.0f} s" if s < 90 else f"{int(s // 60)} min {int(round(s % 60)):02d} s"


def score(jobs: list[dict[str, Any]], last: int) -> dict[str, Any]:
    """The newest `last` jobs that can be scored (finished, shown an interval, real time measured), how many fell
    inside, and whether that meets the target. Jobs that cannot be scored are counted apart, with the reason."""
    counted, skipped = [], []
    for j in jobs:
        if not j.get("estimate"):
            skipped.append((j, "no interval shown (fewer than 5 comparable jobs)"))
        elif j.get("took_s") is None:
            skipped.append((j, f"{j.get('state') or 'not completed'}: no real time"))
        elif len(counted) < last:
            counted.append(j)
    inside = sum(1 for j in counted if j["estimate"]["low_s"] <= j["took_s"] <= j["estimate"]["high_s"])
    met = len(counted) >= last and inside >= TARGET * len(counted) - 1e-9
    return {"counted": counted, "skipped": skipped, "inside": inside, "n": len(counted), "met": met}


def report(result: dict[str, Any], last: int, out: Any = print) -> None:
    out(f"{'job':<28} {'kind':<6} {'shown':>16} {'real':>14}  inside")
    for j in result["counted"]:
        e = j["estimate"]
        ok = e["low_s"] <= j["took_s"] <= e["high_s"]
        shown = f"{fmt_s(e['low_s'])}-{fmt_s(e['high_s'])}" if e["low_s"] < 90 or e["high_s"] < 90 \
            else f"{e['low_s'] // 60}-{e['high_s'] // 60} min"
        covers = "+queue" if e.get("covers") == "queue" else ""
        out(f"{j['id'][:28]:<28} {j['kind']:<6} {shown + covers:>16} {fmt_s(j['took_s']):>14}  {'yes' if ok else 'NO'}")
    for j, why in result["skipped"]:
        out(f"{j['id'][:28]:<28} {j['kind']:<6} not scored: {why}")
    target = int(round(TARGET * last))
    short = "" if result["n"] >= last else f", only {result['n']} scorable"
    out(f"GPU queue: {result['inside']}/{result['n']} real times inside the interval shown "
        f"(target {target}/{last}{short}) -> {'MET' if result['met'] else 'NOT MET'}")


# -- the node --------------------------------------------------------------------------------------------------
class Node:
    """The few API calls the script makes, with the token in a header only."""

    def __init__(self, base: str, token: Optional[str], timeout: float = 30.0) -> None:
        import httpx

        self.base = base.rstrip("/")
        self.http = httpx.Client(headers={"authorization": f"Bearer {token}"} if token else {},
                                 timeout=httpx.Timeout(timeout, connect=10.0))

    def _check(self, r: Any) -> Any:
        if r.status_code >= 400:
            raise RuntimeError(f"{r.request.method} {r.request.url.path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json()

    def get(self, path: str, **kw: Any) -> Any:
        return self._check(self.http.get(self.base + path, **kw))

    def post(self, path: str, **kw: Any) -> Any:
        return self._check(self.http.post(self.base + path, **kw))

    def delete(self, path: str) -> int:
        return self.http.delete(self.base + path).status_code


def read_token(path: Optional[str]) -> Optional[str]:
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip() or None
    return os.environ.get("LOCALMESH_TOKEN") or None


def fetch_scored(node: Node, limit: int, kind: Optional[str] = None) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"limit": limit}
    if kind:
        params["kind"] = kind
    return node.get("/api/jobs/estimates", params=params)["jobs"]


@contextlib.contextmanager
def held_ctrl_c():
    """Ctrl-C waits until the block is over: a job the node accepted is always recorded, so cleanup can stop it and
    delete what it made. Outside the main thread (tests) the block simply runs."""
    pending: list[Any] = []
    try:
        previous = signal.signal(signal.SIGINT, lambda *a: pending.append(a))
    except ValueError:  # not the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending:
            raise KeyboardInterrupt


class Runner:
    """Submits the jobs one at a time; `cleanup` deletes every library item they made, whatever happened, and sets
    `cleaned` only once every item was deleted."""

    def __init__(self, node: Node, kind: str, *, timeout: float, log: Any = print) -> None:
        self.node, self.kind, self.timeout, self.log = node, kind, timeout, log
        self.job_ids: list[str] = []
        self.library_ids: list[str] = []
        self.active: Optional[str] = None
        self.cleaned = False

    def submit(self) -> dict[str, Any]:
        """One job, recorded as soon as the node answers: a Ctrl-C during the request waits for the answer."""
        with held_ctrl_c():
            job = self.node.post(SUBMIT[self.kind], json=PROMPTS[self.kind])
            if isinstance(job, dict) and job.get("id"):
                self.active = job["id"]
                self.job_ids.append(job["id"])
        if not isinstance(job, dict) or not job.get("id"):
            raise RuntimeError(f"the node answered without a job id: {str(job)[:200]}")
        return job

    def run(self, count: int) -> None:
        for i in range(count):
            job = self.submit()
            e = job.get("estimate")
            t0 = time.monotonic()
            while job.get("status") not in DONE:
                if time.monotonic() - t0 > self.timeout:
                    raise RuntimeError(f"job {job['id']} took more than {self.timeout:.0f} s")
                time.sleep(1.0)
                job = self.node.get(POLL[self.kind].format(id=job["id"]))
                e = e or job.get("estimate")
            self.active = None
            self._keep(job)
            shown = f"shown {fmt_s(e['low_s'])}-{fmt_s(e['high_s'])}" if e else "no interval yet"
            self.log(f"{i + 1}/{count} {job['id']} {job['status']} in {fmt_s(time.monotonic() - t0)} ({shown})")

    def _keep(self, job: dict[str, Any]) -> None:
        for lib in [job.get("library_id"), *(job.get("library_ids") or [])]:
            if lib and lib not in self.library_ids:
                self.library_ids.append(lib)

    def cleanup(self) -> None:
        self.cleaned = False
        if self.active:  # stopped mid-job (Ctrl-C, an error): stop it, then delete what it made
            try:
                self.node.post(f"/api/jobs/{self.kind}/{self.active}/cancel")
                end = time.monotonic() + 60
                while time.monotonic() < end:
                    job = self.node.get(POLL[self.kind].format(id=self.active))
                    if job.get("status") in DONE:
                        self._keep(job)
                        break
                    time.sleep(1.0)
            except Exception as exc:
                self.log(f"could not stop {self.active}: {exc}")
        for job_id in self.job_ids:  # an item filed under the job's own id (a song, a clip)
            if job_id not in self.library_ids:
                self.library_ids.append(job_id)
        deleted, failed = 0, 0
        for lib in self.library_ids:
            try:
                code = self.node.delete(f"/api/library/{lib}")
                if code < 300:
                    deleted += 1
                elif code != 404:  # 404: nothing was filed under that id
                    failed += 1
                    self.log(f"could not delete library item {lib}: HTTP {code}")
            except Exception as exc:
                failed += 1
                self.log(f"could not delete library item {lib}: {exc}")
        self.log(f"cleanup: {deleted} library item(s) deleted" + (f", {failed} not" if failed else ""))
        self.cleaned = not failed


# -- mock mode: a server with stand-in engines -------------------------------------------------------------------
def serve(home: Path, port: int) -> None:
    """Run inside the child process: the real app in mock mode with stand-in music and video engines."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import uvicorn

    from localmesh.api import create_app
    from localmesh.runtime.gpu_governor import GpuGovernor

    class Tenant:
        def __init__(self, name: str, loaded: bool = False) -> None:
            self.name, self.loaded = name, loaded
            self._cancel = threading.Event()

        def is_loaded(self) -> bool:
            return self.loaded

        def busy(self) -> bool:
            return False

        def release(self) -> None:
            self.loaded = False

        def prepare(self) -> None:
            self.loaded = True

        def cancel(self) -> None:
            self._cancel.set()
            self._cancel = threading.Event()

        def _work(self) -> None:
            if self._cancel.wait(random.uniform(0.8, 1.4)):
                raise RuntimeError("cancelled")

    class Song(Tenant):
        model = "stand-in-song-engine"

        def generate_song(self, body: dict) -> tuple[bytes, str]:
            self._work()
            return b"ID3\x04stand-in-song", "audio/mpeg"

    class Clip(Tenant):
        def generate(self, body: dict) -> bytes:
            self._work()
            return b"\x00\x00\x00\x18ftypmp42stand-in"

        def progress(self) -> float:
            return 0.5

    gov = GpuGovernor({"llm": Tenant("llm", loaded=True), "music": Song("music"), "video": Clip("video")}, "llm",
                      min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=home / ".localmesh" / "sessions.db", governor=gov)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def start_mock(home: Path, port: int) -> subprocess.Popen:
    import httpx

    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home)}
    env.pop("LOCALMESH_TOKEN", None)
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_serve", str(home), str(port)], env=env,
                            cwd=home, stdout=subprocess.DEVNULL, stderr=open(home / "server.log", "ab"))
    end = time.time() + 90
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the mock server exited with code {proc.returncode} (see {home / 'server.log'})")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("the mock server did not answer /health in time")


# -- main ----------------------------------------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_serve"]:
        serve(Path(argv[1]), int(argv[2]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="the node's URL, e.g. http://gpu-node:8000")
    ap.add_argument("--token-file", help="a file holding the node's access token (else LOCALMESH_TOKEN); never printed")
    ap.add_argument("--last", type=int, default=10, help="how many scorable jobs to score (default 10)")
    ap.add_argument("--kind", choices=["image", "video", "music", "part"], help="score only this kind")
    ap.add_argument("--run", choices=["music", "video"], help="first submit --count short real jobs of this kind")
    ap.add_argument("--count", type=int, default=10, help="jobs to submit with --run (default 10)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds one job may take (default 3600)")
    ap.add_argument("--mock", action="store_true", help="start a mock server with stand-in engines (plumbing only)")
    ap.add_argument("--port", type=int, default=18240, help="the mock server's port (18200-18299, default 18240)")
    ap.add_argument("--json", help="also write the scored jobs to this file")
    args = ap.parse_args(argv)
    if not args.mock and not args.base:
        ap.error("--base is required (or --mock)")
    if args.mock and not 18200 <= args.port <= 18299:
        ap.error("--port must be within 18200-18299")

    proc, home, runner = None, None, None
    try:
        if args.mock:
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            home = Path(tempfile.mkdtemp(prefix="gpu-queue-", dir=WORK_ROOT))
            proc = start_mock(home, args.port)
            node, run_kind, count = Node(f"http://127.0.0.1:{args.port}", None), args.run or "music", args.count
            print(f"mock server on port {args.port}: stand-in engines, the numbers say nothing about a real GPU")
        else:
            try:
                token = read_token(args.token_file)
            except OSError as exc:
                print(f"cannot read the token file: {type(exc).__name__}", file=sys.stderr)
                return 2
            node, run_kind, count = Node(args.base, token), args.run, args.count
        ids: Optional[set[str]] = None
        if run_kind:
            runner = Runner(node, run_kind, timeout=args.timeout)
            try:
                runner.run(count)
            finally:
                runner.cleanup()
            ids = set(runner.job_ids)
        kind = run_kind or args.kind
        jobs = fetch_scored(node, max(args.last, count if ids else 0) * 3 + 10, kind)
        if ids is not None:
            listed = {j["id"] for j in jobs}
            # jobs shown no interval are not in the list: the node had fewer than 5 comparable jobs then
            jobs = [j for j in jobs if j["id"] in ids] + [
                {"id": i, "kind": run_kind, "estimate": None} for i in runner.job_ids if i not in listed]
        last = min(args.last, count) if ids is not None else args.last
        result = score(jobs, last)
        report(result, last)
        if args.json:
            Path(args.json).write_text(json.dumps({"inside": result["inside"], "scored": result["n"],
                                                   "met": result["met"], "jobs": result["counted"]}, indent=1),
                                       encoding="utf-8")
        if args.mock:
            ok = len(jobs) == count and result["n"] >= 1
            print(f"mock plumbing: {'ok' if ok else 'FAILED'} ({len(jobs)} job(s), {result['n']} scored)")
            return 0 if ok else 1
        return 0 if result["met"] else 1
    except KeyboardInterrupt:
        if runner is None or not runner.job_ids:
            print("stopped (no job was submitted)", file=sys.stderr)
        elif runner.cleaned:
            print("stopped (the library items made so far were deleted)", file=sys.stderr)
        else:
            print("stopped before the cleanup finished: look in the library for the items of jobs "
                  + (", ".join(runner.job_ids) or "(none recorded)"), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
        if home is not None:
            shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
