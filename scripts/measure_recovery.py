"""Measure recovery after a disconnect, a reload and a restart (1.0 threshold "Recovery", docs/PLAN_1.0.md).

    python scripts/measure_recovery.py [--cycles 20] [--port 18220] [--keep]

Runs `--cycles` cycles against a real LocalMesh server process in mock mode, with a temporary home under
~/.cache/lm-measure (never ~/.localmesh). The cycles take turns:

* disconnect: a chat answer is streamed, the client drops the connection after the first words, then "reloads":
  a second client follows the run with /api/run/status and reads the chat once it is over;
* chat restart: the server is stopped while an answer is streaming; after the restart the run is listed as
  interrupted, the chat holds the question and its answer marked as interrupted (empty after SIGKILL, the words
  written so far after SIGTERM), and the client sends the question again once: it replaces that exchange;
* song restart: a long song is being composed when the server is stopped (SIGKILL or SIGTERM in turn); after the
  restart the client resubmits with its Idempotency-Key (no second job), the job is "interrupted" and retryable,
  Retry is pressed from two clients and the song is composed exactly once.

After every cycle, from a second client and from the files on disk: no duplicate jobs (one row per id, one retry
per interrupted job, no second job for a resubmitted key), no duplicate or empty turns, no orphan
results (every library item complete, owned by a completed job, no leftover .tmp folders; every completed song
in the library), and the final state readable from a second client. Prints N/20 and exits 1 below 20/20.

What is simulated, and said so in the output: the mock model writes its answer word by word with a short pause
(so a disconnect and a restart can land mid-answer), and the song engine is a stand-in that waits a few seconds
and returns a few bytes, like the fakes in tests/test_job_log.py. Everything else is the product's code: the
routes, the job log, the chat store, the library and the reconciliation at startup. Not covered here: a phone
going to sleep (a real device), and real GPU engines (owner checks in docs/PROGRESS.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import httpx

WORK_ROOT = Path.home() / ".cache" / "lm-measure"
TOKEN_DELAY_S = 0.06
SONG_SECONDS = 6.0


# -- the server process ------------------------------------------------------------------------------------
def serve(home: Path, port: int) -> None:
    """Run inside the child process: the real app in mock mode, a slow mock model and a stand-in song engine."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import uvicorn

    from localmesh.api import create_app
    from localmesh.runtime import backend as backend_mod
    from localmesh.runtime.gpu_governor import GpuGovernor

    calls = home / "song_calls.log"
    original = backend_mod.MockBackend.generate

    def slow_generate(self, model, system_prompt, user_prompt, **kw):
        on_token = kw.get("on_token")
        if on_token is not None:
            def paced(tok, _cb=on_token):
                time.sleep(TOKEN_DELAY_S)
                _cb(tok)
            kw["on_token"] = paced
        return original(self, model, system_prompt, user_prompt, **kw)

    backend_mod.MockBackend.generate = slow_generate

    class Tenant:
        def __init__(self, name: str, loaded: bool = False) -> None:
            self.name, self.loaded = name, loaded

        def is_loaded(self) -> bool:
            return self.loaded

        def busy(self) -> bool:
            return False

        def release(self) -> None:
            self.loaded = False

        def prepare(self) -> None:
            self.loaded = True

    class SongEngine(Tenant):
        model = "stand-in-song-engine"

        def __init__(self) -> None:
            super().__init__("music")
            self._cancel = threading.Event()

        def generate_song(self, body):
            with calls.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"pid": os.getpid(), "caption": body.get("caption")}) + "\n")
            if self._cancel.wait(SONG_SECONDS):
                raise RuntimeError("cancelled")
            return b"ID3\x04stand-in-song", "audio/mpeg"

        def cancel(self):
            self._cancel.set()
            self._cancel = threading.Event()

    gov = GpuGovernor({"llm": Tenant("llm", loaded=True), "music": SongEngine()}, "llm", min_default_s=0,
                      quiet_s=0, log=lambda m: None, background=False)
    data = home / ".localmesh"
    app = create_app(mock=True, db_path=data / "sessions.db", governor=gov)

    def plan(prompt: str) -> dict:
        return {"title": prompt[:40], "caption": prompt, "lyrics": "[Instrumental]", "language": "en",
                "duration": 30}

    app.state.ctx.music_writer = plan
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


class Server:
    def __init__(self, home: Path, port: int) -> None:
        self.home, self.port = home, port
        self.base = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None
        self.restarts = 0

    def start(self) -> float:
        env = {**os.environ, "HOME": str(self.home), "USERPROFILE": str(self.home)}
        cmd = [sys.executable, str(Path(__file__).resolve()), "_serve", str(self.home), str(self.port)]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, env=env, cwd=self.home, stdout=subprocess.DEVNULL,
                                     stderr=open(self.home / "server.log", "ab"))
        end = time.time() + 90
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited with code {self.proc.returncode} (see server.log)")
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    return time.perf_counter() - t0
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise RuntimeError("the server did not answer /health in time")

    def stop(self, hard: bool) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        self.proc.send_signal(signal.SIGKILL if hard else signal.SIGTERM)
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def restart(self, hard: bool) -> float:
        self.stop(hard)
        self.restarts += 1
        return self.start()


# -- checks ------------------------------------------------------------------------------------------------
class Cycle:
    def __init__(self, n: int, kind: str) -> None:
        self.n, self.kind = n, kind
        self.problems: list[str] = []
        self.notes: list[str] = []

    def check(self, ok: bool, what: str) -> bool:
        if not ok:
            self.problems.append(what)
        return ok


def jobs_rows(home: Path) -> list[dict]:
    db = home / ".localmesh" / "jobs.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM jobs")]


def idem_rows(home: Path) -> list[dict]:
    db = home / ".localmesh" / "jobs.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM idempotency")]


def song_calls(home: Path) -> list[dict]:
    p = home / "song_calls.log"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def settled_rows(home: Path, timeout: float = 5.0) -> list[dict]:
    """The job log once no job is queued or running: the "done" event reaches the client a few milliseconds
    before the run's row is marked completed, so a read right after it can still see "running"."""
    end = time.time() + timeout
    rows = jobs_rows(home)
    while time.time() < end and any(r["state"] in ("queued", "running") for r in rows):
        time.sleep(0.05)
        rows = jobs_rows(home)
    return rows


def global_checks(c: Cycle, home: Path, client2: httpx.Client) -> None:
    """No duplicate jobs, no orphan results, every chat readable from a second client without doubled turns."""
    rows = settled_rows(home)
    ids = [r["id"] for r in rows]
    c.check(len(ids) == len(set(ids)), "a job id appears twice in the job log")
    retry_of = [r["retry_of"] for r in rows if r.get("retry_of")]
    c.check(len(retry_of) == len(set(retry_of)), "an interrupted job was retried twice")
    c.check(not [r for r in rows if r["state"] in ("queued", "running")],
            f"jobs left running: {[r['id'] for r in rows if r['state'] in ('queued', 'running')]}")
    keys = [(r["kind"], r["key"]) for r in idem_rows(home)]
    c.check(len(keys) == len(set(keys)), "an idempotency key maps to two jobs")
    by_id = {r["id"]: r for r in rows}
    lib = home / ".localmesh" / "library"
    items = [d for d in lib.iterdir() if d.is_dir()] if lib.is_dir() else []
    c.check(not [d for d in items if d.name.startswith(".tmp-")], "a half-written library item (.tmp-) was left")
    for d in items:
        if d.name.startswith("."):
            continue
        meta_p = d / "meta.json"
        if not c.check(meta_p.is_file(), f"library item {d.name} has no meta.json (orphan files)"):
            continue
        meta = json.loads(meta_p.read_text())
        c.check(all((d / f).is_file() for f in meta.get("files", [])), f"library item {d.name} misses a file")
        owner = by_id.get(d.name)
        c.check(owner is not None and owner["state"] == "completed",
                f"library item {d.name} has no completed job (orphan result)")
    for r in rows:
        if r["kind"] == "music" and r["state"] == "completed":
            c.check((lib / r["id"] / "meta.json").is_file(), f"completed song {r['id']} is not in the library")
        if r["kind"] == "music" and r["state"] == "interrupted":
            c.check(not (lib / r["id"]).exists(), f"interrupted song {r['id']} left a result")
    # every chat, read from the second client: no two identical assistant turns in a row, no empty answer
    sessions = client2.get("/api/sessions", params={"limit": 200}).json()["sessions"]
    for s in sessions:
        msgs = client2.get(f"/api/sessions/{s['session_id']}").json()["messages"]
        for a, b in zip(msgs, msgs[1:]):
            c.check(not (a["role"] == b["role"] == "assistant" and a["content"] == b["content"]),
                    f"chat {s['session_id']}: the same assistant turn twice")
            c.check(not (a["role"] == b["role"] == "user" and a["content"] == b["content"]),
                    f"chat {s['session_id']}: the same question twice")
        c.check(all((m.get("content") or "").strip() for m in msgs), f"chat {s['session_id']}: an empty message")


def stream_some(base: str, sid: str, prompt: str, tokens: int) -> str:
    """Start an answer, read `tokens` token events, then drop the connection. Returns the request id."""
    with httpx.Client(base_url=base, timeout=30) as client1:
        with client1.stream("POST", "/api/run/stream", json={"prompt": prompt, "session_id": sid}) as r:
            if r.status_code != 200:
                raise RuntimeError(f"/api/run/stream answered {r.status_code}")
            rid = r.headers.get("x-request-id", "")
            seen = 0
            for line in r.iter_lines():
                if line.startswith("event: token"):
                    seen += 1
                    if seen >= tokens:
                        break
                if line.startswith("event: done"):
                    raise RuntimeError("the answer ended before the disconnect: raise the mock delay")
    return rid


def wait_status(client: httpx.Client, sid: str, timeout: float = 60) -> dict:
    end = time.time() + timeout
    st: dict = {}
    while time.time() < end:
        st = client.get(f"/api/run/status/{sid}").json()
        if st.get("status") not in ("running",) and st.get("saved") is not None:
            return st
        if st.get("status") in ("idle", "error", "cancelled"):
            return st
        time.sleep(0.1)
    return st


def chat_once(client: httpx.Client, sid: str, prompt: str) -> None:
    with client.stream("POST", "/api/run/stream", json={"prompt": prompt, "session_id": sid}, timeout=120) as r:
        for _ in r.iter_lines():
            pass


def cycle_disconnect(c: Cycle, srv: Server, client2: httpx.Client) -> None:
    sid = f"disc-{c.n:02d}-{uuid.uuid4().hex[:6]}"
    prompt = f"Explain how a lighthouse works, cycle {c.n}"
    rid = stream_some(srv.base, sid, prompt, tokens=3)
    st = wait_status(client2, sid)  # the second client follows the run that the first one left
    c.check(st.get("status") == "done", f"the run did not finish after the disconnect: {st.get('status')}")
    c.check(st.get("request_id") == rid, "the second client sees another run")
    c.check(bool(st.get("saved")), f"the answer was not saved: {st.get('save_error')}")
    # the first client comes back (reload): one question, one whole answer, the same on both clients
    with httpx.Client(base_url=srv.base, timeout=30) as client1:
        msgs = client1.get(f"/api/sessions/{sid}").json()["messages"]
    msgs2 = client2.get(f"/api/sessions/{sid}").json()["messages"]
    c.check([m["role"] for m in msgs] == ["user", "assistant"], f"roles after reload: {[m['role'] for m in msgs]}")
    c.check(msgs == msgs2, "the two clients see different chats")
    c.check(bool(msgs) and msgs[-1]["content"].strip() == (st.get("final_answer") or "").strip(),
            "the saved answer is not the whole streamed answer")
    chats = [r for r in settled_rows(srv.home) if r["kind"] == "chat" and r["session_id"] == sid]
    c.check(len(chats) == 1 and chats[0]["state"] == "completed", f"chat jobs: {[r['state'] for r in chats]}")


def cycle_chat_restart(c: Cycle, srv: Server, client2: httpx.Client) -> None:
    sid = f"chatrs-{c.n:02d}-{uuid.uuid4().hex[:6]}"
    prompt = f"Write a short note about mountain rivers, cycle {c.n}"
    hard = c.n % 2 == 0
    stream_some(srv.base, sid, prompt, tokens=4)
    srv.restart(hard=hard)
    c.notes.append(f"restart with {'SIGKILL' if hard else 'SIGTERM'} while the answer was streaming")
    jobs = client2.get("/api/jobs").json()["jobs"]
    entry = next((j for j in jobs if j.get("session_id") == sid and j["kind"] == "chat"), None)
    c.check(entry is not None and entry["status"] == "interrupted" and not entry["retryable"],
            f"the cut answer in Activity: {entry and (entry['status'], entry['retryable'])}")
    r = client2.get(f"/api/sessions/{sid}")
    before = r.json()["messages"] if r.status_code == 200 else []
    # the question is kept from the start of its run, with its answer marked as interrupted: empty after SIGKILL
    # (nothing more is written), the words written so far after SIGTERM (LocalMesh marks it as it stops)
    c.check([(m["role"], m["content"] if m["role"] == "user" else None) for m in before]
            == [("user", prompt), ("assistant", None)],
            f"the chat after the restart: {[(m['role'], m['content'][:30]) for m in before]}")
    mark = before[-1] if before else {}
    cut = (mark.get("telemetry") or {}).get("interrupted") or {}
    c.check(cut.get("reason") == "restart", f"the answer is not marked as interrupted by the restart: {cut}")
    c.check(not mark.get("in_progress"), "the interrupted answer is shown as still being written")
    if hard:
        c.check(not (mark.get("content") or "").strip(), f"SIGKILL left text in the mark: {mark.get('content')!r}")
    else:
        c.check(bool((mark.get("content") or "").strip()), "SIGTERM did not keep the words written so far")
    c.notes.append(f"kept: the question and an interrupted mark ({len(mark.get('content') or '')} chars written)")
    # the person sends it again from the chat (Retry), once: it takes the interrupted exchange's place
    with httpx.Client(base_url=srv.base, timeout=30) as client1:
        chat_once(client1, sid, prompt)
    msgs = client2.get(f"/api/sessions/{sid}").json()["messages"]
    c.check([m["role"] for m in msgs] == ["user", "assistant"]
            and msgs[0]["content"] == prompt and bool((msgs[1]["content"] or "").strip())
            and not (msgs[1].get("telemetry") or {}).get("interrupted"),
            f"after sending again (one question, one complete answer): {[m['role'] for m in msgs]}")
    chats = [r for r in settled_rows(srv.home) if r["kind"] == "chat" and r["session_id"] == sid]
    c.check(sorted(r["state"] for r in chats) == ["completed", "interrupted"], f"chat jobs: {[r['state'] for r in chats]}")


def wait_music(client: httpx.Client, mid: str, states: tuple[str, ...], timeout: float = 60) -> dict:
    end = time.time() + timeout
    snap: dict = {}
    while time.time() < end:
        snap = client.get(f"/api/music/{mid}").json()
        if snap.get("status") in states:
            return snap
        time.sleep(0.1)
    return snap


def cycle_song_restart(c: Cycle, srv: Server, client2: httpx.Client) -> None:
    sid = f"song-{c.n:02d}-{uuid.uuid4().hex[:6]}"
    prompt = f"calm piano by the sea, take {c.n}"
    key = uuid.uuid4().hex
    hard = c.n % 2 == 1
    calls_before = len(song_calls(srv.home))
    with httpx.Client(base_url=srv.base, timeout=30) as client1:
        body = {"prompt": prompt, "session_id": sid}
        r = client1.post("/api/music", json=body, headers={"Idempotency-Key": key})
        if not c.check(r.status_code == 200, f"POST /api/music answered {r.status_code}: {r.text[:200]}"):
            return
        mid = r.json()["id"]
        snap = wait_music(client1, mid, ("in_progress", "completed", "failed"))
        c.check(snap.get("status") == "in_progress", f"the song was not composing before the restart: {snap.get('status')}")
    srv.restart(hard=hard)
    c.notes.append(f"restart with {'SIGKILL' if hard else 'SIGTERM'} while the song was being composed")
    with httpx.Client(base_url=srv.base, timeout=30) as client1:
        # the first client did not see an answer and sends the same request again with its key
        again = client1.post("/api/music", json=body, headers={"Idempotency-Key": key})
        c.check(again.status_code in (200, 409) and again.json().get("id", mid) == mid,
                f"the resubmitted key started another job: {again.status_code} {again.text[:160]}")
        entry = next((j for j in client2.get("/api/jobs").json()["jobs"] if j["id"] == mid), None)
        c.check(entry is not None and entry["status"] == "interrupted" and entry["retryable"],
                f"the song in Activity after the restart: {entry and (entry['status'], entry['retryable'])}")
        msgs = client2.get(f"/api/sessions/{sid}").json()["messages"]
        c.check([m["role"] for m in msgs] == ["user", "assistant"] and "interrupted" in msgs[-1]["content"],
                f"the chat after the restart: {[m['role'] for m in msgs]}")
        # Retry pressed on both devices
        r1 = client1.post(f"/api/jobs/music/{mid}/retry")
        r2 = client2.post(f"/api/jobs/music/{mid}/retry")
        if not c.check(r1.status_code == 200 and r2.status_code == 200, f"Retry: {r1.status_code} {r2.status_code}"):
            return
        new_id = r1.json()["id"]
        c.check(r2.json()["id"] == new_id and r2.json().get("existing") is True, "the second Retry started a job")
        done = wait_music(client2, new_id, ("completed", "failed", "cancelled"))
        c.check(done.get("status") == "completed", f"the retried song: {done.get('status')} {done.get('error')}")
        end = time.time() + 10
        while time.time() < end:  # the result is written in the chat just after the job completes
            msgs = client2.get(f"/api/sessions/{sid}").json()["messages"]
            if len(msgs) >= 3:
                break
            time.sleep(0.1)
        roles = [m["role"] for m in msgs]
        c.check(roles == ["user", "assistant", "assistant"], f"the chat after Retry: {roles}")
        c.check(msgs == client1.get(f"/api/sessions/{sid}").json()["messages"], "the two clients see different chats")
    calls = song_calls(srv.home)[calls_before:]
    c.check(len(calls) == 2, f"the song engine was called {len(calls)} times (expected 1 before and 1 after)")
    rows = [r for r in jobs_rows(srv.home) if r["kind"] == "music" and r["session_id"] == sid]
    c.check(sorted((r["id"], r["state"]) for r in rows) == sorted([(mid, "interrupted"), (new_id, "completed")]),
            f"song jobs of this chat: {[(r['id'], r['state']) for r in rows]}")


CYCLES = (("disconnect", cycle_disconnect), ("chat restart", cycle_chat_restart), ("song restart", cycle_song_restart))


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "_serve":
        serve(Path(sys.argv[2]), int(sys.argv[3]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--port", type=int, default=18220)
    ap.add_argument("--keep", action="store_true", help="keep the temporary home (its path is printed)")
    args = ap.parse_args()
    if not 18200 <= args.port <= 18299:
        print("--port must be in 18200-18299", file=sys.stderr)
        return 2
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="recovery-", dir=WORK_ROOT))
    (home / ".localmesh").mkdir()
    srv = Server(home, args.port)
    results: list[Cycle] = []
    try:
        first = srv.start()
        print(f"Server up in {first:.1f} s (mock mode, temporary home)", flush=True)
        print(f"Simulated: the mock model pauses {TOKEN_DELAY_S * 1000:.0f} ms per word; the song engine is a "
              f"stand-in that takes {SONG_SECONDS:.0f} s. Not simulated: a phone going to sleep, real GPU engines.")
        with httpx.Client(base_url=srv.base, timeout=30) as client2:
            for n in range(1, args.cycles + 1):
                kind, fn = CYCLES[(n - 1) % len(CYCLES)]
                c = Cycle(n, kind)
                t0 = time.perf_counter()
                try:
                    fn(c, srv, client2)
                    global_checks(c, home, client2)
                except Exception as exc:  # a crash of the harness or the server counts as a failed cycle
                    c.problems.append(f"{type(exc).__name__}: {exc}")
                    if srv.proc is None or srv.proc.poll() is not None:
                        srv.start()
                results.append(c)
                mark = "ok  " if not c.problems else "FAIL"
                extra = "; ".join(c.notes)
                print(f"  {n:2d} {mark} {kind:13s} {time.perf_counter() - t0:5.1f} s"
                      + (f"  ({extra})" if extra else ""), flush=True)
                for p in c.problems:
                    print(f"       - {p}", flush=True)
        passed = sum(1 for c in results if not c.problems)
        print()
        print(f"Recovery: {passed}/{len(results)} cycles without duplicate jobs, duplicate turns or orphan "
              f"results ({srv.restarts} server restarts)")
        for kind, _fn in CYCLES:
            ks = [c for c in results if c.kind == kind]
            print(f"  {kind:13s} {sum(1 for c in ks if not c.problems)}/{len(ks)}")
        print(f"Result: {'PASS' if passed == len(results) else 'MISS'}")
        return 0 if passed == len(results) else 1
    finally:
        srv.stop(hard=False)
        if args.keep:
            print(f"Home kept at {home}")
        else:
            shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
