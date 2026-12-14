"""The job log: every long job (images, videos, songs, printable parts, answers being written) survives a restart.

Jobs run in this process and live in memory (the route modules' dicts keep their API shape). Each state change is
also written here, in `~/.localmesh/jobs.db` (its own SQLite file, WAL), so that after a restart LocalMesh knows
what was going on:

* a job left queued or running by a LocalMesh process that is gone becomes **interrupted**; Activity lists it with
  "Retry", which sends the stored request through its normal route again (and so through the GPU governor);
* a job owned by another LocalMesh process that is still alive (two servers sharing one home) is left alone;
* worker processes and foreign programs are only reported: nothing here kills, adopts or unlocks anything.

A job's owner is the app instance that ran it. Each instance holds an OS file lock on `jobs.d/<instance>.lock`
next to the database for as long as it runs (flock on POSIX, msvcrt on Windows; the OS drops it when the process
dies, whatever the clock does): if the reconciliation can take that lock, the owner is gone. The pid and the
process start time are kept as a secondary signal for when the lock file cannot be checked.

Writes go through one background writer thread with its own connection: a caller (a route, the governor, the
chat run registry) only queues them and never waits on SQLite while holding a lock. Reads flush the queue first.

What is stored is what the UI already shows: the request's fields needed to send it again (never reference images,
tokens or other secrets), result references (library ids), the error, timestamps.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from localmesh.storage import estimates as _est

_log = logging.getLogger("localmesh.jobs")

#: PRAGMA user_version of jobs.db; each version only adds tables or columns
SCHEMA_VERSION = 6

#: states that need a live worker; the others are over
ACTIVE_STATES = frozenset({"queued", "running"})
FINISHED_STATES = frozenset({"completed", "failed", "cancelled", "interrupted"})

#: how long a resubmit key keeps answering with its job (double tap, reconnect, Retry pressed twice)
IDEMPOTENCY_TTL_S = 24 * 3600

#: Stop: requested -> stopped (the worker or the process confirmed it) or stop_failed (with the reason)
STOP_REQUESTED, STOPPED, STOP_FAILED = "stop_requested", "stopped", "stop_failed"
#: seconds to wait for the confirmation before saying the stop failed (an image being drawn finishes first)
STOP_CONFIRM_S = {"image": 300.0, "chat": 60.0}
STOP_CONFIRM_DEFAULT_S = 120.0
STOP_NO_CONFIRMATION = "No confirmation from the worker after {s} s: the job is still running."
STOP_TOO_LATE = "The job finished before it could stop."
STOP_ERROR_FIRST = "The job ended with an error before it could stop."

#: the timed phases of a job (#147), in their usual order
PHASES = ("forward", "prompt", "queue", "gpu_switch", "load", "generate", "transfer", "save")
#: estimates (D12): at least MIN_SAMPLES comparable finished jobs, the newest WINDOW of them, the phases they cover
ESTIMATE_MIN_RUNS = _est.MIN_SAMPLES
ESTIMATE_WINDOW = _est.WINDOW
ESTIMATE_LEFT_OUT = _est.NOT_COVERED
#: a job that waited for a GPU lent to another program is not a sample (D12)
LENT_DETAIL = "GPU lent to"

#: a copy from another node that an earlier run of LocalMesh did not finish (#151): Retry copy starts it again
STALE_COPY = "LocalMesh stopped while copying the result."
INTERRUPTED_ERROR = "LocalMesh stopped while this job was running (a restart or a crash)."

#: rows kept: the newest finished jobs, never one that is still active
KEEP_ROWS = 500
KEEP_DAYS = 30

#: each kind's own status words, as job log states
_STATE_MAP: dict[str, dict[str, str]] = {
    "image": {},
    "video": {"in_progress": "running"},
    "music": {"writing": "running", "in_progress": "running"},
    "part": {"pending": "queued", "done": "completed"},
    "chat": {"done": "completed", "error": "failed"},
}

#: app instances alive in this process (several apps can share a process: tests, embedders)
_LIVE: "weakref.WeakValueDictionary[str, JobLog]" = weakref.WeakValueDictionary()


#: each kind's own status words for a log state, for the pollers of a job of an earlier run
_KIND_STATUS: dict[str, dict[str, str]] = {
    "video": {"running": "in_progress"},
    "music": {"running": "in_progress"},
    "part": {"queued": "pending", "completed": "done"},
    "chat": {"completed": "done", "failed": "error"},
}


def kind_status(kind: str, state: str, phase: str = "") -> str:
    """A log state in the words of the kind's own API (music still writing its lyrics is "writing")."""
    if kind == "music" and state == "running" and phase in ("writing", "prompt"):
        return "writing"
    return _KIND_STATUS.get(kind, {}).get(state, state)


def _try_lock(fh: Any) -> bool:
    """Take an exclusive, non-blocking OS lock on an open file: True when taken (the OS frees it with the process)."""
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def default_jobs_path() -> Path:
    from localmesh.runtime.downloader import default_localmesh_dir

    return default_localmesh_dir() / "jobs.db"


def job_state(kind: str, status: Any) -> str:
    """A kind's status ("in_progress", "done", "pending") as a job log state."""
    s = str(status or "queued")
    return _STATE_MAP.get(kind, {}).get(s, s)


def process_started(pid: Optional[int] = None) -> Optional[float]:
    """When a process started (seconds since the epoch), or None when it is gone or cannot be read."""
    try:
        import psutil

        return float(psutil.Process(os.getpid() if pid is None else pid).create_time())
    except Exception:
        return None


def process_alive(pid: Optional[int], started: Optional[float]) -> Optional[bool]:
    """True when `pid` is the same process that started at `started`, False when it is gone (or the pid now belongs
    to a newer process), None when it cannot be told (no permission to look). Works on Windows and POSIX (psutil)."""
    if not pid:
        return False
    try:
        import psutil
    except ImportError:  # psutil is a dependency; without it only "is the pid there" can be told
        return _pid_exists_fallback(int(pid))
    try:
        proc = psutil.Process(int(pid))
        if started is None:
            return True
        return abs(float(proc.create_time()) - float(started)) < 2.0
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return None
    except Exception:
        return None


def _pid_exists_fallback(pid: int) -> Optional[bool]:
    if os.name == "nt":
        return None
    try:
        os.kill(pid, 0)  # signal 0: no signal is sent, only the existence is checked
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return None


class JobLog:
    """Write-through log of long jobs. Every method is thread-safe and writing never raises (a full disk must not
    fail the job): errors are logged."""

    def __init__(self, path: Optional[Path] = None, *, node: str = "", clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path) if path is not None else default_jobs_path()
        self.node = node
        self.clock = clock
        self.instance = uuid.uuid4().hex[:16]
        self.pid = os.getpid()
        self.started = process_started()
        self.closed = False
        self.last_reconcile: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._q: "queue.Queue[Optional[tuple[str, tuple]]]" = queue.Queue()
        self._writer: Optional[threading.Thread] = None
        self._lock_fh: Any = None
        conn: Optional[sqlite3.Connection] = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=2.0, check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=2000")
            self._migrate(conn)
            self._conn = conn
        except (sqlite3.Error, OSError):
            _log.exception("the job log %s cannot be opened: jobs are kept in memory only", self.path)
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
        if self._conn is not None:
            self._take_instance_lock()
            self._writer = threading.Thread(target=self._write_loop, name="job-log-writer", daemon=True)
            self._writer.start()
        _LIVE[self.instance] = self

    # -- the instance lock: held while this app runs, so a later start can tell it is gone ----------
    @property
    def lock_dir(self) -> Path:
        return self.path.parent / "jobs.d"

    def _take_instance_lock(self) -> None:
        try:
            self.lock_dir.mkdir(parents=True, exist_ok=True)
            fh = open(self.lock_dir / f"{self.instance}.lock", "a+b")
            if _try_lock(fh):
                self._lock_fh = fh
            else:
                fh.close()
        except OSError:
            _log.exception("job log: the instance lock cannot be taken (liveness falls back to pids)")

    def instance_alive(self, instance: str) -> Optional[bool]:
        """True while the instance holds its lock, False once it is gone (its lock can be taken, or no lock file),
        None when it cannot be told (the lock file cannot be opened)."""
        if instance == self.instance:
            return True
        path = self.lock_dir / f"{instance}.lock"
        if not path.exists():
            return False
        try:
            with open(path, "a+b") as fh:
                if not _try_lock(fh):
                    return True
                _unlock(fh)
            return False
        except OSError:
            return None

    def _drop_dead_locks(self) -> None:
        """Lock files of instances that are gone (taken here, then removed: they are LocalMesh's own files)."""
        try:
            paths = list(self.lock_dir.glob("*.lock"))
        except OSError:
            return
        for path in paths:
            if path.stem == self.instance:
                continue
            try:
                with open(path, "a+b") as fh:
                    if not _try_lock(fh):
                        continue
                    _unlock(fh)
                path.unlink()
            except OSError:
                continue

    # -- the writer thread -----------------------------------------------------------------------
    def _write_loop(self) -> None:
        conn = None
        try:
            conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout=10000")
        except sqlite3.Error:
            _log.exception("job log: the writer cannot open %s", self.path)
        while True:
            item = self._q.get()
            try:
                if item is None:
                    break
                if conn is not None:
                    try:
                        conn.execute(item[0], item[1])
                    except sqlite3.Error:
                        _log.exception("job log: %s failed", item[0].split(None, 2)[:2])
            finally:
                self._q.task_done()
        if conn is not None:
            conn.close()

    def _write(self, sql: str, args: Iterable[Any] = ()) -> None:
        """Queue a write (never blocks on SQLite)."""
        if self.closed or self._writer is None:
            return
        self._q.put((sql, tuple(args)))

    def flush(self) -> None:
        """Wait until the queued writes are in the database."""
        if self._writer is not None and self._writer.is_alive() and threading.current_thread() is not self._writer:
            self._q.join()

    # -- schema --------------------------------------------------------------------------------
    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Additive only: a missing file starts empty, an older one gets the new tables/columns."""
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version < 1:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        state TEXT NOT NULL,
                        phase TEXT NOT NULL DEFAULT '',
                        node TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL DEFAULT '',
                        session_id TEXT,
                        request TEXT NOT NULL DEFAULT '{}',
                        retryable INTEGER NOT NULL DEFAULT 0,
                        not_retryable_reason TEXT NOT NULL DEFAULT '',
                        result TEXT NOT NULL DEFAULT '{}',
                        error TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        finished_at REAL,
                        owner_pid INTEGER,
                        owner_started REAL,
                        owner_instance TEXT NOT NULL DEFAULT '',
                        worker_pid INTEGER,
                        worker_started REAL,
                        retry_of TEXT,
                        retried_by TEXT
                    )""")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state)")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_created ON jobs (created_at)")
            if version < 2:
                # resubmit keys (#146) and the stop state of each job
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS idempotency (
                        kind TEXT NOT NULL,
                        key TEXT NOT NULL,
                        job_id TEXT NOT NULL,
                        body_hash TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        PRIMARY KEY (kind, key)
                    )""")
                conn.execute("CREATE INDEX IF NOT EXISTS idempotency_job ON idempotency (job_id)")
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
                for col in ("stop_state", "stop_reason"):
                    if col not in cols:
                        conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
            if version < 3:
                # timed phases (#147): one row per phase of a job, and the parameters bucket estimates compare
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS job_phases (
                        job_id TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        phase TEXT NOT NULL,
                        detail TEXT NOT NULL DEFAULT '',
                        started_at REAL NOT NULL,
                        ended_at REAL,
                        duration_s REAL,
                        PRIMARY KEY (job_id, seq)
                    )""")
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
                if "bucket" not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN bucket TEXT NOT NULL DEFAULT ''")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_bucket ON jobs (kind, bucket, state)")
            if version <= 4:
                # (<= 4: a jobs.db opened by a pre-release build of #151 is at 4 without "origin"; both checks are cheap)
                # media jobs forwarded to another node (#151): {peer, remote_id, limited, copy, copy_error, ...}
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
                if "forward" not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN forward TEXT NOT NULL DEFAULT ''")
                # who asked for it when it was not the owner: "peer:<device id>" for a node forwarding it here
                if "origin" not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN origin TEXT NOT NULL DEFAULT ''")
            if version < 5:
                # the estimate shown when the job started (D12), kept so it can be scored against the real time
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
                if "estimate" not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN estimate TEXT NOT NULL DEFAULT ''")
            if version < 6:
                # the job waited for a GPU lent to another program (D12): not a sample for estimates. A flag on the
                # job, because the queue phase's detail is overwritten when what it waits for changes
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
                if "lent" not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN lent INTEGER NOT NULL DEFAULT 0")
            if version < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def _exec(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        """A synchronous statement (reads, startup work): the queued writes land first."""
        self.flush()
        with self._lock:
            if self._conn is None:
                return []
            try:
                return self._conn.execute(sql, tuple(args)).fetchall()
            except sqlite3.Error:
                _log.exception("job log: %s failed", sql.split(None, 2)[:2])
                return []

    # -- writing -------------------------------------------------------------------------------
    def create(self, job_id: str, kind: str, *, state: str = "queued", phase: str = "", title: str = "",
               session_id: Optional[str] = None, request: Optional[dict] = None, retryable: bool = False,
               not_retryable_reason: str = "", created_at: Optional[float] = None, bucket: str = "",
               origin: Optional[str] = None) -> None:
        """A new job of this instance. `origin`: who asked when it was not the owner ("peer:<device id>")."""
        if self.closed:
            return
        now = self.clock()
        self._write(
            """INSERT OR REPLACE INTO jobs (id, kind, state, phase, node, title, session_id, request, retryable,
               not_retryable_reason, created_at, updated_at, owner_pid, owner_started, owner_instance, bucket, origin)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, kind, state, phase, self.node, (title or "")[:200], session_id,
             json.dumps(request or {}, ensure_ascii=False, default=str), int(bool(retryable)), not_retryable_reason,
             float(created_at or now), now, self.pid, self.started, self.instance, bucket, origin or ""))

    def update(self, job_id: str, **fields: Any) -> None:
        """Changed fields of a job (state, phase, title, error, result, worker_pid, ...)."""
        if self.closed or not fields:
            return
        cols = {"state", "phase", "title", "error", "result", "worker_pid", "worker_started", "retried_by",
                "retry_of", "finished_at", "session_id", "stop_state", "stop_reason", "bucket", "forward", "estimate",
                "lent"}
        sets, args = [], []
        for k, v in fields.items():
            if k not in cols:
                continue
            if k == "result":
                v = json.dumps(v or {}, ensure_ascii=False, default=str)
            elif k in ("forward", "estimate"):
                v = json.dumps(v, ensure_ascii=False, default=str) if v else ""
            elif k == "title":
                v = (v or "")[:200]
            elif k == "error":
                v = "" if v is None else str(v)[:1000]
            sets.append(f"{k} = ?")
            args.append(v)
        if "state" in fields and fields["state"] in FINISHED_STATES and "finished_at" not in fields:
            sets.append("finished_at = COALESCE(finished_at, ?)")
            args.append(self.clock())
        if not sets:
            return
        sets.append("updated_at = ?")
        args.append(self.clock())
        self._write(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*args, job_id))

    def set_worker(self, job_id: str, pid: Optional[int]) -> None:
        """The worker process LocalMesh started for this job (e.g. the video worker), for the reconciliation report."""
        if pid:
            self.update(job_id, worker_pid=int(pid), worker_started=process_started(int(pid)))

    def _count(self, sql: str, args: Iterable[Any]) -> int:
        self.flush()
        with self._lock:
            if self._conn is None:
                return 0
            try:
                return int(self._conn.execute(sql, tuple(args)).rowcount)
            except sqlite3.Error:
                _log.exception("job log: %s failed", sql.split(None, 2)[:2])
                return 0

    def claim_retry(self, old_id: str, token: str) -> bool:
        """Mark a job as being retried, only if nobody did (one conditional UPDATE: safe across processes)."""
        return self._count("UPDATE jobs SET retried_by = ? WHERE id = ? AND retried_by IS NULL", (token, old_id)) == 1

    def release_retry(self, old_id: str, token: str) -> None:
        """The retry did not start a job: Retry is offered again."""
        self._count("UPDATE jobs SET retried_by = NULL WHERE id = ? AND retried_by = ?", (old_id, token))

    def link_retry(self, old_id: str, new_id: str) -> None:
        self.update(old_id, retried_by=new_id)
        self.update(new_id, retry_of=old_id)

    # -- timed phases ---------------------------------------------------------------------------
    def phase_start(self, job_id: str, phase: str, detail: str, at: float, seq: int) -> None:
        """Phase `seq` of a job begins (the caller closed the previous one)."""
        if self.closed:
            return
        self._write("INSERT OR REPLACE INTO job_phases (job_id, seq, phase, detail, started_at) VALUES (?, ?, ?, ?, ?)",
                    (job_id, seq, phase, (detail or "")[:300], at))
        self._write("UPDATE jobs SET phase = ?, updated_at = ? WHERE id = ?", (phase, at, job_id))

    def phase_detail(self, job_id: str, seq: int, detail: str) -> None:
        """What a running phase waits for changed (e.g. the GPU's holder)."""
        if not self.closed:
            self._write("UPDATE job_phases SET detail = ? WHERE job_id = ? AND seq = ?", ((detail or "")[:300], job_id, seq))

    def phase_end(self, job_id: str, seq: int, at: float, duration_s: Optional[float] = None) -> None:
        """Phase `seq` ended at `at`; `duration_s` measured on a monotonic clock (a wall-clock step does not
        change it), else the difference of the wall times."""
        if self.closed:
            return
        if duration_s is None:
            self._write("UPDATE job_phases SET ended_at = ?, duration_s = ROUND(? - started_at, 3) "
                        "WHERE job_id = ? AND seq = ? AND ended_at IS NULL", (at, at, job_id, seq))
        else:
            self._write("UPDATE job_phases SET ended_at = ?, duration_s = ? WHERE job_id = ? AND seq = ? AND ended_at IS NULL",
                        (at, round(max(0.0, duration_s), 3), job_id, seq))

    def phases(self, job_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._exec("SELECT phase, detail, started_at, ended_at, duration_s FROM job_phases "
                                            "WHERE job_id = ? ORDER BY seq", (job_id,))]

    def samples(self, kind: str, bucket: str) -> list[float]:
        """Seconds each of the newest comparable jobs took (same kind and settings bucket), newest first: completed,
        never stopped, every phase measured (none missing, none left open), none that waited for a GPU lent to
        another program (the job's `lent` flag, set by PhaseClock; the phase detail too, for older rows); only the
        phases an estimate covers (D12)."""
        if not bucket:
            return []
        left_out = ",".join("?" * len(ESTIMATE_LEFT_OUT))
        rows = self._exec(
            f"""SELECT j.id, SUM(CASE WHEN p.phase NOT IN ({left_out}) THEN p.duration_s ELSE 0 END) AS active_s,
                      SUM(CASE WHEN p.ended_at IS NULL OR p.duration_s IS NULL THEN 1 ELSE 0 END) AS open_phases,
                      SUM(CASE WHEN p.detail LIKE ? THEN 1 ELSE 0 END) AS lent, COUNT(p.seq) AS n
               FROM jobs j JOIN job_phases p ON p.job_id = j.id
               WHERE j.kind = ? AND j.bucket = ? AND j.state = 'completed' AND j.stop_state = '' AND j.lent = 0
               GROUP BY j.id HAVING COUNT(p.seq) = MAX(p.seq) + 1
               ORDER BY COALESCE(j.finished_at, j.created_at) DESC LIMIT ?""",
            (*ESTIMATE_LEFT_OUT, LENT_DETAIL + "%", kind, bucket, ESTIMATE_WINDOW * 2))
        runs = [float(r["active_s"]) for r in rows
                if r["n"] and not r["open_phases"] and not r["lent"] and (r["active_s"] or 0) > 0]
        return runs[:ESTIMATE_WINDOW]

    def estimate(self, kind: str, bucket: str) -> Optional[dict[str, Any]]:
        """How long a job of this kind and settings bucket usually takes once it has the GPU (D12): the 10th to the
        90th percentile of the newest comparable jobs, rounded to friendly values. The wait for the GPU and the
        prompt writing are left out (they depend on other jobs and on the chat model). None with fewer than
        ESTIMATE_MIN_RUNS comparable jobs: no number is ever made up."""
        est = _est.interval(self.samples(kind, bucket))
        return {**est, "covers": "render"} if est else None

    def scored(self, limit: int = 10, kind: Optional[str] = None) -> list[dict[str, Any]]:
        """The newest finished jobs that were shown an estimate, with what they really took in its terms and whether
        that fell inside (for scripts/measure_gpu_queue.py). A job that failed, was stopped or was interrupted is
        listed with `took_s` None: there is no real time to score."""
        args: list[Any] = [*sorted(FINISHED_STATES)]
        where = f"estimate != '' AND state IN ({','.join('?' * len(FINISHED_STATES))})"
        if kind:
            where += " AND kind = ?"
            args.append(kind)
        rows = self._exec(f"SELECT * FROM jobs WHERE {where} ORDER BY COALESCE(finished_at, created_at) DESC LIMIT ?",
                          (*args, max(1, min(int(limit), 500))))
        out = []
        for r in rows:
            row = self._row(r)
            est = row.get("estimate") or None
            took = None
            if row["state"] == "completed" and not row.get("stop_state"):
                took = _est.took(self.phases(row["id"]), (est or {}).get("covers") or "render")
            out.append({"id": row["id"], "kind": row["kind"], "bucket": row.get("bucket") or "", "state": row["state"],
                        "created_at": row.get("created_at"), "finished_at": row.get("finished_at"), "estimate": est,
                        "took_s": took, "inside": _est.inside(est, took)})
        return out

    # -- resubmit keys --------------------------------------------------------------------------
    def key_job(self, kind: str, key: str) -> Optional[tuple[str, str]]:
        """(job id, hash of its request) a resubmit key started within IDEMPOTENCY_TTL_S, or None."""
        rows = self._exec("SELECT job_id, body_hash FROM idempotency WHERE kind = ? AND key = ? AND created_at >= ?",
                          (kind, key, self.clock() - IDEMPOTENCY_TTL_S))
        return (str(rows[0]["job_id"]), str(rows[0]["body_hash"] or "")) if rows else None

    def claim_key(self, kind: str, key: str, job_id: str, body_hash: str = "") -> None:
        """Remember which job this key started, and for which request (expired keys are dropped first). The caller
        holds its own lock between key_job() and claim_key(), so two submits with one key cannot both start a job."""
        if self.closed:
            return
        self._exec("DELETE FROM idempotency WHERE created_at < ?", (self.clock() - IDEMPOTENCY_TTL_S,))
        self._exec("INSERT OR REPLACE INTO idempotency (kind, key, job_id, body_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                   (kind, key, job_id, body_hash, self.clock()))

    def drop_keys(self, job_id: str) -> None:
        """A job that failed does not hold its key: sending the same request again starts a new job."""
        self._write("DELETE FROM idempotency WHERE job_id = ?", (job_id,))

    def close(self) -> None:
        """This app instance is over (shutdown): queued writes land, its lock is released (its jobs count as gone
        for the next start), later writes are dropped."""
        if self._writer is not None and self._writer.is_alive():
            self._q.put(None)
            self._writer.join(timeout=10)
        with self._lock:
            self.closed = True
            _LIVE.pop(self.instance, None)
            if self._lock_fh is not None:
                _unlock(self._lock_fh)
                try:
                    self._lock_fh.close()
                    (self.lock_dir / f"{self.instance}.lock").unlink()
                except OSError:
                    pass
                self._lock_fh = None
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    # -- reading -------------------------------------------------------------------------------
    @staticmethod
    def _row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        for k in ("request", "result", "forward"):
            try:
                d[k] = json.loads(d.get(k) or "{}")
            except ValueError:
                d[k] = {}
        try:
            d["estimate"] = json.loads(d["estimate"]) if d.get("estimate") else None
        except ValueError:
            d["estimate"] = None
        d["retryable"] = bool(d.get("retryable"))
        return d

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        rows = self._exec("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._row(rows[0]) if rows else None

    def active(self, kind: str) -> list[dict[str, Any]]:
        """The jobs of a kind still queued or running (any instance, forwarded ones included)."""
        marks = ",".join("?" * len(ACTIVE_STATES))
        rows = self._exec(f"SELECT * FROM jobs WHERE kind = ? AND state IN ({marks})", (kind, *sorted(ACTIVE_STATES)))
        return [self._row(r) for r in rows]

    def earlier(self, limit: int = 30) -> list[dict[str, Any]]:
        """Jobs of earlier runs (other instances) that are over, newest first: what Activity shows after a restart.
        Every interrupted job that can still be retried is in it (however old); finished answers are not (their
        chat has them), so they cannot push an interrupted video out of the list."""
        retry = self._exec("SELECT * FROM jobs WHERE owner_instance != ? AND state = 'interrupted' AND retryable = 1 "
                           "AND retried_by IS NULL ORDER BY created_at DESC LIMIT 100", (self.instance,))
        ids = [r["id"] for r in retry]
        marks = ",".join("?" * len(FINISHED_STATES))
        skip = ",".join("?" * len(ids)) or "''"
        others = self._exec(
            f"SELECT * FROM jobs WHERE owner_instance != ? AND state IN ({marks}) "
            "AND NOT (kind = 'chat' AND state != 'interrupted') "
            f"AND id NOT IN ({skip}) ORDER BY created_at DESC LIMIT ?",
            (self.instance, *sorted(FINISHED_STATES), *ids, int(limit)))
        rows = [self._row(r) for r in (*retry, *others)]
        rows.sort(key=lambda r: r.get("created_at") or 0, reverse=True)
        return rows

    # -- after a restart -----------------------------------------------------------------------
    def owner_alive(self, row: dict[str, Any]) -> Optional[bool]:
        """Whether the LocalMesh that owns this job still runs: True, False, or None when it cannot be told."""
        inst = row.get("owner_instance") or ""
        if inst == self.instance:
            return True
        if inst:
            held = self.instance_alive(inst)  # the OS lock: not fooled by a clock step or a reused pid
            if held is not None:
                return held
        # secondary signal, only when the lock cannot be checked: the pid and its start time
        pid, started = row.get("owner_pid"), row.get("owner_started")
        if pid == self.pid:
            return inst in _LIVE  # another app in this same process: alive while it is open
        if started is None:
            return False  # a pid without its start time may belong to anything by now
        return process_alive(pid, started)

    def reconcile(self, foreign: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """At startup: jobs left queued/running whose LocalMesh is gone become interrupted. Nothing is killed; a
        worker process still alive and `foreign` programs (the GPU lock's other holder, leases) are only reported."""
        interrupted: list[str] = []
        forwarded: list[str] = []
        left: list[dict[str, Any]] = []
        workers: list[dict[str, Any]] = []
        marks = ",".join("?" * len(ACTIVE_STATES))
        for r in self._exec(f"SELECT * FROM jobs WHERE state IN ({marks})", sorted(ACTIVE_STATES)):
            row = self._row(r)
            if row["owner_instance"] == self.instance:
                continue
            alive = self.owner_alive(row)
            if alive is False and row.get("forward"):
                # made on another node (#151): this instance takes it over and asks that node again instead of
                # calling it interrupted (the node that renders it did not restart)
                self._exec("UPDATE jobs SET owner_pid = ?, owner_started = ?, owner_instance = ? WHERE id = ?",
                           (self.pid, self.started, self.instance, row["id"]))
                forwarded.append(row["id"])
            elif alive is False:
                self.update(row["id"], state="interrupted", error=INTERRUPTED_ERROR)
                interrupted.append(row["id"])
                if row.get("worker_pid") and process_alive(row["worker_pid"], row.get("worker_started")):
                    workers.append({"job": row["id"], "pid": row["worker_pid"]})
            else:  # a live (or unknowable) owner keeps its job: another LocalMesh may still be working on it
                left.append({"job": row["id"], "owner_pid": row.get("owner_pid"),
                             "why": "its LocalMesh is still running" if alive else "its owner cannot be checked"})
        self._drop_dead_locks()
        self._prune()
        self.last_reconcile = {"at": self.clock(), "interrupted": interrupted, "forwarded": forwarded, "left_running": left,
                               "worker_processes": workers, "foreign": foreign or {}}
        if interrupted:
            _log.info("job log: %d job(s) interrupted by the last stop: %s", len(interrupted), ", ".join(interrupted))
        for w in workers:
            _log.info("job log: worker process %s of interrupted job %s is still running (left alone)", w["pid"], w["job"])
        return self.last_reconcile

    def _prune(self) -> None:
        cutoff = self.clock() - KEEP_DAYS * 86400
        marks = ",".join("?" * len(FINISHED_STATES))
        states = sorted(FINISHED_STATES)
        self._exec(f"DELETE FROM jobs WHERE state IN ({marks}) AND created_at < ?", (*states, cutoff))
        self._exec(f"DELETE FROM jobs WHERE state IN ({marks}) AND id NOT IN "
                   "(SELECT id FROM jobs ORDER BY created_at DESC LIMIT ?)", (*states, KEEP_ROWS))
        self._exec("DELETE FROM job_phases WHERE job_id NOT IN (SELECT id FROM jobs)")  # their job is gone


def running_jobs(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Jobs still queued or running whose LocalMesh is alive, read from the job log without opening it for writing.

    For callers outside a running app (``localmesh update``, the updater): the same liveness rules as
    :meth:`JobLog.owner_alive` (the instance's OS lock first, then pid and start time). A job whose owner cannot be
    told counts as running. A missing or unreadable log means no jobs."""
    db = Path(path) if path is not None else default_jobs_path()
    if not db.exists():
        return []
    marks = ",".join("?" * len(ACTIVE_STATES))
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
        try:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(
                f"SELECT id, kind, state, phase, title, owner_instance, owner_pid, owner_started FROM jobs "
                f"WHERE state IN ({marks})", tuple(sorted(ACTIVE_STATES)))]
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    lock_dir = db.parent / "jobs.d"
    out = []
    for row in rows:
        alive: Optional[bool] = None
        inst = row.get("owner_instance") or ""
        lock = lock_dir / f"{inst}.lock"
        if inst and not lock.exists():
            alive = False
        elif inst:
            try:
                with open(lock, "a+b") as fh:
                    alive = not _try_lock(fh)
                    if not alive:
                        _unlock(fh)
            except OSError:
                alive = None
        if alive is None:
            started = row.get("owner_started")
            alive = False if started is None else process_alive(row.get("owner_pid"), started)
        if alive is not False:
            out.append(row)
    return out


#: keys of a job dict whose change is written through
_WATCHED = frozenset({"status", "error", "library_id", "library_ids", "done", "title", "stop"})


def stop_confirm_s(kind: str) -> float:
    return STOP_CONFIRM_S.get(kind, STOP_CONFIRM_DEFAULT_S)


def resolve_stop(stop: Optional[dict], state: str) -> Optional[dict]:
    """The stop record once the job reached `state` (a job log state), or None when it does not change. Only the
    worker's own end confirms a stop: "cancelled" means it stopped; finishing anyway means the stop failed."""
    if not stop:
        return None
    now = time.time()
    if state == "cancelled" and stop.get("state") != STOPPED:
        return {**stop, "state": STOPPED, "reason": None, "confirmed_at": now}
    if state in ("completed", "failed") and stop.get("state") in (STOP_REQUESTED, STOP_FAILED):
        # finishing anyway decides it, also over an earlier reason (no confirmation in time, a refusal)
        reason = STOP_TOO_LATE if state == "completed" else STOP_ERROR_FIRST
        if stop.get("state") == STOP_FAILED and stop.get("reason") == reason:
            return None
        return {**stop, "state": STOP_FAILED, "reason": reason, "failed_at": now}
    return None


def stop_status(state: str, stop: Optional[dict]) -> str:
    """What Activity shows: the stop state while it matters, else the job's own state."""
    st = (stop or {}).get("state")
    if st == STOPPED or (state == "cancelled" and stop):
        return STOPPED
    if st == STOP_REQUESTED and state in ACTIVE_STATES:
        return STOP_REQUESTED
    if st == STOP_FAILED and state in ACTIVE_STATES:
        return STOP_FAILED
    return state


class JobFinished(RuntimeError):
    """Stop asked for a job that is already over."""


def _error_text(err: Any) -> str:
    if isinstance(err, dict):
        return str(err.get("message") or "")
    return "" if err is None else str(err)


_GUARD = threading.Lock()


class PhaseClock:
    """The timed phases of one job: each start closes the previous phase; durations go to the job log."""

    def __init__(self, log: Optional[JobLog], job_id: str, *, clock: Callable[[], float] = time.time,
                 mono: Callable[[], float] = time.monotonic) -> None:
        self.log = log
        self.job_id = job_id
        self.clock = clock  # wall time: when a phase began, as Activity shows it
        self.mono = mono  # durations: a clock step (NTP, a sleeping laptop) does not stretch or shrink them
        self.items: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.lent = False  # the job waited for a GPU lent to another program (D12): kept on the job, not a sample

    def start(self, phase: str, detail: str = "") -> None:
        with self._lock:
            if not self.lent and str(detail or "").startswith(LENT_DETAIL):
                self.lent = True  # the detail is overwritten when the wait changes: the flag stays
                self._tell(lambda log: log.update(self.job_id, lent=1))
            cur = self.items[-1] if self.items else None
            if cur is not None and "ended_at" not in cur and cur["phase"] == phase:
                if cur.get("detail") != detail:  # same phase, waiting for something else now
                    cur["detail"] = detail
                    self._tell(lambda log: log.phase_detail(self.job_id, len(self.items) - 1, detail))
                return
            now = self.clock()
            self._close(now)
            self.items.append({"phase": phase, "detail": detail, "started_at": now, "_t0": self.mono()})
            self._tell(lambda log: log.phase_start(self.job_id, phase, detail, now, len(self.items) - 1))

    def _tell(self, write: Callable[[JobLog], None]) -> None:
        """A write to the job log: timing a job never fails the job."""
        if self.log is None:
            return
        try:
            write(self.log)
        except Exception as exc:  # pragma: no cover - a full disk, a closed database
            _log.debug("job phase not recorded for %s: %s", self.job_id, exc)

    def end(self) -> None:
        with self._lock:
            self._close(self.clock())

    def _close(self, now: float) -> None:
        cur = self.items[-1] if self.items else None
        if cur is not None and "ended_at" not in cur:
            cur["ended_at"] = now
            cur["duration_s"] = round(max(0.0, self.mono() - cur["_t0"]), 3)
            self._tell(lambda log: log.phase_end(self.job_id, len(self.items) - 1, now, cur["duration_s"]))

    def view(self, *, started_at: Optional[float] = None) -> dict[str, Any]:
        """For Activity: the current phase, what it waits for, seconds in it and in the job, and each phase's time."""
        now, mono = self.clock(), self.mono()
        with self._lock:
            items = [dict(x) for x in self.items]
        cur = items[-1] if items and "ended_at" not in items[-1] else None
        if started_at:
            elapsed: Optional[float] = now - started_at
        else:
            elapsed = (mono - items[0]["_t0"]) if items else None
        return {"phase": cur["phase"] if cur else None, "phase_detail": (cur or {}).get("detail") or None,
                "phase_elapsed_s": round(mono - cur["_t0"]) if cur else None,
                "elapsed_s": round(max(0.0, elapsed)) if elapsed is not None else None,
                "phases": [{"phase": x["phase"], "seconds": round(x.get("duration_s", mono - x["_t0"]), 1),
                            "done": "ended_at" in x} for x in items]}


class StopMixin:
    """Stop: requested, then confirmed by the worker's own end or failed with the reason. Never says "stopped" by
    itself. Used by job dicts (LoggedJob) and the part jobs (objects)."""

    _kind: str

    def _stop_status_value(self) -> Any:
        raise NotImplementedError

    def _stop_value(self) -> Optional[dict]:
        raise NotImplementedError

    def _set_stop(self, rec: dict) -> None:
        raise NotImplementedError

    def _stop_guard(self) -> threading.RLock:
        lock = self.__dict__.get("_stop_lk")
        if lock is None:
            with _GUARD:
                lock = self.__dict__.setdefault("_stop_lk", threading.RLock())
        return lock

    def _cancel_stop_timer(self) -> None:
        timer = self.__dict__.pop("_stop_timer", None)
        if timer is not None:
            timer.cancel()

    def request_stop(self, confirm_s: Optional[float] = None) -> dict:
        """Mark the stop as requested (the caller then signals the worker); without the worker's confirmation
        after `confirm_s` the stop is reported as failed. One confirmation timer per job: a new Stop replaces it."""
        with self._stop_guard():
            if job_state(self._kind, self._stop_status_value()) not in ACTIVE_STATES:
                raise JobFinished("This job has already finished.")
            rec = dict(self._stop_value() or {})
            if rec.get("state") != STOP_REQUESTED:
                self._cancel_stop_timer()
                self._set_stop({"state": STOP_REQUESTED, "requested_at": time.time(), "reason": None})
                wait = stop_confirm_s(self._kind) if confirm_s is None else confirm_s
                timer = threading.Timer(wait, self._stop_timeout, args=(wait,))
                timer.daemon = True
                timer.kwargs = {"timer": timer}
                self.__dict__["_stop_timer"] = timer
                timer.start()
            return dict(self._stop_value() or {})

    def stop_failed(self, reason: str) -> None:
        """The worker refused or could not be reached: the job goes on, and the user is told why."""
        with self._stop_guard():
            rec = self._stop_value() or {}
            if rec.get("state") == STOP_REQUESTED:
                self._cancel_stop_timer()
                self._set_stop({**rec, "state": STOP_FAILED, "reason": reason, "failed_at": time.time()})

    def _stop_timeout(self, waited: float, timer: Any = None) -> None:
        with self._stop_guard():
            if timer is not None and self.__dict__.get("_stop_timer") is not timer:
                return  # replaced by a newer Stop, or the stop was resolved
            if job_state(self._kind, self._stop_status_value()) in ACTIVE_STATES:
                self.stop_failed(STOP_NO_CONFIRMATION.format(s=int(waited)))

    def _stop_resolved(self, state: str) -> None:
        """The job reached `state`: settle the stop (stopped, or failed because it finished anyway)."""
        with self._stop_guard():
            resolved = resolve_stop(self._stop_value(), state)
            if resolved is not None:
                self._cancel_stop_timer()
                self._store_stop(resolved)

    def _store_stop(self, rec: dict) -> None:
        """Set the stop record without starting another change notification."""
        raise NotImplementedError


class LoggedJob(StopMixin, dict):
    """A job dict (the shape the routes, the UI and media_chat use) whose state changes are written to the log."""

    def __init__(self, data: dict, *, log: Optional[JobLog], kind: str) -> None:
        super().__init__(data)
        self._log = log
        self._kind = kind
        self._phases = PhaseClock(log, str(data.get("id") or ""))
        self._bucket = ""  # the parameters bucket estimates compare (set by the route)
        self._origin: Optional[str] = None  # the node that started it when it was not the owner (#151)

    def set_bucket(self, bucket: str) -> None:
        self._bucket = bucket
        if self._log is not None:
            self._log.update(str(self["id"]), bucket=bucket)

    def set_estimate(self, est: Optional[dict[str, Any]]) -> None:
        """The estimate shown for this job (D12), kept in the job log so it can be scored once the job is over."""
        dict.__setitem__(self, "estimate", est)
        if self._log is not None and est is not None:
            self._log.update(str(self["id"]), estimate=est)

    def phase(self, name: str, detail: str = "") -> None:
        """The job enters a timed phase (prompt, queue, gpu_switch, load, generate, transfer, save)."""
        if self._phases.log is None:
            self._phases.log = self._log
        self._phases.start(name, detail)

    def phases_view(self) -> dict[str, Any]:
        return self._phases.view()

    def __setitem__(self, key: str, value: Any) -> None:
        changed = key in _WATCHED and self.get(key) != value
        super().__setitem__(key, value)
        if changed:
            self._changed()

    def update(self, *args: Any, **kwargs: Any) -> None:
        before = {k: self.get(k) for k in _WATCHED}
        super().update(*args, **kwargs)
        if any(self.get(k) != v for k, v in before.items()):
            self._changed()

    def _changed(self) -> None:
        state = job_state(self._kind, self.get("status"))
        self._stop_resolved(state)
        if state == "failed" and self._log is not None:
            self._log.drop_keys(str(self["id"]))  # a failed job does not hold its resubmit key
        if state in FINISHED_STATES:
            self._phases.end()  # the last phase ends with the job
        self.sync()

    def _store_stop(self, rec: dict) -> None:
        dict.__setitem__(self, "stop", rec)

    def _stop_status_value(self) -> Any:
        return self.get("status")

    def _stop_value(self) -> Optional[dict]:
        return self.get("stop")

    def _set_stop(self, rec: dict) -> None:
        self["stop"] = rec

    def sync(self) -> None:
        if self._log is None:
            return
        ids = list(self.get("library_ids") or [])
        if self.get("library_id") and self.get("library_id") not in ids:
            ids.append(self.get("library_id"))
        fields: dict[str, Any] = {"state": job_state(self._kind, self.get("status")),
                                  "error": _error_text(self.get("error")), "result": {"library_ids": ids} if ids else {}}
        if self.get("title"):
            fields["title"] = str(self["title"])
        stop = self.get("stop") or {}
        if stop:
            fields.update(stop_state=str(stop.get("state") or ""), stop_reason=str(stop.get("reason") or ""))
        self._log.update(str(self["id"]), **fields)


def snapshot_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """A log row as an Activity entry (/api/jobs)."""
    lib = (row.get("result") or {}).get("library_ids") or []
    stop = {"state": row["stop_state"], "reason": row.get("stop_reason") or None} if row.get("stop_state") else None
    fwd = row.get("forward") or {}
    status = stop_status(row["state"], stop)
    if fwd and row["state"] == "completed" and fwd.get("copy") in ("failed", "copying"):
        # made on the other node, the copy here failed (or an earlier run stopped while copying): never shown as
        # done (#151); Retry copy is offered
        status = "not_copied"
        if fwd.get("copy") == "copying":
            fwd = {**fwd, "copy": "failed", "copy_error": STALE_COPY}
    return {"id": row["id"], "kind": row["kind"], "status": status, "stop": stop,
            "title": row.get("title") or "",
            "created_at": int(row.get("created_at") or 0), "progress": None, "session_id": row.get("session_id"),
            "library_id": lib[0] if lib else None, "error": row.get("error") or None, "earlier": True,
            "retryable": bool(row.get("retryable")) and row["state"] == "interrupted" and not row.get("retried_by"),
            "not_retryable_reason": row.get("not_retryable_reason") or None, "retried_by": row.get("retried_by"),
            "node": (fwd.get("peer") if fwd else None) or row.get("node") or None,
            "forwarded": forward_view(fwd) if fwd else None}


def forward_view(fwd: dict[str, Any]) -> dict[str, Any]:
    """What Activity shows of a forwarded job: the node, its id there, limited (an older node), the copy state."""
    return {k: fwd.get(k) for k in ("peer", "remote_id", "limited", "copy", "copy_error")}
