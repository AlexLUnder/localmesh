"""The job log: every long job (images, videos, songs, printable parts, answers being written) survives a restart.

Jobs run in this process and live in memory (the route modules' dicts keep their API shape). Each state change is
also written here, in `~/.localmesh/jobs.db` (its own SQLite file, WAL), so that after a restart LocalMesh knows
what was going on:

* a job left queued or running by a LocalMesh process that is gone becomes **interrupted**; Activity lists it with
  "Retry", which sends the stored request through its normal route again (and so through the GPU governor);
* a job owned by another LocalMesh process that is still alive (two servers sharing one home) is left alone;
* worker processes and foreign programs are only reported: nothing here kills, adopts or unlocks anything.

A job's owner is the LocalMesh process that ran it (pid + the process's start time, so a reused pid does not look
alive) and the app instance inside it (tests and embedders can build several apps in one process).

What is stored is what the UI already shows: the request's fields needed to send it again (never reference images,
tokens or other secrets), result references (library ids), the error, timestamps.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

_log = logging.getLogger("localmesh.jobs")

#: PRAGMA user_version of jobs.db; each version only adds tables or columns
SCHEMA_VERSION = 1

#: states that need a live worker; the others are over
ACTIVE_STATES = frozenset({"queued", "running"})
FINISHED_STATES = frozenset({"completed", "failed", "cancelled", "interrupted"})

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
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=10.0, check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            self._migrate(conn)
            self._conn = conn
        except (sqlite3.Error, OSError):
            _log.exception("the job log %s cannot be opened: jobs are kept in memory only", self.path)
        _LIVE[self.instance] = self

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
            if version < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def _exec(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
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
               not_retryable_reason: str = "", created_at: Optional[float] = None) -> None:
        """A new job of this instance."""
        if self.closed:
            return
        now = self.clock()
        self._exec(
            """INSERT OR REPLACE INTO jobs (id, kind, state, phase, node, title, session_id, request, retryable,
               not_retryable_reason, created_at, updated_at, owner_pid, owner_started, owner_instance)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, kind, state, phase, self.node, (title or "")[:200], session_id,
             json.dumps(request or {}, ensure_ascii=False, default=str), int(bool(retryable)), not_retryable_reason,
             float(created_at or now), now, self.pid, self.started, self.instance))

    def update(self, job_id: str, **fields: Any) -> None:
        """Changed fields of a job (state, phase, title, error, result, worker_pid, ...)."""
        if self.closed or not fields:
            return
        cols = {"state", "phase", "title", "error", "result", "worker_pid", "worker_started", "retried_by",
                "retry_of", "finished_at", "session_id"}
        sets, args = [], []
        for k, v in fields.items():
            if k not in cols:
                continue
            if k == "result":
                v = json.dumps(v or {}, ensure_ascii=False, default=str)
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
        self._exec(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*args, job_id))

    def set_worker(self, job_id: str, pid: Optional[int]) -> None:
        """The worker process LocalMesh started for this job (e.g. the video worker), for the reconciliation report."""
        if pid:
            self.update(job_id, worker_pid=int(pid), worker_started=process_started(int(pid)))

    def link_retry(self, old_id: str, new_id: str) -> None:
        self.update(old_id, retried_by=new_id)
        self.update(new_id, retry_of=old_id)

    def close(self) -> None:
        """This app instance is over (shutdown): its jobs count as gone for the next start, later writes are dropped."""
        with self._lock:
            self.closed = True
            _LIVE.pop(self.instance, None)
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
        for k in ("request", "result"):
            try:
                d[k] = json.loads(d.get(k) or "{}")
            except ValueError:
                d[k] = {}
        d["retryable"] = bool(d.get("retryable"))
        return d

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        rows = self._exec("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._row(rows[0]) if rows else None

    def earlier(self, limit: int = 30) -> list[dict[str, Any]]:
        """Jobs of earlier runs (other instances) that are over, newest first: what Activity shows after a restart."""
        marks = ",".join("?" * len(FINISHED_STATES))
        rows = self._exec(f"SELECT * FROM jobs WHERE owner_instance != ? AND state IN ({marks}) "
                          "ORDER BY created_at DESC LIMIT ?", (self.instance, *sorted(FINISHED_STATES), int(limit)))
        return [self._row(r) for r in rows]

    # -- after a restart -----------------------------------------------------------------------
    def owner_alive(self, row: dict[str, Any]) -> Optional[bool]:
        """Whether the LocalMesh that owns this job still runs: True, False, or None when it cannot be told."""
        inst = row.get("owner_instance") or ""
        if inst == self.instance:
            return True
        pid, started = row.get("owner_pid"), row.get("owner_started")
        if pid == self.pid and (started is None or self.started is None or abs(float(started) - self.started) < 2.0):
            return inst in _LIVE  # another app in this same process: alive while it is open
        return process_alive(pid, started)

    def reconcile(self, foreign: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """At startup: jobs left queued/running whose LocalMesh is gone become interrupted. Nothing is killed; a
        worker process still alive and `foreign` programs (the GPU lock's other holder, leases) are only reported."""
        interrupted: list[str] = []
        left: list[dict[str, Any]] = []
        workers: list[dict[str, Any]] = []
        marks = ",".join("?" * len(ACTIVE_STATES))
        for r in self._exec(f"SELECT * FROM jobs WHERE state IN ({marks})", sorted(ACTIVE_STATES)):
            row = self._row(r)
            if row["owner_instance"] == self.instance:
                continue
            alive = self.owner_alive(row)
            if alive is False:
                self.update(row["id"], state="interrupted", error=INTERRUPTED_ERROR)
                interrupted.append(row["id"])
                if row.get("worker_pid") and process_alive(row["worker_pid"], row.get("worker_started")):
                    workers.append({"job": row["id"], "pid": row["worker_pid"]})
            else:  # a live (or unknowable) owner keeps its job: another LocalMesh may still be working on it
                left.append({"job": row["id"], "owner_pid": row.get("owner_pid"),
                             "why": "its LocalMesh is still running" if alive else "its owner cannot be checked"})
        self._prune()
        self.last_reconcile = {"at": self.clock(), "interrupted": interrupted, "left_running": left,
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


#: keys of a job dict whose change is written through
_WATCHED = frozenset({"status", "error", "library_id", "library_ids", "done", "title"})


def _error_text(err: Any) -> str:
    if isinstance(err, dict):
        return str(err.get("message") or "")
    return "" if err is None else str(err)


class LoggedJob(dict):
    """A job dict (the shape the routes, the UI and media_chat use) whose state changes are written to the log."""

    def __init__(self, data: dict, *, log: Optional[JobLog], kind: str) -> None:
        super().__init__(data)
        self._log = log
        self._kind = kind

    def __setitem__(self, key: str, value: Any) -> None:
        changed = key in _WATCHED and self.get(key) != value
        super().__setitem__(key, value)
        if changed:
            self.sync()

    def update(self, *args: Any, **kwargs: Any) -> None:
        before = {k: self.get(k) for k in _WATCHED}
        super().update(*args, **kwargs)
        if any(self.get(k) != v for k, v in before.items()):
            self.sync()

    def sync(self) -> None:
        if self._log is None:
            return
        ids = list(self.get("library_ids") or [])
        if self.get("library_id") and self.get("library_id") not in ids:
            ids.append(self.get("library_id"))
        fields: dict[str, Any] = {"state": job_state(self._kind, self.get("status")), "phase": str(self.get("status") or ""),
                                  "error": _error_text(self.get("error")), "result": {"library_ids": ids} if ids else {}}
        if self.get("title"):
            fields["title"] = str(self["title"])
        self._log.update(str(self["id"]), **fields)


def snapshot_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """A log row as an Activity entry (/api/jobs)."""
    lib = (row.get("result") or {}).get("library_ids") or []
    return {"id": row["id"], "kind": row["kind"], "status": row["state"], "title": row.get("title") or "",
            "created_at": int(row.get("created_at") or 0), "progress": None, "session_id": row.get("session_id"),
            "library_id": lib[0] if lib else None, "error": row.get("error") or None, "earlier": True,
            "retryable": bool(row.get("retryable")) and row["state"] == "interrupted" and not row.get("retried_by"),
            "not_retryable_reason": row.get("not_retryable_reason") or None, "retried_by": row.get("retried_by"),
            "node": row.get("node") or None}
