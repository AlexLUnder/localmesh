"""Per-generation metrics: what ran, on which model, how fast, and what failed.

Every model call goes through the pool, which reports here (local llama-server, external server, MLX).
Steps a mesh peer ran are reported by the pipeline's caller with source="peer". Kept in SQLite next to
the sessions DB so speed regressions, fallbacks and errors can be read back without re-testing by hand.
"""

from __future__ import annotations

import sqlite3
import statistics
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from localmesh.runtime.downloader import default_localmesh_dir

RETENTION_DAYS = 90


def default_metrics_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "metrics.db"


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MetricsStore:
    """Append-only generation log with small aggregate queries. Recording never raises."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or default_metrics_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS generations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'local',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    ttft_ms REAL NOT NULL DEFAULT 0,
                    total_ms REAL NOT NULL DEFAULT 0,
                    tokens_per_second REAL NOT NULL DEFAULT 0,
                    load_ms REAL NOT NULL DEFAULT 0,
                    wait_ms REAL NOT NULL DEFAULT 0,
                    ok INTEGER NOT NULL DEFAULT 1,
                    error TEXT NOT NULL DEFAULT '',
                    notice TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS generations_ts ON generations(ts);
                """
            )
            conn.execute("DELETE FROM generations WHERE ts < ?", (_iso(datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)),))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def record(
        self,
        *,
        model_id: str,
        role: str = "",
        source: str = "local",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: float = 0.0,
        total_ms: float = 0.0,
        tokens_per_second: float = 0.0,
        load_ms: float = 0.0,
        wait_ms: float = 0.0,
        ok: bool = True,
        error: str = "",
        notice: str = "",
    ) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO generations (ts, model_id, role, source, prompt_tokens, completion_tokens, ttft_ms, "
                    "total_ms, tokens_per_second, load_ms, wait_ms, ok, error, notice) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        _iso(datetime.now(timezone.utc)), model_id, role, source, int(prompt_tokens), int(completion_tokens),
                        float(ttft_ms), float(total_ms), float(tokens_per_second), float(load_ms), float(wait_ms),
                        1 if ok else 0, str(error)[:500], str(notice)[:500],
                    ),
                )
        except sqlite3.Error:
            pass  # metrics must never break a generation

    def summary(self, *, hours: float = 24.0) -> dict:
        """Per-model aggregates over the last `hours`, plus the latest errors and notices (fallbacks, fixes)."""
        since = _iso(datetime.now(timezone.utc) - timedelta(hours=hours))
        try:
            with self._connect() as conn:
                rows = [dict(r) for r in conn.execute("SELECT * FROM generations WHERE ts >= ? ORDER BY id", (since,))]
        except sqlite3.Error:
            rows = []
        by_model: dict[tuple[str, str], list[dict]] = {}
        for r in rows:
            by_model.setdefault((r["model_id"], r["source"]), []).append(r)

        def med(values: list[float]) -> float:
            vals = [v for v in values if v > 0]
            return round(statistics.median(vals), 1) if vals else 0.0

        models = []
        for (model_id, source), items in sorted(by_model.items(), key=lambda kv: -len(kv[1])):
            good = [i for i in items if i["ok"]]
            models.append(
                {
                    "model_id": model_id,
                    "source": source,
                    "generations": len(items),
                    "errors": len(items) - len(good),
                    "tokens_per_second_median": med([i["tokens_per_second"] for i in good]),
                    "ttft_ms_median": med([i["ttft_ms"] for i in good]),
                    "wait_ms_median": med([i["wait_ms"] for i in good]),
                    "load_ms_median": med([i["load_ms"] for i in good]),
                    "prompt_tokens": sum(i["prompt_tokens"] for i in good),
                    "completion_tokens": sum(i["completion_tokens"] for i in good),
                    "last": items[-1]["ts"],
                }
            )
        problems = [
            {"ts": r["ts"], "model_id": r["model_id"], "role": r["role"], "error": r["error"], "notice": r["notice"]}
            for r in rows
            if not r["ok"] or r["notice"]
        ][-20:]
        return {"hours": hours, "since": since, "generations": len(rows), "models": models, "problems": problems}
