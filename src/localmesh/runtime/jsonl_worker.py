"""A helper process that answers one JSON line per request (Piper voices, Whisper): started once, kept loaded.

Protocol: the process prints ``{"ready": true}`` once loaded, then reads ``{"id", ...}`` lines on stdin and prints
``{"id", ...}`` (or ``{"id", "error"}``) lines on stdout.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from typing import Any, Optional


class WorkerError(RuntimeError):
    pass


class JsonLineWorker:
    def __init__(self, cmd: list[str], name: str, *, ready_timeout: float = 60.0,
                 env: Optional[dict[str, str]] = None) -> None:
        self.name = name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            encoding="utf-8", bufsize=1,
            env={**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8", **(env or {})},
        )
        self.lines: queue.Queue[Optional[dict]] = queue.Queue()
        self.lock = threading.Lock()
        self.next_id = 1
        self.last_used = time.monotonic()
        threading.Thread(target=self._read, name=f"{name}-reader", daemon=True).start()
        first = self._get(ready_timeout)
        if not first or not first.get("ready"):
            self.close()
            raise WorkerError(f"{name} did not start.")

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                self.lines.put(json.loads(line))
            except ValueError:
                continue
        self.lines.put(None)  # the process ended

    def _get(self, timeout: float) -> Optional[dict]:
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def alive(self) -> bool:
        return self.proc.poll() is None

    def request(self, payload: dict[str, Any], timeout: float = 60.0) -> dict:
        """Send one request and wait for its answer (requests are served one at a time)."""
        with self.lock:
            if not self.alive() or self.proc.stdin is None:
                raise WorkerError(f"{self.name} is not running.")
            rid = self.next_id
            self.next_id += 1
            self.proc.stdin.write(json.dumps({**payload, "id": rid}) + "\n")
            self.proc.stdin.flush()
            deadline = time.monotonic() + timeout
            while True:
                msg = self._get(max(0.1, deadline - time.monotonic()))
                if msg is None:
                    self.close()
                    raise WorkerError(f"{self.name} did not answer.")
                if msg.get("id") != rid:
                    continue  # the answer to a request that timed out earlier
                self.last_used = time.monotonic()
                if msg.get("error"):
                    raise WorkerError(f"{self.name}: {msg['error']}")
                return msg

    def close(self) -> None:
        if self.alive():
            self.proc.kill()
