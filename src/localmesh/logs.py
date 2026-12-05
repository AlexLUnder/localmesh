"""Logging: one rotating log file per node plus one per model server, so failures can be diagnosed afterwards.

    ~/.localmesh/logs/localmesh.log         LocalMesh itself (rotates at 5 MB, 5 files kept)
    ~/.localmesh/logs/engine-<model>.log    a llama-server's own output, for its whole life (previous run: .1)

The level comes from `--log-level` or LOCALMESH_LOG_LEVEL (default INFO). Modules log with
`logging.getLogger(__name__)`; everything under the "localmesh" logger reaches the file and stderr.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import re
from pathlib import Path
from typing import Optional

from localmesh.runtime.downloader import default_localmesh_dir

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


def logs_dir() -> Path:
    d = default_localmesh_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(level: Optional[str] = None, *, to_file: bool = True) -> Path:
    """Configure the "localmesh" logger once; returns the log file path."""
    global _configured
    path = logs_dir() / "localmesh.log"
    root = logging.getLogger("localmesh")
    lvl = (level or os.environ.get("LOCALMESH_LOG_LEVEL") or "INFO").upper()
    root.setLevel(getattr(logging, lvl, logging.INFO))
    if _configured:
        return path
    fmt = logging.Formatter(_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    if to_file:
        try:
            fh = logging.handlers.RotatingFileHandler(path, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError as exc:  # read-only home, full disk: keep logging to stderr
            root.warning("cannot write %s: %s", path, exc)
    root.propagate = False
    _configured = True
    return path


def engine_log_path(model_id: str) -> Path:
    """Where a model server writes its output; the previous run's log is kept as .1."""
    safe = re.sub(r"[^\w.-]", "_", model_id)[:80] or "model"
    path = logs_dir() / f"engine-{safe}.log"
    if path.exists():
        try:
            os.replace(path, path.with_suffix(".log.1"))
        except OSError:
            pass  # Windows: still open by an old server; it will be truncated instead
    return path
