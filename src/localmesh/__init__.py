"""LocalMesh: Hardware-aware orchestrator for specialized open-weight local AI models."""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path

__version__ = "0.10.0"


@functools.lru_cache(maxsize=1)
def build_info() -> dict:
    """The version plus, for a git checkout, the commit: a bug report then identifies the exact build."""
    commit, dirty = None, False
    repo = Path(__file__).resolve().parents[2]
    if (repo / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                                    text=True, timeout=3).stdout.strip() or None
            dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                        capture_output=True, text=True, timeout=3).stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    label = __version__ + (f"+{commit}" if commit else "") + ("-dirty" if dirty else "")
    return {"version": __version__, "commit": commit, "dirty": dirty, "label": label}

from localmesh import _ssl_cache as _ssl_cache  # noqa: E402,F401  (certificates loaded once: Windows paid 0.3 s per HTTP client)
