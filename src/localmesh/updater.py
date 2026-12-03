"""Built-in LocalMesh self-update checker and safe fast-forward updater."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Optional

import httpx
from pydantic import BaseModel


GITHUB_COMMIT_API = "https://api.github.com/repos/AlexLUnder/localmesh/commits/main"


class AppUpdateStatus(BaseModel):
    """Comparison between local LocalMesh git commit and upstream origin/main."""

    installed_commit: str = ""
    latest_commit: str = ""
    update_available: bool = False
    can_self_update: bool = False
    repo_dir: Optional[str] = None
    message: str = ""


class AppUpdateApplyResult(BaseModel):
    """Outcome of applying a fast-forward LocalMesh update."""

    updated: bool
    previous_commit: str = ""
    current_commit: str = ""
    restart_required: bool = False
    message: str = ""


def detect_repo_dir() -> Optional[Path]:
    """Locate the local git checkout of LocalMesh."""
    candidates = [
        Path(__file__).resolve().parents[2],
        Path.home() / ".localmesh" / "app",
    ]
    for p in candidates:
        if (p / ".git").exists():
            return p
    return None


def _run_git(repo_dir: Path, args: list[str], timeout_s: float = 8.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _fetch_latest_commit(repo_dir: Optional[Path], timeout_s: float = 5.0) -> Optional[str]:
    """Resolve upstream main commit hash via git ls-remote, falling back to GitHub REST API."""
    if repo_dir is not None:
        try:
            proc = _run_git(repo_dir, ["ls-remote", "origin", "HEAD"], timeout_s=timeout_s)
            if proc.returncode == 0 and proc.stdout.strip():
                sha = proc.stdout.strip().split()[0]
                if len(sha) >= 7:
                    return sha
        except Exception:
            pass
    try:
        resp = httpx.get(
            GITHUB_COMMIT_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "LocalMesh-Updater"},
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            sha = str(resp.json().get("sha") or "").strip()
            if len(sha) >= 7:
                return sha
    except Exception:
        pass
    return None


def check_app_update(repo_dir: Optional[Path] = None, *, timeout_s: float = 5.0) -> AppUpdateStatus:
    """Check whether a newer commit is available on origin/main."""
    target = repo_dir or detect_repo_dir()
    if target is None:
        return AppUpdateStatus(
            can_self_update=False,
            message="Git checkout not found. Re-run the installer script to update.",
        )

    head_proc = _run_git(target, ["rev-parse", "HEAD"], timeout_s=3.0)
    if head_proc.returncode != 0 or not head_proc.stdout.strip():
        return AppUpdateStatus(
            can_self_update=False,
            repo_dir=str(target),
            message="Could not read local git commit.",
        )
    local_full = head_proc.stdout.strip()
    local_short = local_full[:7]

    remote_full = _fetch_latest_commit(target, timeout_s=timeout_s)
    if not remote_full:
        return AppUpdateStatus(
            installed_commit=local_short,
            can_self_update=True,
            repo_dir=str(target),
            message="Offline or unable to reach GitHub right now.",
        )

    remote_short = remote_full[:7]
    has_update = local_full != remote_full
    msg = (
        f"Update available: {local_short} -> {remote_short}"
        if has_update
        else f"LocalMesh is up to date ({local_short})."
    )
    return AppUpdateStatus(
        installed_commit=local_short,
        latest_commit=remote_short,
        update_available=has_update,
        can_self_update=True,
        repo_dir=str(target),
        message=msg,
    )


def apply_app_update(repo_dir: Optional[Path] = None) -> AppUpdateApplyResult:
    """Safely fast-forward LocalMesh to origin/main and refresh editable package metadata."""
    target = repo_dir or detect_repo_dir()
    if target is None:
        return AppUpdateApplyResult(
            updated=False,
            message="Git checkout not found. Re-run the installer script to update.",
        )

    before_proc = _run_git(target, ["rev-parse", "--short", "HEAD"], timeout_s=3.0)
    prev_sha = before_proc.stdout.strip() if before_proc.returncode == 0 else ""

    pull_proc = _run_git(target, ["pull", "--ff-only", "origin", "main"], timeout_s=45.0)
    if pull_proc.returncode != 0:
        err = (pull_proc.stderr or pull_proc.stdout or "git pull failed").strip()[-300:]
        return AppUpdateApplyResult(
            updated=False,
            previous_commit=prev_sha,
            current_commit=prev_sha,
            message=f"Could not fast-forward update: {err}",
        )

    after_proc = _run_git(target, ["rev-parse", "--short", "HEAD"], timeout_s=3.0)
    new_sha = after_proc.stdout.strip() if after_proc.returncode == 0 else prev_sha

    if new_sha == prev_sha:
        return AppUpdateApplyResult(
            updated=False,
            previous_commit=prev_sha,
            current_commit=new_sha,
            restart_required=False,
            message=f"Already up to date ({new_sha}).",
        )

    # Refresh package metadata / entry points cleanly without network bloat when deps unchanged
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(target), "--no-deps", "-q"],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    return AppUpdateApplyResult(
        updated=True,
        previous_commit=prev_sha,
        current_commit=new_sha,
        restart_required=True,
        message=f"Updated {prev_sha} -> {new_sha}. Restart LocalMesh and refresh your browser.",
    )
