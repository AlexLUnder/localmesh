"""Built-in LocalMesh self-update checker and safe fast-forward updater.

Two channels: ``stable`` (default) follows the newest release tag (``vX.Y.Z``); ``main`` follows every commit on
``main``. ``LOCALMESH_UPDATE_CHANNEL`` picks the channel; the CLI's ``--channel`` overrides it.
"""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import re
from typing import Any, Optional

import httpx
from pydantic import BaseModel


GITHUB_COMMIT_API = "https://api.github.com/repos/AlexLUnder/localmesh/commits/main"
CHANNELS = ("stable", "main")
_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def update_channel(channel: Optional[str] = None) -> str:
    """The channel to follow: the argument, else LOCALMESH_UPDATE_CHANNEL, else stable."""
    value = (channel or os.environ.get("LOCALMESH_UPDATE_CHANNEL") or "stable").strip().lower()
    return value if value in CHANNELS else "stable"


class AppUpdateStatus(BaseModel):
    """Comparison between local LocalMesh git commit and upstream origin/main."""

    installed_commit: str = ""
    latest_commit: str = ""
    update_available: bool = False
    can_self_update: bool = False
    repo_dir: Optional[str] = None
    channel: str = "stable"
    latest_version: str = ""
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
    """Run git; a missing binary or a timeout becomes a failed result instead of an HTTP 500."""
    cmd = ["git", "-C", str(repo_dir), *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", "git is not installed or not on PATH")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"git {' '.join(args[:1])} timed out after {timeout_s:.0f}s")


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


def _latest_release(target: Path) -> Optional[tuple[str, str]]:
    """Highest ``vX.Y.Z`` tag in the local checkout and the commit it points to."""
    proc = _run_git(target, ["tag", "--list", "v*"], timeout_s=5.0)
    if proc.returncode != 0:
        return None
    versions = [(tuple(int(x) for x in m.groups()), m.group(0)) for m in map(_TAG_RE.match, proc.stdout.split()) if m]
    if not versions:
        return None
    best = max(versions)[1]
    sha = _run_git(target, ["rev-parse", f"{best}^{{commit}}"], timeout_s=3.0)
    if sha.returncode != 0 or not sha.stdout.strip():
        return None
    return best, sha.stdout.strip()


def _is_ancestor(target: Path, older: str, newer: str) -> bool:
    return _run_git(target, ["merge-base", "--is-ancestor", older, newer], timeout_s=5.0).returncode == 0


def _check_stable(target: Path, local_full: str, timeout_s: float) -> AppUpdateStatus:
    """Compare HEAD with the newest release tag (tags fetched from origin first)."""
    local_short = local_full[:7]
    fetched = _run_git(target, ["fetch", "--quiet", "--tags", "origin"], timeout_s=max(timeout_s, 15.0)).returncode == 0
    release = _latest_release(target)
    base: dict[str, Any] = {"installed_commit": local_short, "can_self_update": True, "repo_dir": str(target), "channel": "stable"}
    if release is None:
        msg = "Offline or unable to reach GitHub right now." if not fetched else "No release published yet."
        return AppUpdateStatus(**base, message=msg)
    tag, tag_sha = release
    base.update(latest_commit=tag_sha[:7], latest_version=tag)
    if tag_sha == local_full or _is_ancestor(target, tag_sha, local_full):
        msg = (
            f"LocalMesh is up to date ({tag})."
            if tag_sha == local_full
            else f"This build ({local_short}) is newer than the latest release {tag}."
        )
        return AppUpdateStatus(**base, message=msg)
    if not _is_ancestor(target, local_full, tag_sha):
        base["can_self_update"] = False
        return AppUpdateStatus(
            **base, message=f"Release {tag} is available, but this checkout has local changes on another line: update by hand."
        )
    suffix = "" if fetched else " (offline: last known release)"
    return AppUpdateStatus(**base, update_available=True, message=f"Update available: {local_short} -> {tag}{suffix}")


def check_app_update(
    repo_dir: Optional[Path] = None, *, timeout_s: float = 5.0, channel: Optional[str] = None
) -> AppUpdateStatus:
    """Check whether a newer release (stable channel) or commit on origin/main (main channel) is available."""
    chan = update_channel(channel)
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
    if chan == "stable":
        return _check_stable(target, local_full, timeout_s)

    remote_full = _fetch_latest_commit(target, timeout_s=timeout_s)
    if not remote_full:
        return AppUpdateStatus(
            installed_commit=local_short,
            can_self_update=True,
            repo_dir=str(target),
            channel="main",
            message="Offline or unable to reach GitHub right now.",
        )

    remote_short = remote_full[:7]
    has_update = local_full != remote_full
    msg = f"Update available: {local_short} -> {remote_short}" if has_update else f"LocalMesh is up to date ({local_short})."
    return AppUpdateStatus(
        installed_commit=local_short,
        latest_commit=remote_short,
        update_available=has_update,
        can_self_update=True,
        repo_dir=str(target),
        channel="main",
        message=msg,
    )


def _fast_forward(target: Path, chan: str) -> tuple[bool, str]:
    """Move HEAD forward only: to the newest release tag (stable) or origin/main (main)."""
    if chan == "main":
        proc = _run_git(target, ["pull", "--ff-only", "origin", "main"], timeout_s=45.0)
        return proc.returncode == 0, (proc.stderr or proc.stdout or "git pull failed").strip()[-300:]
    fetch = _run_git(target, ["fetch", "--quiet", "--tags", "origin"], timeout_s=45.0)
    if fetch.returncode != 0:
        return False, (fetch.stderr or "git fetch failed").strip()[-300:]
    release = _latest_release(target)
    if release is None:
        return False, "no release tag found"
    tag, tag_sha = release
    head = _run_git(target, ["rev-parse", "HEAD"], timeout_s=3.0).stdout.strip()
    if head and (head == tag_sha or _is_ancestor(target, tag_sha, head)):
        return True, ""  # already at or past the release: nothing to move
    proc = _run_git(target, ["merge", "--ff-only", tag], timeout_s=45.0)
    return proc.returncode == 0, (proc.stderr or proc.stdout or f"cannot fast-forward to {tag}").strip()[-300:]


def apply_app_update(repo_dir: Optional[Path] = None, *, channel: Optional[str] = None) -> AppUpdateApplyResult:
    """Safely fast-forward LocalMesh (newest release, or origin/main) and refresh editable package metadata."""
    chan = update_channel(channel)
    target = repo_dir or detect_repo_dir()
    if target is None:
        return AppUpdateApplyResult(
            updated=False,
            message="Git checkout not found. Re-run the installer script to update.",
        )

    before_proc = _run_git(target, ["rev-parse", "--short", "HEAD"], timeout_s=3.0)
    prev_sha = before_proc.stdout.strip() if before_proc.returncode == 0 else ""

    ok, err = _fast_forward(target, chan)
    if not ok:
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

    # Editable install: code changes only need a restart. Reinstall ONLY when packaging changed
    # (dependencies, entry points, package data), never blindly while the server is running.
    changed = _run_git(target, ["diff", "--name-only", prev_sha, new_sha], timeout_s=10.0)
    packaging_changed = changed.returncode != 0 or any(
        line.strip() in {"pyproject.toml", "setup.py", "setup.cfg"} for line in (changed.stdout or "").splitlines()
    )
    if not packaging_changed:
        return AppUpdateApplyResult(
            updated=True,
            previous_commit=prev_sha,
            current_commit=new_sha,
            restart_required=True,
            message=f"Updated {prev_sha} -> {new_sha}. Restart LocalMesh and refresh your browser.",
        )

    reinstall_cmd = f'"{sys.executable}" -m pip install -e "{target}"'
    if os.name == "nt":
        # Windows locks the running localmesh.exe: pip would uninstall the package and fail to write it back,
        # leaving "No module named 'localmesh'". The reinstall must happen with LocalMesh stopped.
        return AppUpdateApplyResult(
            updated=True,
            previous_commit=prev_sha,
            current_commit=new_sha,
            restart_required=True,
            message=(
                f"Updated {prev_sha} -> {new_sha}. Dependencies changed: stop LocalMesh, run {reinstall_cmd}, "
                "then start LocalMesh again."
            ),
        )

    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(target), "-q"],  # with deps: new ones must install
        capture_output=True,
        text=True,
        timeout=600.0,
        check=False,
    )
    check = subprocess.run(
        [sys.executable, "-c", "import localmesh, localmesh.api"], capture_output=True, text=True, timeout=60.0, check=False
    )
    if proc.returncode != 0 or check.returncode != 0:
        err = (proc.stderr or check.stderr or "").strip()[-300:]
        return AppUpdateApplyResult(
            updated=True,
            previous_commit=prev_sha,
            current_commit=new_sha,
            restart_required=True,
            message=f"Updated {prev_sha} -> {new_sha}, but reinstalling dependencies failed: {err}. Run {reinstall_cmd} before restarting.",
        )
    return AppUpdateApplyResult(
        updated=True,
        previous_commit=prev_sha,
        current_commit=new_sha,
        restart_required=True,
        message=f"Updated {prev_sha} -> {new_sha} (dependencies refreshed). Restart LocalMesh and refresh your browser.",
    )
