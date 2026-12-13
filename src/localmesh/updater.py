"""LocalMesh's one update channel: GitHub releases (decision D10 in docs/DECISIONS.md).

The newest published release (``releases/latest``, a ``vX.Y.Z`` tag) is what every LocalMesh updates to: the in-app
"Check Updates", ``localmesh update`` and the installers. How it is applied depends on how this copy was installed:

* ``git``: a checkout (the one-line installers make one) fast-forwards to the release tag; nothing else is touched.
* ``bundle``: the desktop zip/tarball cannot replace itself while it runs: the user is told which file to download.
* ``pip``: an install from a wheel or a git URL: the user is told the exact ``pip`` command.
* ``docker``: the image is rebuilt from the release: the user is told the commands.

An update is refused while a job (answer, image, video, song, download, export) is still running: the job log says
which ones. User data (``~/.localmesh``: chats, library, models, tokens) is never read or written by the updater.

``LOCALMESH_UPDATE_CHANNEL=main`` (or ``--channel main``) is a developer override for git checkouts only: it follows
every commit on ``main`` instead of releases. It is not a second user channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import re
import subprocess
import sys
from typing import Any, Optional

import httpx
from pydantic import BaseModel

from localmesh import __version__


REPO = "AlexLUnder/localmesh"
RELEASES_LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
GITHUB_COMMIT_API = f"https://api.github.com/repos/{REPO}/commits/main"
#: the desktop bundle each OS downloads from a release (the names the release workflow uploads)
BUNDLE_ASSETS = {"win32": "LocalMesh-windows-x64.zip", "darwin": "LocalMesh-macos-arm64.tar.gz"}
CHANNELS = ("stable", "main")
INSTALL_TYPES = ("git", "bundle", "pip", "docker")
_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_VERSION_RE = re.compile(r"^\s*v?(\d+)\.(\d+)\.(\d+)")
#: git subcommands the updater may run in a checkout; none of them can delete or rewrite files the user made
_GIT_ALLOWED = frozenset({"rev-parse", "fetch", "tag", "merge-base", "ls-remote", "pull", "merge", "diff"})


# -- versions ---------------------------------------------------------------------------------------------------

def _on_windows() -> bool:
    """A seam for tests: patching os.name breaks pathlib on Python 3.11."""
    return os.name == "nt"

def parse_version(text: Any) -> Optional[tuple[int, int, int]]:
    """``v1.2.3``, ``1.2.3``, ``1.2.3+abc1234-dirty`` -> (1, 2, 3); anything else -> None."""
    m = _VERSION_RE.match(str(text or ""))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def is_newer(latest: Any, installed: Any) -> bool:
    """Whether release ``latest`` is newer than ``installed``. Unparsable versions are never "newer"."""
    a, b = parse_version(latest), parse_version(installed)
    return a is not None and b is not None and a > b


def update_channel(channel: Optional[str] = None) -> str:
    """stable (GitHub releases) unless a git checkout's developer asked for main: argument, else env, else stable."""
    value = (channel or os.environ.get("LOCALMESH_UPDATE_CHANNEL") or "stable").strip().lower()
    return value if value in CHANNELS else "stable"


# -- how this copy was installed --------------------------------------------------------------------------------
@dataclass
class InstallInfo:
    type: str  # one of INSTALL_TYPES
    path: Optional[Path] = None  # the checkout (git), the bundle folder (bundle), the package folder (pip/docker)


def detect_install(
    package_dir: Optional[Path] = None, *, frozen: Optional[bool] = None, in_docker: Optional[bool] = None
) -> InstallInfo:
    """How the running LocalMesh was installed. Only the package's own checkout counts as ``git``: updating some
    other checkout would not change the code that runs."""
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    if getattr(sys, "frozen", False) if frozen is None else frozen:
        return InstallInfo("bundle", Path(sys.executable).resolve().parent)
    repo = pkg.parent.parent  # <repo>/src/localmesh
    if (repo / ".git").exists() and (repo / "pyproject.toml").exists():
        return InstallInfo("git", repo)
    if Path("/.dockerenv").exists() if in_docker is None else in_docker:
        return InstallInfo("docker", repo)
    return InstallInfo("pip", pkg)


def detect_repo_dir() -> Optional[Path]:
    """The git checkout this LocalMesh runs from, if any."""
    info = detect_install()
    return info.path if info.type == "git" else None


# -- the release ------------------------------------------------------------------------------------------------
@dataclass
class Release:
    tag: str
    url: str = RELEASES_PAGE
    assets: dict[str, str] = field(default_factory=dict)  # file name -> download URL


def fetch_latest_release(timeout_s: float = 5.0) -> Optional[Release]:
    """The newest published release on GitHub (``releases/latest`` skips drafts and pre-releases), or None offline."""
    try:
        resp = httpx.get(
            RELEASES_LATEST_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "LocalMesh-Updater"},
            timeout=timeout_s,
            follow_redirects=True,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        tag = str(data.get("tag_name") or "").strip()
        if not _TAG_RE.match(tag):
            return None
        assets = {
            str(a.get("name")): str(a.get("browser_download_url"))
            for a in data.get("assets") or []
            if a.get("name") and a.get("browser_download_url")
        }
        return Release(tag=tag, url=str(data.get("html_url") or RELEASES_PAGE), assets=assets)
    except Exception:
        return None


def manual_instructions(info: InstallInfo, release: Optional[Release], platform: Optional[str] = None) -> str:
    """Exactly what the user does to update an install that cannot update itself."""
    tag = release.tag if release else "the newest release"
    page = release.url if release else RELEASES_PAGE
    if info.type == "bundle":
        plat = platform or sys.platform
        asset = BUNDLE_ASSETS.get(plat)
        link = (release.assets.get(asset) if release and asset else None) or page
        what = asset or "the bundle for your system"
        return (
            f"Download {what} ({tag}) from {link}, quit LocalMesh, replace the LocalMesh folder"
            f"{f' ({info.path})' if info.path else ''} with the new one and start it again. "
            "Your chats, library and models are in ~/.localmesh and are kept."
        )
    if info.type == "docker":
        ref = release.tag if release else "<newest tag>"
        return (
            f"In your LocalMesh folder run: git fetch --tags && git checkout {ref} && docker compose up -d --build. "
            "Your data is in the localmesh_data volume and is kept."
        )
    if info.type == "pip":
        ref = f"@{release.tag}" if release else ""
        return (
            f'Stop LocalMesh, then run: "{sys.executable}" -m pip install --upgrade '
            f'"localmesh[data] @ git+https://github.com/{REPO}.git{ref}" and start LocalMesh again. '
            "Your data in ~/.localmesh is kept."
        )
    return "Re-run the installer to update."


# -- status and result ------------------------------------------------------------------------------------------
class AppUpdateStatus(BaseModel):
    """Whether a newer release (or, for a developer on main, a newer commit) is available, and how to get it."""

    installed_commit: str = ""
    installed_version: str = __version__
    latest_commit: str = ""
    latest_version: str = ""
    update_available: bool = False
    can_self_update: bool = False
    install_type: str = "git"
    repo_dir: Optional[str] = None
    channel: str = "stable"
    release_url: str = RELEASES_PAGE
    instructions: str = ""
    message: str = ""


class AppUpdateApplyResult(BaseModel):
    """Outcome of applying an update. ``refused`` says why nothing was done: busy (jobs running) or manual."""

    updated: bool
    previous_commit: str = ""
    current_commit: str = ""
    restart_required: bool = False
    refused: str = ""
    running_jobs: list[dict[str, Any]] = []
    message: str = ""


# -- git --------------------------------------------------------------------------------------------------------
def _run_git(repo_dir: Path, args: list[str], timeout_s: float = 8.0) -> subprocess.CompletedProcess[str]:
    """Run git; a missing binary or a timeout becomes a failed result instead of an HTTP 500."""
    cmd = ["git", "-C", str(repo_dir), *args]
    if not args or args[0] not in _GIT_ALLOWED:
        return subprocess.CompletedProcess(cmd, 2, "", f"git {args[:1]} is not allowed in the updater")
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", "git is not installed or not on PATH")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"git {' '.join(args[:1])} timed out after {timeout_s:.0f}s")


def _fetch_latest_commit(repo_dir: Optional[Path], timeout_s: float = 5.0) -> Optional[str]:
    """Upstream main's commit (developer channel): git ls-remote, falling back to the GitHub REST API."""
    if repo_dir is not None:
        proc = _run_git(repo_dir, ["ls-remote", "origin", "HEAD"], timeout_s=timeout_s)
        if proc.returncode == 0 and proc.stdout.strip():
            sha = proc.stdout.strip().split()[0]
            if len(sha) >= 7:
                return sha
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


def _release_tag(target: Path, preferred: Optional[str], *, allow_local: bool = False) -> Optional[tuple[str, str]]:
    """The tag to update to and its commit: the published release when its tag is in the checkout, otherwise (offline,
    or the API unreachable) the highest local ``vX.Y.Z`` tag."""
    if preferred and _TAG_RE.match(preferred):
        sha = _run_git(target, ["rev-parse", f"{preferred}^{{commit}}"], timeout_s=3.0)
        if sha.returncode == 0 and sha.stdout.strip():
            return preferred, sha.stdout.strip()
    if not allow_local:
        return None  # GitHub gave no published release: a local tag may not be one (release still building, failed)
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


def _check_stable(target: Path, local_full: str, release: Optional[Release]) -> AppUpdateStatus:
    """Compare HEAD with the release tag (tags fetched from origin first)."""
    local_short = local_full[:7]
    fetched = _run_git(target, ["fetch", "--quiet", "--tags", "origin"], timeout_s=15.0).returncode == 0
    found = _release_tag(target, release.tag if release else None, allow_local=True)
    base: dict[str, Any] = {
        "installed_commit": local_short, "can_self_update": True, "repo_dir": str(target), "channel": "stable",
        "install_type": "git", "release_url": release.url if release else RELEASES_PAGE,
    }
    if found is None:
        msg = "Offline or unable to reach GitHub right now." if not fetched else "No release published yet."
        return AppUpdateStatus(**base, message=msg)
    tag, tag_sha = found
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
            **base,
            instructions=f"In {target}: commit or move your changes, then git merge --ff-only {tag}.",
            message=f"Release {tag} is available, but this checkout has local changes on another line: update by hand.",
        )
    suffix = "" if fetched else " (offline: last known release)"
    return AppUpdateStatus(**base, update_available=True, message=f"Update available: {local_short} -> {tag}{suffix}")


def _check_main(target: Path, local_full: str, timeout_s: float) -> AppUpdateStatus:
    local_short = local_full[:7]
    base: dict[str, Any] = {"installed_commit": local_short, "can_self_update": True, "repo_dir": str(target),
                            "channel": "main", "install_type": "git"}
    remote_full = _fetch_latest_commit(target, timeout_s=timeout_s)
    if not remote_full:
        return AppUpdateStatus(**base, message="Offline or unable to reach GitHub right now.")
    has_update = local_full != remote_full
    msg = f"Update available: {local_short} -> {remote_full[:7]}" if has_update else f"LocalMesh is up to date ({local_short})."
    return AppUpdateStatus(**base, latest_commit=remote_full[:7], update_available=has_update, message=msg)


# -- check --------------------------------------------------------------------------------------------------------
_UNSET: Any = object()


def check_app_update(
    repo_dir: Optional[Path] = None,
    *,
    timeout_s: float = 5.0,
    channel: Optional[str] = None,
    install: Optional[InstallInfo] = None,
    release: Any = _UNSET,
) -> AppUpdateStatus:
    """Whether a newer release is available for this install, and whether LocalMesh can apply it itself."""
    info = InstallInfo("git", Path(repo_dir)) if repo_dir is not None else (install or detect_install())
    chan = update_channel(channel) if info.type == "git" else "stable"
    if chan == "main" and info.path is not None:
        head = _run_git(info.path, ["rev-parse", "HEAD"], timeout_s=3.0)
        if head.returncode != 0 or not head.stdout.strip():
            return AppUpdateStatus(repo_dir=str(info.path), message="Could not read local git commit.")
        return _check_main(info.path, head.stdout.strip(), timeout_s)

    rel: Optional[Release] = fetch_latest_release(timeout_s) if release is _UNSET else release
    if info.type == "git" and info.path is not None:
        head = _run_git(info.path, ["rev-parse", "HEAD"], timeout_s=3.0)
        if head.returncode != 0 or not head.stdout.strip():
            return AppUpdateStatus(repo_dir=str(info.path), message="Could not read local git commit.")
        return _check_stable(info.path, head.stdout.strip(), rel)

    base: dict[str, Any] = {"install_type": info.type, "can_self_update": False,
                            "release_url": rel.url if rel else RELEASES_PAGE,
                            "instructions": manual_instructions(info, rel)}
    if rel is None:
        return AppUpdateStatus(**base, message="Offline or unable to reach GitHub right now.")
    base["latest_version"] = rel.tag
    if not is_newer(rel.tag, __version__):
        return AppUpdateStatus(**base, message=f"LocalMesh is up to date ({rel.tag}).")
    return AppUpdateStatus(**base, update_available=True,
                           message=f"Update available: {__version__} -> {rel.tag}. {base['instructions']}")


# -- apply --------------------------------------------------------------------------------------------------------
def _fast_forward(target: Path, chan: str) -> tuple[bool, str]:
    """Move HEAD forward only: to the release tag (stable) or origin/main (main)."""
    if chan == "main":
        proc = _run_git(target, ["pull", "--ff-only", "origin", "main"], timeout_s=45.0)
        return proc.returncode == 0, (proc.stderr or proc.stdout or "git pull failed").strip()[-300:]
    fetch = _run_git(target, ["fetch", "--quiet", "--tags", "origin"], timeout_s=45.0)
    if fetch.returncode != 0:
        return False, (fetch.stderr or "git fetch failed").strip()[-300:]
    rel = fetch_latest_release()
    found = _release_tag(target, rel.tag if rel else None)
    if found is None:
        return False, "no release tag found"
    tag, tag_sha = found
    head = _run_git(target, ["rev-parse", "HEAD"], timeout_s=3.0).stdout.strip()
    if head and (head == tag_sha or _is_ancestor(target, tag_sha, head)):
        return True, ""  # already at or past the release: nothing to move
    proc = _run_git(target, ["merge", "--ff-only", tag], timeout_s=45.0)
    return proc.returncode == 0, (proc.stderr or proc.stdout or f"cannot fast-forward to {tag}").strip()[-300:]


def _busy(jobs_path: Optional[Path]) -> list[dict[str, Any]]:
    from localmesh.storage.jobs import running_jobs

    return [{"id": r.get("id"), "kind": r.get("kind"), "title": r.get("title") or ""} for r in running_jobs(jobs_path)]


def busy_message(jobs: list[dict[str, Any]]) -> str:
    kinds = sorted({str(j.get("kind") or "job") for j in jobs})
    return (f"Not updating: {len(jobs)} job(s) still running ({', '.join(kinds)}). "
            "Wait for them to finish or stop them in Activity, then update.")


def apply_app_update(
    repo_dir: Optional[Path] = None,
    *,
    channel: Optional[str] = None,
    install: Optional[InstallInfo] = None,
    jobs_path: Optional[Path] = None,
) -> AppUpdateApplyResult:
    """Apply the update if this install can do it itself and no job is running; otherwise say what to do."""
    jobs = _busy(jobs_path)
    if jobs:
        return AppUpdateApplyResult(updated=False, refused="busy", running_jobs=jobs, message=busy_message(jobs))
    info = InstallInfo("git", Path(repo_dir)) if repo_dir is not None else (install or detect_install())
    if info.type != "git" or info.path is None:
        return AppUpdateApplyResult(updated=False, refused="manual",
                                    message=manual_instructions(info, fetch_latest_release()))
    target = info.path
    chan = update_channel(channel)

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

    reinstall_cmd = f'"{sys.executable}" -m pip install -e "{target}[data]"'
    if _on_windows():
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
        [sys.executable, "-m", "pip", "install", "-e", f"{target}[data]", "-q"],  # with deps: new ones must install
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
