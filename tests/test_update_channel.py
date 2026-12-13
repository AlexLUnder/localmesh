"""One update channel (D10): GitHub releases, install-type detection, no update while a job runs, user data untouched."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import localmesh.updater as upd
from localmesh.storage.jobs import JobLog, running_jobs


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No test reaches GitHub."""
    monkeypatch.setattr(upd, "fetch_latest_release", lambda *a, **k: None)


# -- version comparison --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,parsed",
    [("v1.2.3", (1, 2, 3)), ("0.10.0", (0, 10, 0)), ("0.10.0+abc1234-dirty", (0, 10, 0)), ("v1.0.0-rc1", (1, 0, 0)),
     ("main", None), ("", None), (None, None), ("v1.2", None)],
)
def test_parse_version(text, parsed):
    assert upd.parse_version(text) == parsed


def test_is_newer_compares_numbers_not_strings():
    assert upd.is_newer("v0.10.0", "0.9.9")  # "0.10" < "0.9" as text
    assert upd.is_newer("v1.0.0", "0.10.0+abc1234")
    assert not upd.is_newer("v0.10.0", "0.10.0")
    assert not upd.is_newer("v0.9.0", "0.10.0")  # a release older than this build is never offered
    assert not upd.is_newer("garbage", "0.1.0") and not upd.is_newer("v1.0.0", "unknown")


# -- install type ----------------------------------------------------------------------------------------------------
def _fake_package(root: Path, *, git: bool) -> Path:
    pkg = root / "src" / "localmesh"
    pkg.mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "localmesh"\n')
    if git:
        (root / ".git").mkdir()
    return pkg


def test_install_type_git_checkout(tmp_path):
    pkg = _fake_package(tmp_path, git=True)
    info = upd.detect_install(pkg, frozen=False, in_docker=False)
    assert info.type == "git" and info.path == tmp_path


def test_install_type_bundle_wins(tmp_path):
    pkg = _fake_package(tmp_path, git=True)
    assert upd.detect_install(pkg, frozen=True, in_docker=False).type == "bundle"


def test_install_type_docker_and_pip(tmp_path):
    pkg = _fake_package(tmp_path, git=False)
    assert upd.detect_install(pkg, frozen=False, in_docker=True).type == "docker"
    info = upd.detect_install(pkg, frozen=False, in_docker=False)
    assert info.type == "pip" and info.path == pkg
    site = tmp_path / "venv" / "lib" / "site-packages" / "localmesh"  # a wheel: no checkout around it
    site.mkdir(parents=True)
    assert upd.detect_install(site, frozen=False, in_docker=False).type == "pip"


def test_the_running_test_checkout_is_git():
    assert upd.detect_install(frozen=False, in_docker=False).type in ("git", "pip")  # an sdist test run is pip


@pytest.mark.parametrize("kind,needle", [("bundle", "LocalMesh-macos-arm64.tar.gz"), ("pip", "pip install --upgrade"),
                                         ("docker", "docker compose up -d --build")])
def test_installs_that_cannot_replace_themselves_say_what_to_do(kind, needle, monkeypatch):
    monkeypatch.setattr(upd.sys, "platform", "darwin")
    rel = upd.Release("v99.0.0", assets={"LocalMesh-macos-arm64.tar.gz": "https://example.invalid/mac.tgz"})
    st = upd.check_app_update(install=upd.InstallInfo(kind, Path("/opt/lm")), release=rel)
    assert st.install_type == kind and st.update_available and not st.can_self_update
    assert needle in st.instructions and st.latest_version == "v99.0.0"
    if kind == "bundle":
        assert "https://example.invalid/mac.tgz" in st.instructions
    if kind == "pip":
        assert "@v99.0.0" in st.instructions


def test_a_bundle_on_the_latest_release_is_up_to_date():
    rel = upd.Release(f"v{upd.__version__}")
    st = upd.check_app_update(install=upd.InstallInfo("bundle"), release=rel)
    assert not st.update_available and "up to date" in st.message


def test_apply_on_a_manual_install_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", lambda *a, **k: pytest.fail("git must not run for a bundle"))
    res = upd.apply_app_update(install=upd.InstallInfo("bundle", tmp_path), jobs_path=tmp_path / "jobs.db")
    assert not res.updated and res.refused == "manual" and "Download" in res.message


# -- no update while a job runs ----------------------------------------------------------------------------------------
def test_update_refused_while_a_job_runs(tmp_path, monkeypatch):
    log = JobLog(tmp_path / "jobs.db")
    try:
        log.create("vid-1", "video", state="running", title="a cat")
        log.flush()
        monkeypatch.setattr(upd, "_run_git", lambda *a, **k: pytest.fail("git must not run while a job runs"))
        res = upd.apply_app_update(tmp_path, channel="stable", jobs_path=log.path)
        assert not res.updated and res.refused == "busy"
        assert res.running_jobs == [{"id": "vid-1", "kind": "video", "title": "a cat"}]
        assert "1 job(s) still running (video)" in res.message
        log.update("vid-1", state="completed")
        log.flush()
        assert running_jobs(log.path) == []
    finally:
        log.close()


def test_jobs_of_a_localmesh_that_is_gone_do_not_block(tmp_path):
    log = JobLog(tmp_path / "jobs.db")
    log.create("song-1", "music", state="running")
    log.close()  # the app is over: its lock is released, the job is left "running" in the file
    assert running_jobs(tmp_path / "jobs.db") == []
    assert running_jobs(tmp_path / "missing.db") == []


def test_the_api_answers_409_while_a_job_runs(tmp_path, monkeypatch):
    from localmesh.api import create_app

    monkeypatch.setattr(upd, "_run_git", lambda *a, **k: pytest.fail("git must not run while a job runs"))
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b",
                     auth_token="owner-secret", devices_path=tmp_path / "devices.json")
    app.state.ctx.job_log.create("img-1", "image", state="running")
    c = TestClient(app)
    r = c.post("/api/app/update", headers={"Authorization": "Bearer owner-secret"})
    assert r.status_code == 409 and "still running" in r.json()["detail"]


# -- the updater never touches user data -------------------------------------------------------------------------------
def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_updating_a_checkout_leaves_user_files_and_the_data_folder_alone(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "pyproject.toml").write_text('[project]\nname = "localmesh"\n')
    (origin / ".gitignore").write_text("data/\n.venv/\n")
    (origin / "app.py").write_text("v = 1\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-q", "-m", "one")
    _git(origin, "tag", "v0.1.0")
    (origin / "app.py").write_text("v = 2\n")
    _git(origin, "commit", "-q", "-am", "two")
    _git(origin, "tag", "v0.2.0")

    app = tmp_path / "app"
    _git(tmp_path, "clone", "-q", str(origin), str(app))
    _git(app, "checkout", "-q", "--detach", "v0.1.0")
    # what a user has around the code: an ignored data folder, an untracked note, a venv
    (app / "data").mkdir()
    (app / "data" / "sessions.db").write_bytes(b"chats")
    (app / "notes.txt").write_text("mine")
    (app / ".venv").mkdir()
    (app / ".venv" / "marker").write_text("venv")
    home_data = Path.home() / ".localmesh"  # conftest points HOME at a temporary folder
    (home_data / "library").mkdir(parents=True)
    (home_data / "library" / "song.mp3").write_bytes(b"\x00music")
    (home_data / "token").write_text("secret")
    before_app = {k: v for k, v in _snapshot(app).items() if not k.startswith(".git/") and k != "app.py"}
    before_home = _snapshot(home_data)

    monkeypatch.setattr(upd, "fetch_latest_release", lambda *a, **k: upd.Release("v0.2.0"))
    issued: list[list[str]] = []
    real_run_git = upd._run_git
    monkeypatch.setattr(upd, "_run_git", lambda d, args, timeout_s=8.0: issued.append(args) or real_run_git(d, args, timeout_s))
    monkeypatch.setattr(upd.subprocess, "run", _forbid_pip(upd.subprocess.run))

    st = upd.check_app_update(app, channel="stable")
    assert st.update_available and st.latest_version == "v0.2.0" and st.can_self_update
    res = upd.apply_app_update(app, channel="stable", jobs_path=tmp_path / "jobs.db")
    assert res.updated and res.restart_required, res.message
    assert (app / "app.py").read_text() == "v = 2\n"

    after_app = {k: v for k, v in _snapshot(app).items() if not k.startswith(".git/") and k != "app.py"}
    assert after_app == before_app  # same bytes, same mtimes: not even rewritten
    assert _snapshot(home_data) == before_home
    assert {a[0] for a in issued} <= upd._GIT_ALLOWED
    assert not any(a[0] in {"clean", "reset", "checkout", "stash", "rm"} for a in issued)


def _forbid_pip(real_run):
    def run(cmd, *a, **k):
        if cmd and cmd[0] != "git":
            pytest.fail(f"only git may run for a code-only update, not {cmd}")
        return real_run(cmd, *a, **k)

    return run


def test_the_updater_refuses_destructive_git_commands(tmp_path):
    for cmd in (["clean", "-fdx"], ["reset", "--hard"], ["checkout", "--", "."], ["stash"], []):
        res = upd._run_git(tmp_path, cmd)
        assert res.returncode != 0 and "not allowed" in res.stderr
