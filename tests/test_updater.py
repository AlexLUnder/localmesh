"""Self-update must never reinstall the package while running on Windows, and only when packaging changed."""

from __future__ import annotations

import subprocess

import localmesh.updater as upd


def _fake_git(changed_files: str, *, prev: str = "aaaaaaa", new: str = "bbbbbbb"):
    calls = {"head": 0}

    def run_git(repo_dir, args, timeout_s=8.0):
        if args[:2] == ["rev-parse", "--short"]:
            calls["head"] += 1
            sha = prev if calls["head"] == 1 else new
            return subprocess.CompletedProcess(args, 0, sha + "\n", "")
        if args[0] == "pull":
            return subprocess.CompletedProcess(args, 0, "Fast-forward\n", "")
        if args[0] == "diff":
            return subprocess.CompletedProcess(args, 0, changed_files, "")
        return subprocess.CompletedProcess(args, 1, "", "unexpected")

    return run_git


def test_code_only_update_does_not_run_pip(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", _fake_git("src/localmesh/api.py\n"))
    pip_calls = []
    monkeypatch.setattr(upd.subprocess, "run", lambda *a, **k: pip_calls.append(a) or subprocess.CompletedProcess(a, 0, "", ""))
    res = upd.apply_app_update(tmp_path)
    assert res.updated and res.restart_required
    assert pip_calls == []


def test_packaging_change_on_windows_never_reinstalls_while_running(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", _fake_git("pyproject.toml\nsrc/x.py\n"))
    monkeypatch.setattr(upd.os, "name", "nt")
    pip_calls = []
    monkeypatch.setattr(upd.subprocess, "run", lambda *a, **k: pip_calls.append(a) or subprocess.CompletedProcess(a, 0, "", ""))
    res = upd.apply_app_update(tmp_path)
    assert pip_calls == []
    assert "stop LocalMesh" in res.message and "pip install -e" in res.message


def test_packaging_change_on_posix_installs_with_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", _fake_git("pyproject.toml\n"))
    monkeypatch.setattr(upd.os, "name", "posix")
    cmds = []
    monkeypatch.setattr(upd.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    res = upd.apply_app_update(tmp_path)
    pip = next(c for c in cmds if "pip" in c)
    assert "--no-deps" not in pip
    assert "dependencies refreshed" in res.message


def test_missing_git_is_a_clean_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(upd.subprocess, "run", boom)
    res = upd._run_git(tmp_path, ["status"])
    assert res.returncode == 127 and "git is not installed" in res.stderr
