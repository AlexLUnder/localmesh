"""Self-update must never reinstall the package while running on Windows, and only when packaging changed."""

from __future__ import annotations

import subprocess

import pytest

import localmesh.updater as upd


@pytest.fixture(autouse=True)
def _offline_no_jobs(monkeypatch):
    """No test reaches GitHub; the release tag comes from the (fake) checkout's tags."""
    monkeypatch.setattr(upd, "fetch_latest_release", lambda *a, **k: None)
    monkeypatch.setattr(upd, "_busy", lambda jobs_path: [])  # job checks: tests/test_update_channel.py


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
    res = upd.apply_app_update(tmp_path, channel="main")
    assert res.updated and res.restart_required
    assert pip_calls == []


def test_packaging_change_on_windows_never_reinstalls_while_running(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", _fake_git("pyproject.toml\nsrc/x.py\n"))
    monkeypatch.setattr(upd, "_on_windows", lambda: True)
    pip_calls = []
    monkeypatch.setattr(upd.subprocess, "run", lambda *a, **k: pip_calls.append(a) or subprocess.CompletedProcess(a, 0, "", ""))
    res = upd.apply_app_update(tmp_path, channel="main")
    assert pip_calls == []
    assert "stop LocalMesh" in res.message and "pip install -e" in res.message


def test_packaging_change_on_posix_installs_with_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "_run_git", _fake_git("pyproject.toml\n"))
    monkeypatch.setattr(upd, "_on_windows", lambda: False)
    cmds = []
    monkeypatch.setattr(upd.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    res = upd.apply_app_update(tmp_path, channel="main")
    pip = next(c for c in cmds if "pip" in c)
    assert "--no-deps" not in pip
    assert "dependencies refreshed" in res.message


def test_missing_git_is_a_clean_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(upd.subprocess, "run", boom)
    res = upd._run_git(tmp_path, ["rev-parse", "HEAD"])
    assert res.returncode == 127 and "git is not installed" in res.stderr


def _stable_git(
    *, head: str, tag_sha: str, ancestors: set[tuple[str, str]], tags: str = "v0.4.0\nv0.10.0\nv0.9.1\nnot-a-version\n"
):
    calls = []

    def run_git(repo_dir, args, timeout_s=8.0):
        calls.append(args)
        if args[0] == "fetch":
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[:2] == ["tag", "--list"]:
            return subprocess.CompletedProcess(args, 0, tags, "")
        if args[0] == "rev-parse" and args[1].startswith("v"):
            return subprocess.CompletedProcess(args, 0, tag_sha + "\n", "")
        if args[:2] == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, head + "\n", "")
        if args[0] == "merge-base":
            return subprocess.CompletedProcess(args, 0 if (args[2], args[3]) in ancestors else 1, "", "")
        return subprocess.CompletedProcess(args, 1, "", "unexpected")

    return run_git, calls


def test_stable_channel_offers_the_highest_release_tag(tmp_path, monkeypatch):
    head, tag = "a" * 40, "b" * 40
    run_git, calls = _stable_git(head=head, tag_sha=tag, ancestors={(head, tag)})
    monkeypatch.setattr(upd, "_run_git", run_git)
    st = upd.check_app_update(tmp_path, channel="stable")
    assert st.update_available and st.latest_version == "v0.10.0" and st.channel == "stable"
    assert ["rev-parse", "v0.10.0^{commit}"] in calls


def test_stable_channel_build_newer_than_release_is_up_to_date(tmp_path, monkeypatch):
    head, tag = "a" * 40, "b" * 40
    run_git, _ = _stable_git(head=head, tag_sha=tag, ancestors={(tag, head)})
    monkeypatch.setattr(upd, "_run_git", run_git)
    st = upd.check_app_update(tmp_path, channel="stable")
    assert not st.update_available and "newer than the latest release v0.10.0" in st.message


def test_stable_channel_diverged_checkout_is_not_self_updated(tmp_path, monkeypatch):
    run_git, _ = _stable_git(head="a" * 40, tag_sha="b" * 40, ancestors=set())
    monkeypatch.setattr(upd, "_run_git", run_git)
    st = upd.check_app_update(tmp_path, channel="stable")
    assert not st.update_available and not st.can_self_update


def test_stable_apply_fast_forwards_to_the_tag_not_main(tmp_path, monkeypatch):
    head, tag = "a" * 40, "b" * 40
    run_git, calls = _stable_git(head=head, tag_sha=tag, ancestors={(head, tag)})
    seq = iter(["aaaaaaa", "bbbbbbb"])

    def wrapped(repo_dir, args, timeout_s=8.0):
        if args[:2] == ["rev-parse", "--short"]:
            return subprocess.CompletedProcess(args, 0, next(seq) + "\n", "")
        if args[0] == "merge" and args[1] == "--ff-only":
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "diff":
            return subprocess.CompletedProcess(args, 0, "src/x.py\n", "")
        return run_git(repo_dir, args, timeout_s)

    monkeypatch.setattr(upd, "_run_git", wrapped)
    monkeypatch.setattr(upd, "fetch_latest_release", lambda *a, **k: upd.Release(tag="v0.10.0"))
    res = upd.apply_app_update(tmp_path, channel="stable")
    assert res.updated and ["merge", "--ff-only", "v0.10.0"] in calls
    assert not any(c[0] == "pull" for c in calls)


def test_stable_apply_never_moves_to_a_local_tag_when_github_gives_no_release(tmp_path, monkeypatch):
    """Review of #204: a local tag may not be a published release yet (its release workflow still running or failed)."""
    head, tag = "a" * 40, "b" * 40
    run_git, calls = _stable_git(head=head, tag_sha=tag, ancestors={(head, tag)})

    def wrapped(repo_dir, args, timeout_s=8.0):
        if args[0] == "merge":
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, "", "")
        return run_git(repo_dir, args, timeout_s)

    monkeypatch.setattr(upd, "_run_git", wrapped)
    monkeypatch.setattr(upd, "fetch_latest_release", lambda *a, **k: None)
    res = upd.apply_app_update(tmp_path, channel="stable")
    assert not res.updated and not any(c[0] == "merge" for c in calls)


def test_channel_env_and_default(monkeypatch):
    monkeypatch.delenv("LOCALMESH_UPDATE_CHANNEL", raising=False)
    assert upd.update_channel() == "stable"
    monkeypatch.setenv("LOCALMESH_UPDATE_CHANNEL", "main")
    assert upd.update_channel() == "main"
    assert upd.update_channel("bogus") == "stable"
