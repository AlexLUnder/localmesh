"""Apply writes only the reviewed diff, refuses conflicts with the user's own edits and rolls back on failure."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.agent import workspace as wsmod
from localmesh.agent.workspace import ApplyConflict, Workspace, WorkspaceError
from localmesh.api import create_app


def _proj(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "a.py").write_text("a = 1\n")
    (proj / "b.py").write_text("b = 1\n")
    (proj / "c.py").write_text("c = 1\n")
    return proj


def test_agent_change_applied_user_change_untouched(tmp_path: Path) -> None:
    proj = _proj(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    ws.write_file("a.py", "a = 2\n")
    (proj / "b.py").write_text("b = user\n")  # the user edits B after the copy
    assert ws.changed_files() == [("a.py", "modified")]
    assert "b.py" not in ws.diff()
    assert ws.apply() == ["a.py"]
    assert (proj / "a.py").read_text() == "a = 2\n" and (proj / "b.py").read_text() == "b = user\n"


def test_both_changed_is_a_conflict_and_nothing_is_written(tmp_path: Path) -> None:
    proj = _proj(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    ws.write_file("a.py", "a = agent\n")
    ws.write_file("c.py", "c = agent\n")
    (proj / "a.py").write_text("a = user\n")
    assert ws.conflicts() == ["a.py"] and "Apply will refuse it" in ws.diff()
    with pytest.raises(ApplyConflict) as err:
        ws.apply()
    assert err.value.paths == ["a.py"]
    assert (proj / "a.py").read_text() == "a = user\n" and (proj / "c.py").read_text() == "c = 1\n"


def test_added_file_that_also_appeared_in_the_original_conflicts(tmp_path: Path) -> None:
    proj = _proj(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    ws.write_file("new.py", "agent\n")
    (proj / "new.py").write_text("user\n")
    with pytest.raises(ApplyConflict) as err:
        ws.apply()
    assert err.value.paths == ["new.py"] and (proj / "new.py").read_text() == "user\n"


def test_deletions_follow_the_same_rules(tmp_path: Path) -> None:
    proj = _proj(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    (ws.repo / "c.py").unlink()  # e.g. `rm c.py` through the run tool
    assert ws.changed_files() == [("c.py", "deleted")] and "--- a/c.py" in ws.diff()
    (proj / "c.py").write_text("c = user\n")
    with pytest.raises(ApplyConflict):
        ws.apply()
    (proj / "c.py").write_text("c = 1\n")
    assert ws.apply() == ["c.py"] and not (proj / "c.py").exists()


def test_failure_mid_apply_restores_what_was_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _proj(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    ws.write_file("a.py", "a = 2\n")
    ws.write_file("b.py", "b = 2\n")
    ws.write_file("sub/new.py", "new\n")
    real = wsmod._write_back
    calls = []

    def flaky(src: Path, dst: Path) -> None:
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(wsmod, "_write_back", flaky)
    with pytest.raises(WorkspaceError, match="restored"):
        ws.apply()
    assert (proj / "a.py").read_text() == "a = 1\n" and (proj / "b.py").read_text() == "b = 1\n"
    assert not (proj / "sub").exists()


def test_api_returns_409_with_the_conflicting_files(tmp_path: Path) -> None:
    proj = _proj(tmp_path)
    calls = iter([
        [{"id": "1", "type": "function", "function": {"name": "write_file",
                                                       "arguments": '{"path": "a.py", "content": "a = agent\\n"}'}}],
        [{"id": "2", "type": "function", "function": {"name": "finish", "arguments": '{"summary": "ok"}'}}],
    ])

    def chat(messages, tools):
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": next(calls)}}]}

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", agent_chat=chat,
                                   workspaces_dir=tmp_path / "ws"))
    run_id = client.post("/api/agent/runs", json={"folder": str(proj), "task": "x"}).json()["id"]
    for _ in range(50):
        if client.get(f"/api/agent/runs/{run_id}").json()["status"] not in {"running", "pending"}:
            break
        time.sleep(0.05)
    (proj / "a.py").write_text("a = user\n")
    r = client.post(f"/api/agent/runs/{run_id}/apply")
    assert r.status_code == 409 and r.json()["detail"]["conflicts"] == ["a.py"]
    assert "a.py" in r.json()["detail"]["message"] and (proj / "a.py").read_text() == "a = user\n"
    assert client.get(f"/api/agent/runs/{run_id}").json()["status"] == "done"  # still reviewable
