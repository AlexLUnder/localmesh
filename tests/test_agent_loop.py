"""Phase 4 agent loop: a project copy, tools, the loop, the diff and applying it."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.agent.runner import AgentRun, tool_specs
from localmesh.agent.workspace import Workspace, WorkspaceError
from localmesh.api import create_app
from localmesh.runtime.code_exec import sandbox_status

BUGGY = "def add(a, b):\n    return a - b\n"
TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "calc.py").write_text(BUGGY)
    (proj / "test_calc.py").write_text(TEST)
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "big.js").write_text("x")
    return proj


def _call(name: str, **args) -> dict:
    return {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted(*steps):
    """A fake model: each call returns the next scripted message."""
    it = iter(steps)
    seen: list[list[dict]] = []

    def chat(messages, tools):
        seen.append(list(messages))
        assert {t["function"]["name"] for t in tools} >= {"read_file", "run", "finish"}
        calls = next(it)
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}]}

    chat.seen = seen
    return chat


def test_workspace_is_a_copy_and_refuses_escapes(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    assert (ws.repo / "calc.py").read_text() == BUGGY and not (ws.repo / "node_modules").exists()
    ws.write_file("calc.py", "changed\n")
    assert (proj / "calc.py").read_text() == BUGGY  # the original is untouched
    for bad in ("../outside.txt", "/etc/passwd"):
        with pytest.raises(WorkspaceError):
            ws.write_file(bad, "x") if bad.startswith("..") else ws.read_file("../../" + bad)
    with pytest.raises(WorkspaceError):
        ws.replace_in_file("calc.py", "nothing like this", "y")
    with pytest.raises(WorkspaceError):
        Workspace.create(Path.home(), "r2", tmp_path / "ws")


def test_loop_fixes_the_bug_and_the_diff_applies(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    ws = Workspace.create(proj, "r1", tmp_path / "ws")
    chat = scripted(
        [_call("list_files")],
        [_call("read_file", path="calc.py")],
        [_call("replace_in_file", path="calc.py", old="a - b", new="a + b")],
        [_call("finish", summary="add() used minus; now plus.")],
    )
    run = AgentRun(task="Fix add()", workspace=ws, chat=chat)
    run.run()
    assert run.status == "done" and "plus" in run.summary
    kinds = [e["kind"] for e in run.events]
    assert kinds[0] == "start" and kinds.count("tool") == 3 and kinds[-1] == "finish"
    assert "calc.py" in run.events[1]["result"] and "node_modules" not in run.events[1]["result"]
    # the tool results went back to the model with the right ids
    last = chat.seen[-1]
    assert last[-1]["role"] == "tool" and last[-1]["tool_call_id"] == "c-replace_in_file"
    snap = run.snapshot(with_diff=True)
    assert snap["changed"] == [{"path": "calc.py", "kind": "modified"}]
    assert "-    return a - b" in snap["diff"] and "+    return a + b" in snap["diff"]
    assert ws.apply() == ["calc.py"] and (proj / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"


def test_errors_go_back_to_the_model_and_limits_stop_the_run(tmp_path: Path) -> None:
    ws = Workspace.create(_project(tmp_path), "r1", tmp_path / "ws")
    chat = scripted(*([[_call("read_file", path="missing.py")]] * 3))
    run = AgentRun(task="x", workspace=ws, chat=chat, max_steps=3)
    run.run()
    assert run.status == "failed" and "Step limit" in run.error
    assert all(e["result"].startswith("Error:") for e in run.events if e["kind"] == "tool")


@pytest.mark.skipif(sandbox_status() != "bwrap", reason="needs the bubblewrap sandbox")
def test_run_executes_tests_in_the_sandbox(tmp_path: Path) -> None:
    ws = Workspace.create(_project(tmp_path), "r1", tmp_path / "ws")
    out = ws.run("python3 -c 'import calc; print(calc.add(2, 3))'")
    assert out.startswith("exit code: 0") and "-1" in out
    net = ws.run("python3 -c 'import urllib.request; urllib.request.urlopen(\"http://1.1.1.1\", timeout=3)'")
    assert not net.startswith("exit code: 0")  # no network in the sandbox
    assert ws.run("ls ~/.ssh 2>&1 | head -1; echo done").strip().endswith("done")
    assert "id_" not in ws.run("ls -a ~")


def test_api_runs_the_agent_and_applies(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    chat = scripted(
        [_call("replace_in_file", path="calc.py", old="a - b", new="a + b")],
        [_call("finish", summary="fixed")],
    )
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", agent_chat=chat,
                                   workspaces_dir=tmp_path / "ws"))
    r = client.post("/api/agent/runs", json={"folder": str(proj), "task": "Fix add()"})
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]
    for _ in range(50):
        snap = client.get(f"/api/agent/runs/{run_id}").json()
        if snap["status"] != "running" and snap["status"] != "pending":
            break
        time.sleep(0.05)
    assert snap["status"] == "done" and snap["changed"][0]["path"] == "calc.py"
    assert (proj / "calc.py").read_text() == BUGGY
    applied = client.post(f"/api/agent/runs/{run_id}/apply").json()
    assert applied["applied"] == ["calc.py"] and "a + b" in (proj / "calc.py").read_text()
    assert client.post("/api/agent/runs", json={"folder": str(Path.home()), "task": "x"}).status_code == 400


def test_tool_specs_are_valid_openai_functions() -> None:
    for t in tool_specs():
        assert t["type"] == "function" and t["function"]["parameters"]["type"] == "object"
