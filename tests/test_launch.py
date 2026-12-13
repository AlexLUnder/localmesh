"""`localmesh launch`: each agent gets the right API, model and token, the token never on the command line."""

from __future__ import annotations

import json

import pytest

from localmesh import launch as L


def test_plans_for_each_agent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    argv, env = L.plan("claude", "http://gpu-node:8000", "lmd_secret", "qwen4-35b-a3b", ["-p", "hi"])
    assert argv == ["claude", "-p", "hi"] and env["ANTHROPIC_BASE_URL"] == "http://gpu-node:8000"
    assert env["ANTHROPIC_MODEL"] == "qwen4-35b-a3b" and env["ANTHROPIC_AUTH_TOKEN"] == "lmd_secret"
    argv, env = L.plan("codex", "http://gpu-node:8000", "lmd_secret", "qwen4-35b-a3b", [])
    joined = " ".join(argv)
    assert 'wire_api="responses"' in joined and 'base_url="http://gpu-node:8000/v1"' in joined and "lmd_secret" not in joined
    assert env["LOCALMESH_TOKEN"] == "lmd_secret"
    argv, env = L.plan("opencode", "http://gpu-node:8000", "lmd_secret", "qwen4-35b-a3b", [])
    cfg = json.loads(open(env["OPENCODE_CONFIG"]).read())
    assert cfg["model"] == "localmesh/qwen4-35b-a3b" and cfg["provider"]["localmesh"]["options"]["apiKey"] == "{env:LOCALMESH_TOKEN}"
    argv, env = L.plan("pi", "http://gpu-node:8000", "lmd_secret", "qwen4-35b-a3b", [])
    assert "--agent-dir" in argv and "lmd_secret" not in " ".join(argv)
    with pytest.raises(L.LaunchError):
        L.plan("emacs", "http://gpu-node:8000", None, "m", [])


def test_launch_checks_the_node_first(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", auth_token="tok"))

    class Fake:
        @staticmethod
        def get(url, headers=None, timeout=None):
            return client.get(url.replace("http://node:8000", ""), headers=headers)

    monkeypatch.setattr(L.httpx, "get", Fake.get)
    with pytest.raises(L.LaunchError, match="needs an access token"):
        L.check_node("http://node:8000", None, "localmesh-coder")
    with pytest.raises(L.LaunchError, match="does not offer"):
        L.check_node("http://node:8000", "tok", "no-such-model")
    assert "localmesh-coder" in L.check_node("http://node:8000", "tok", "localmesh-coder")
