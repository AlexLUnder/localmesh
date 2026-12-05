"""`localmesh launch <agent>`: start a coding agent against a LocalMesh node, configured for it.

Each agent speaks a different API and keeps its settings in a different place, so this writes (or passes) the
right configuration and starts it:

    claude    Anthropic Messages API: ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL in its env
    codex     OpenAI Responses API: a `localmesh` provider passed with -c overrides (no change to config.toml)
    opencode  OpenAI Chat Completions: a provider in a LocalMesh-owned config file (OPENCODE_CONFIG)
    pi        OpenAI Chat Completions: a `localmesh` provider in a LocalMesh-owned agent dir (--agent-dir)

The token travels in the environment (LOCALMESH_TOKEN), never on the command line.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

import httpx

from localmesh.runtime.downloader import default_localmesh_dir

AGENTS = ("claude", "codex", "opencode", "pi")


class LaunchError(RuntimeError):
    pass


def resolve_token(explicit: Optional[str], url: str) -> Optional[str]:
    """--token / LOCALMESH_TOKEN, else this machine's own token when the URL is local."""
    if explicit:
        return explicit.strip()
    env = (os.environ.get("LOCALMESH_TOKEN") or "").strip()
    if env:
        return env
    host = (httpx.URL(url).host or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        try:
            return (default_localmesh_dir() / "token").read_text(encoding="utf-8").strip() or None
        except OSError:
            return None
    return None


def check_node(url: str, token: Optional[str], model: str) -> list[str]:
    """The models the node offers; raises LaunchError with a readable reason when it cannot be used."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = httpx.get(f"{url}/v1/models", headers=headers, timeout=10.0)
    except httpx.HTTPError as exc:
        raise LaunchError(f"LocalMesh is not reachable at {url}: {exc}") from exc
    if r.status_code == 401:
        raise LaunchError(f"{url} needs an access token: pass --token or set LOCALMESH_TOKEN "
                          "(a device token: localmesh devices add \"My laptop\" --scope api on that node).")
    if r.status_code != 200:
        raise LaunchError(f"{url}/v1/models answered HTTP {r.status_code}.")
    ids = [m.get("id") for m in r.json().get("data", [])]
    # a base id ("qwen4-35b-a3b") is accepted for its role entries ("qwen4-35b-a3b-coder", ...)
    if model not in ids and not any(str(i).startswith(model + "-") for i in ids):
        raise LaunchError(f"The node does not offer '{model}'. Available: {', '.join(i for i in ids if i)}")
    return ids


def plan(agent: str, url: str, token: Optional[str], model: str, extra: list[str]) -> tuple[list[str], dict[str, str]]:
    """(argv, environment overrides) to start `agent`."""
    env: dict[str, str] = {}
    if token:
        env["LOCALMESH_TOKEN"] = token
    if agent == "claude":
        env.update({"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": token or "localmesh", "ANTHROPIC_MODEL": model,
                    "ANTHROPIC_SMALL_FAST_MODEL": model, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
        return ["claude", *extra], env
    if agent == "codex":
        base = f"{url}/v1"
        overrides = [
            "model_providers.localmesh.name=\"LocalMesh\"",
            f"model_providers.localmesh.base_url=\"{base}\"",
            "model_providers.localmesh.env_key=\"LOCALMESH_TOKEN\"",
            "model_providers.localmesh.wire_api=\"responses\"",
            "model_provider=\"localmesh\"",
            f"model=\"{model}\"",
        ]
        argv = ["codex"]
        for o in overrides:
            argv += ["-c", o]
        return [*argv, *extra], env
    if agent == "opencode":
        cfg_dir = default_localmesh_dir() / "launch"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {"localmesh": {
                "npm": "@ai-sdk/openai-compatible", "name": "LocalMesh",
                "options": {"baseURL": f"{url}/v1", "apiKey": "{env:LOCALMESH_TOKEN}"},
                "models": {model: {"name": model}},
            }},
            "model": f"localmesh/{model}",
        }
        path = cfg_dir / "opencode.json"
        path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        env["OPENCODE_CONFIG"] = str(path)
        return ["opencode", *extra], env
    if agent == "pi":
        agent_dir = default_localmesh_dir() / "launch" / "pi"
        agent_dir.mkdir(parents=True, exist_ok=True)
        models = {"providers": {"localmesh": {
            "baseUrl": f"{url}/v1", "api": "openai-completions", "apiKey": token or "localmesh",
            "models": [{"id": model, "name": f"{model} (LocalMesh)", "reasoning": True, "input": ["text"],
                        "thinkingLevelMap": {"minimal": "low", "low": "low", "medium": "high", "high": "high",
                                             "xhigh": "xhigh", "max": "xhigh"},
                        "contextWindow": 131072, "maxTokens": 32768}],
        }}}
        mpath = agent_dir / "models.json"
        mpath.write_text(json.dumps(models, indent=1), encoding="utf-8")
        try:
            os.chmod(mpath, 0o600)  # it holds the token (pi reads the key from this file)
        except OSError:
            pass
        return ["pi", "--agent-dir", str(agent_dir), "--provider", "localmesh", "--model", model, *extra], env
    raise LaunchError(f"Unknown agent '{agent}': use one of {', '.join(AGENTS)}.")


def launch(agent: str, *, url: str, token: Optional[str], model: str, extra: list[str], dry_run: bool = False) -> int:
    url = url.rstrip("/").removesuffix("/v1")
    token = resolve_token(token, url)
    check_node(url, token, model)
    argv, env = plan(agent, url, token, model, extra)
    exe = shutil.which(argv[0])
    if exe is None and not dry_run:
        raise LaunchError(f"'{argv[0]}' is not installed or not on PATH.")
    if dry_run:
        shown = {k: ("***" if "TOKEN" in k else v) for k, v in env.items()}
        print(json.dumps({"argv": argv, "env": shown}, indent=1))
        return 0
    import subprocess

    return subprocess.call([exe, *argv[1:]], env={**os.environ, **env})
