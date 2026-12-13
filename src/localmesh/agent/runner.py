"""The agent loop: a model with native tool calls works on a project copy until the task is done.

Each step: send the conversation and the tool definitions, run the tool calls the model makes, append the
results, repeat. It stops when the model calls `finish` (or answers without tools), at the step limit, at the
time limit, or on cancel. Every step is recorded as an event the UI shows while the run goes on.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from localmesh.agent.workspace import Workspace, WorkspaceError

#: (messages, tools) -> OpenAI chat.completion response dict
ChatFn = Callable[[list[dict], list[dict]], dict]

SYSTEM_PROMPT = """You are a careful software engineer working on a copy of the user's project.
Use the tools to look at the code, change it and run commands (tests, builds, linters). Commands run in a sandbox
with no network: dependencies that are not already installed cannot be installed.
Work in small steps: read before you edit, prefer replace_in_file for small changes, and run the relevant tests
after changing code. When the task is done and the checks pass (or you cannot make progress), call finish with
a short summary of what you changed and how you checked it. Do not ask the user questions: decide sensibly."""


def tool_specs() -> list[dict]:
    def fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
        return {"type": "function", "function": {"name": name, "description": desc,
                "parameters": {"type": "object", "properties": props, "required": required}}}

    s = {"type": "string"}
    i = {"type": "integer"}
    return [
        fn("list_files", "List the project's files (paths relative to the project root).",
           {"path": {**s, "description": "folder, default the root"}, "depth": {**i, "description": "default 2"}}, []),
        fn("read_file", "Read a text file, with line numbers.",
           {"path": s, "start_line": i, "end_line": i}, ["path"]),
        fn("write_file", "Create or overwrite a file with the complete new content.",
           {"path": s, "content": s}, ["path", "content"]),
        fn("replace_in_file", "Replace one exact occurrence of a piece of text in a file.",
           {"path": s, "old": {**s, "description": "text to find, must occur exactly once"}, "new": s},
           ["path", "old", "new"]),
        fn("run", "Run a shell command in the project folder (sandbox, no network, max 120 s). Use it for tests.",
           {"command": s}, ["command"]),
        fn("finish", "End the task.", {"summary": {**s, "description": "what changed and how it was checked"}}, ["summary"]),
    ]


@dataclass
class AgentRun:
    task: str
    workspace: Workspace
    chat: ChatFn
    max_steps: int = 30
    max_seconds: float = 1800.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "pending"  # pending | running | done | failed | cancelled | applied | discarded
    events: list[dict] = field(default_factory=list)
    summary: str = ""
    error: str = ""
    started: float = 0.0
    finished: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    on_change: Optional[Callable[["AgentRun"], None]] = None
    #: the project the result is filed in when the run stops (#152), and whether it was filed
    project_id: Optional[str] = None
    filed: bool = False

    def _event(self, kind: str, **data: Any) -> None:
        self.events.append({"t": round(time.time() - self.started, 1), "kind": kind, **data})
        if self.on_change:
            self.on_change(self)

    def _call_tool(self, name: str, args: dict) -> str:
        ws = self.workspace
        if name == "list_files":
            return ws.list_files(args.get("path") or ".", int(args.get("depth") or 2))
        if name == "read_file":
            return ws.read_file(args["path"], int(args.get("start_line") or 1), args.get("end_line"))
        if name == "write_file":
            return ws.write_file(args["path"], args.get("content", ""))
        if name == "replace_in_file":
            return ws.replace_in_file(args["path"], args["old"], args.get("new", ""))
        if name == "run":
            return ws.run(args["command"])
        raise WorkspaceError(f"Unknown tool '{name}'.")

    def run(self) -> None:
        self.started = time.time()
        self.status = "running"
        self._event("start", task=self.task)
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.task}]
        tools = tool_specs()
        try:
            for step in range(1, self.max_steps + 1):
                if self.cancel_event.is_set():
                    self.status = "cancelled"
                    self._event("cancelled")
                    return
                if time.time() - self.started > self.max_seconds:
                    self.status = "failed"
                    self.error = f"Time limit reached ({self.max_seconds / 60:.0f} min)."
                    self._event("limit", reason=self.error)
                    return
                resp = self.chat(messages, tools)
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                calls = msg.get("tool_calls") or []
                text = (msg.get("content") or "").strip()
                if text:
                    self._event("say", step=step, text=text[:4000])
                if not calls:
                    self.summary = text or "The model stopped without calling finish."
                    self.status = "done"
                    self._event("finish", summary=self.summary)
                    return
                messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                for call in calls:
                    fn = call.get("function") or {}
                    name = fn.get("name") or ""
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = None
                    if name == "finish" and isinstance(args, dict):
                        self.summary = str(args.get("summary") or text or "Done.")
                        self.status = "done"
                        self._event("finish", summary=self.summary)
                        return
                    if not isinstance(args, dict):
                        result = "Error: the arguments are not valid JSON."
                    else:
                        try:
                            result = self._call_tool(name, args)
                        except (WorkspaceError, KeyError, OSError, ValueError) as exc:
                            result = f"Error: {exc}"
                    shown = {k: (v if not isinstance(v, str) or len(v) < 300 else v[:300] + "…") for k, v in (args or {}).items()}
                    self._event("tool", step=step, name=name, args=shown, result=result[:3000])
                    messages.append({"role": "tool", "tool_call_id": call.get("id") or name, "content": result})
            self.status = "failed"
            self.error = f"Step limit reached ({self.max_steps})."
            self._event("limit", reason=self.error)
        except Exception as exc:  # model unreachable, GPU turn, ...
            self.status = "failed"
            self.error = str(exc)[:500]
            self._event("error", message=self.error)
        finally:
            self.finished = time.time()
            if self.on_change:
                self.on_change(self)

    def snapshot(self, *, with_diff: bool = False) -> dict:
        out = {
            "id": self.id, "task": self.task, "status": self.status, "summary": self.summary, "error": self.error,
            "folder": str(self.workspace.source), "events": self.events,
            "elapsed_s": round((self.finished or time.time()) - self.started, 1) if self.started else 0,
            "steps": sum(1 for e in self.events if e["kind"] == "tool"),
            "project_id": self.project_id,
        }
        if with_diff and self.status in {"done", "failed", "cancelled"}:
            try:
                out["changed"] = [{"path": p, "kind": k} for p, k in self.workspace.changed_files()]
                out["diff"] = self.workspace.diff()
            except OSError:
                out["changed"], out["diff"] = [], ""
        return out
