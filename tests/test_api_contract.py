"""The HTTP contract of the server and the UI shell (#159): what splitting `api.py` and `app.js` must not change.

Pinned in `tests/contract/` (regenerate on a deliberate change with `LOCALMESH_UPDATE_CONTRACT=1 pytest
tests/test_api_contract.py`, then review the diff):

- every route: method, path and endpoint name, and which route a concrete request reaches (registration order);
- the auth of every route: which paths answer without a token, and what each device-token scope may call;
- the OpenAPI document (request models, parameters, operation ids);
- the shape of representative payloads (keys and value types): a chat turn's stream and `done` event, sessions,
  projects, memory, library, jobs, export and restore entry points, `/api/system`, `/health`;
- the UI asset allowlist and the service worker's precache list.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Match

from localmesh import api as api_mod
from localmesh.api import _is_public_path, _scope_allows, create_app

HERE = Path(__file__).resolve().parent
SNAP = HERE / "contract"
UI = HERE.parents[0] / "src" / "localmesh" / "ui"
UPDATE = os.environ.get("LOCALMESH_UPDATE_CONTRACT") == "1"


def _check(name: str, actual: Any) -> None:
    path = SNAP / f"{name}.json"
    if UPDATE or not path.exists():
        if not UPDATE:
            pytest.fail(f"missing contract snapshot {path.name}: run with LOCALMESH_UPDATE_CONTRACT=1")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    assert actual == expected, f"the {name} contract changed (see tests/contract/{name}.json)"


def _app(tmp_path: Path, **kw: Any):
    return create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b", **kw)


def _http_routes(app) -> list:
    return [r for r in app.routes if hasattr(r, "methods") and getattr(r, "methods", None)]


def _sample(path: str) -> str:
    """A concrete URL for a route path: each parameter becomes a value no fixed segment uses."""
    return re.sub(r"\{([^}:]+)(:[^}]+)?\}", lambda m: "p" + m.group(1).replace("_", "") + "x", path)


# ---- routes, resolution, auth -------------------------------------------------------------------------------------

def test_route_table(tmp_path: Path) -> None:
    app = _app(tmp_path)
    table = sorted(f"{m} {r.path} -> {r.endpoint.__name__}" for r in _http_routes(app) for m in r.methods if m != "HEAD")
    _check("routes", table)


def test_each_request_reaches_the_same_route(tmp_path: Path) -> None:
    """The route a concrete URL reaches depends on registration order (`/api/sessions/search` before
    `/api/sessions/{id}`): moving route groups between modules must keep it."""
    app = _app(tmp_path)
    routes = _http_routes(app)
    reached: dict[str, str] = {}
    for r in routes:
        for method in sorted(r.methods - {"HEAD"}):
            url = _sample(r.path)
            scope = {"type": "http", "path": url, "method": method, "root_path": ""}
            hit = next((c for c in app.routes if c.matches(scope)[0] == Match.FULL), None)
            reached[f"{method} {url}"] = f"{hit.path} -> {hit.endpoint.__name__}" if hit is not None else "-"
    _check("resolution", reached)


def test_auth_of_every_route(tmp_path: Path) -> None:
    app = _app(tmp_path, auth_token="owner-secret", devices_path=tmp_path / "devices.json")
    c = TestClient(app)
    out: dict[str, dict[str, Any]] = {}
    for r in _http_routes(app):
        for method in sorted(r.methods - {"HEAD"}):
            url = _sample(r.path)
            entry: dict[str, Any] = {"public": _is_public_path(url),
                                     "scopes": [s for s in ("peer", "api") if _scope_allows(s, method, url)]}
            if not entry["public"]:
                # no token: refused by the middleware before the handler runs
                entry["no_token"] = c.request(method, url).status_code
            out[f"{method} {r.path}"] = entry
    _check("auth", out)


def test_openapi_document(tmp_path: Path) -> None:
    doc = _app(tmp_path).openapi()
    doc["info"].pop("version", None)  # the release number
    _check("openapi", doc)


# ---- payload shapes -----------------------------------------------------------------------------------------------

def _shape(v: Any, depth: int = 0) -> Any:
    """Keys and value types; a list is the shape of its first item; None and [] match anything."""
    if depth > 6:
        return "..."
    if isinstance(v, dict):
        return {k: _shape(x, depth + 1) for k, x in v.items()}
    if isinstance(v, list):
        return [_shape(v[0], depth + 1)] if v else []
    if v is None:
        return None
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return type(v).__name__


def _same_shape(actual: Any, expected: Any, where: str = "$") -> list[str]:
    if actual is None or expected is None or expected == [] or actual == [] or "..." in (actual, expected):
        return []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{where}: expected an object"]
        errs = [f"{where}: keys {sorted(set(actual) ^ set(expected))}"] if set(actual) != set(expected) else []
        for k in set(actual) & set(expected):
            errs += _same_shape(actual[k], expected[k], f"{where}.{k}")
        return errs
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{where}: expected a list"]
        return _same_shape(actual[0], expected[0], f"{where}[0]")
    return [] if actual == expected else [f"{where}: {actual} != {expected}"]


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev and data:
            out.append((ev, json.loads(data)))
    return out


def test_payload_shapes(tmp_path: Path, fixed_hardware) -> None:
    c = TestClient(_app(tmp_path))
    got: dict[str, Any] = {}

    def call(label: str, method: str, url: str, **kw: Any) -> Any:
        r = c.request(method, url, **kw)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else None
        got[label] = {"status": r.status_code, "body": _shape(body)}
        return body

    # a chat turn: the event names in order (deduplicated) and each event's payload
    r = c.post("/api/run/stream", json={"prompt": "Ciao, come stai?", "session_id": "s1"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = _events(r.text)
    names: list[str] = []
    for ev, _ in evs:
        if ev not in names:
            names.append(ev)
    got["run.stream.events"] = names
    got["run.stream.done"] = _shape(next(d for e, d in evs if e == "done"))
    got["run.stream.meta"] = _shape(next((d for e, d in evs if e == "meta"), None))
    call("run.status", "GET", "/api/run/status/s1")
    call("route.preview", "POST", "/api/route/preview", json={"prompt": "write a python function"})
    call("run.cancel", "POST", "/api/run/cancel", json={"session_id": "s1"})

    # sessions
    call("sessions.list", "GET", "/api/sessions")
    call("sessions.search", "GET", "/api/sessions/search", params={"q": "Ciao"})
    call("sessions.get", "GET", "/api/sessions/s1")
    call("sessions.patch", "PATCH", "/api/sessions/s1", json={"title": "Renamed", "pinned": True})
    sess = c.get("/api/sessions/s1").json()
    mid = next(m["id"] for m in sess["messages"] if m["role"] == "assistant")
    call("sessions.message_context", "GET", f"/api/sessions/s1/messages/{mid}/context")
    call("sessions.missing", "GET", "/api/sessions/nope")
    call("upload", "POST", "/api/upload", json={"session_id": "s1", "filename": "a.txt", "content": "hello"})
    call("upload.remove", "POST", "/api/upload/remove", json={"session_id": "s1", "filename": "a.txt"})

    # projects
    proj = call("projects.create", "POST", "/api/projects", json={"name": "Casa"})
    pid = proj["project"]["project_id"]
    call("projects.list", "GET", "/api/projects")
    call("projects.get", "GET", f"/api/projects/{pid}")
    call("projects.patch", "PATCH", f"/api/projects/{pid}", json={"instructions": "Be brief."})
    call("sessions.variant", "POST", "/api/sessions/s1/variant", json={"title": "copy"})
    call("projects.delete", "DELETE", f"/api/projects/{pid}")

    # memory
    call("memory.get", "GET", "/api/memory")
    m = call("memory.create", "POST", "/api/memory", json={"text": "I live in Milan"})
    mem_id = m["item"]["memory_id"]
    call("memory.patch", "PATCH", f"/api/memory/{mem_id}", json={"text": "I live in Rome"})
    call("memory.delete", "DELETE", f"/api/memory/{mem_id}")
    call("memory.settings", "PUT", "/api/memory/settings", json={"enabled": True})

    # library, jobs, export, restore
    call("library.list", "GET", "/api/library")
    call("library.usage", "GET", "/api/library/usage")
    call("jobs.list", "GET", "/api/jobs")
    call("export.preview", "GET", "/api/export/preview", params={"scope": "all"})
    call("restore.inspect.empty", "POST", "/api/restore/inspect", content=b"", headers={"content-type": "application/zip"})

    # the node
    sysinfo = call("system", "GET", "/api/system")
    got["system"]["body"] = sorted(sysinfo)  # nested values depend on the machine
    call("health", "GET", "/health")
    call("profiles", "GET", "/api/profiles")

    call("sessions.delete", "DELETE", "/api/sessions/s1")
    call("session.reset", "POST", "/api/session/reset", json={"session_id": "s1"})

    path = SNAP / "payloads.json"
    if UPDATE or not path.exists():
        _check("payloads", got)
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(got) == sorted(expected)
    errs: list[str] = []
    for label in expected:
        errs += _same_shape(got[label], expected[label], label)
    assert not errs, "payload contract changed:\n" + "\n".join(errs)


# ---- UI shell -----------------------------------------------------------------------------------------------------

def _sw_assets() -> tuple[str, list[str]]:
    sw = (UI / "sw.js").read_text(encoding="utf-8")
    cache = re.search(r'const CACHE = "([^"]+)"', sw)
    assert cache
    return cache.group(1), re.findall(r'"/assets/([\w.-]+)"', sw)


def test_ui_asset_allowlist() -> None:
    allowed = api_mod._ALLOWED_UI_ASSETS
    _, precached = _sw_assets()
    # every allowlisted file exists, and every served script or style is allowlisted (nothing in ui/ is dead weight)
    for name in allowed:
        assert (UI / name).is_file(), name
    for f in UI.iterdir():
        if f.suffix in {".js", ".css"}:
            assert f.name in allowed, f"{f.name} is in ui/ but not in _ALLOWED_UI_ASSETS"
    # every module the page can import is served and precached (the installed app works offline)
    graph: dict[str, list[str]] = {}
    for f in UI.glob("*.js"):
        graph[f.name] = re.findall(r'(?:from|import)\s*\(?\s*"/assets/([\w.-]+)"', f.read_text(encoding="utf-8"))
    seen, todo = set(), ["app.js"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        assert name in allowed, f"{name} is imported but not served"
        todo += graph.get(name, [])
    for name in seen:
        assert name in precached, f"{name} is imported by the page but missing from sw.js ASSETS"
    for name in precached:
        assert name in allowed, f"sw.js precaches {name}, which is not served"
    # the allowlist only grows: a file the page or an installed app asks for keeps being served
    snap = SNAP / "ui_assets.json"
    if UPDATE or not snap.exists():
        _check("ui_assets", sorted(allowed))
        return
    missing = set(json.loads(snap.read_text(encoding="utf-8"))) - set(allowed)
    assert not missing, f"assets no longer served: {sorted(missing)}"


def test_every_ui_asset_is_served_with_its_type(tmp_path: Path) -> None:
    c = TestClient(_app(tmp_path))
    for name, ctype in api_mod._ALLOWED_UI_ASSETS.items():
        r = c.get(f"/assets/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"] == ctype, name
    assert c.get("/assets/nope.js").status_code == 404
