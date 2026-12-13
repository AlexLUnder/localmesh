"""Export a project, or everything, as one checked .zip (#154, 0.10.0, step 9).

The writer is an **allowlist**: it reads the rows of the tables and the columns named in `COLUMNS` (sessions.db),
the uploaded files of the project sources, the library items in scope and the attachments of the chats in scope.
It never walks the data folder and never opens a file it was not pointed at by one of those rows, so the owner
token (`token`), the device tokens (`devices.json`), the mesh peer tokens and API keys (`mesh_state.json`), the MCP
servers (`mcp.yaml`) and the custom models (`custom_models.yaml`) cannot end up in an archive. No setting or node
configuration is exported.

Paths: every JSON value written is scrubbed of the server's own folders (the data folder, the home folder, a
linked folder, an agent run's workspace): a linked folder is kept as its display name and root identity, an agent
row loses `folder` (only its last name stays). Files are named by content hash (`files/sources/<sha256>`) or by
library id, never by a path of this machine.

The archive is written to a temporary name next to its final one, read back and checked against its own
checksums, and only then renamed: a failure or a stop leaves no half archive behind.

Layout (see docs/design/0.10.0.md, "Archive format"):

    manifest.json            what is inside, and the hash of every other file
    checksums.sha256         every file but itself, in `sha256sum -c` format
    README.txt               what this file is and how to restore it (no personal data)
    data/<table>.jsonl       one JSON object per row
    files/sources/<sha256>   uploaded files (and folder copies if chosen), named by content hash
    files/media/<id>/…       library items: their files plus meta.json
    files/agent/<run>.json   code agent results (only if chosen)
    files/attachments/<chat>/<name>  the chats' attachments
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional

if TYPE_CHECKING:
    from localmesh.storage.db import SessionStore
    from localmesh.storage.knowledge import KnowledgeBase
    from localmesh.storage.library import MediaLibrary

FORMAT = "localmesh-export"
FORMAT_VERSION = 1

#: the only tables and columns an archive holds (a column missing from an older database is skipped)
COLUMNS: dict[str, tuple[str, ...]] = {
    "projects": ("project_id", "name", "color", "instructions", "pinned", "archived", "created_at", "updated_at"),
    "sessions": ("session_id", "title", "profile", "compacted_turns", "compacted_summary", "created_at", "updated_at",
                 "pinned", "archived", "model_pref", "variant_of", "project_id"),
    "messages": ("id", "session_id", "role", "content", "telemetry_json", "artifacts_json", "created_at"),
    "message_context": ("message_id", "ord", "kind", "status", "cite_n", "ref", "label", "chunk_index", "excerpt",
                        "content_hash", "detail", "tokens"),
    "project_sources": ("source_ref", "project_id", "kind", "kb_key", "display_name", "sha256", "bytes", "state",
                        "state_detail", "added_at"),
    "project_items": ("item_ref", "project_id", "kind", "ref", "title", "variant_of", "data_json", "created_at"),
    "memory_items": ("memory_id", "text", "project_id", "origin", "created_at", "updated_at"),
}
#: the files of the data folder an export never opens (documented here, asserted by the tests)
NEVER_OPENED = ("token", "devices.json", "mesh_state.json", "mcp.yaml", "custom_models.yaml")
#: what the manifest says is never in an archive
EXCLUDED = ["credentials", "device tokens", "api keys", "mesh peer tokens", "mcp config", "search index", "vectors",
            "models", "logs", "caches"]
#: the library meta.json keys an archive keeps (`origin`, the node that asked, stays on this node)
_MEDIA_META_KEYS = ("id", "kind", "prompt", "created", "session_id", "files", "bytes", "protected")
_MEDIA_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_PROJECT_ID_RE = re.compile(r"^p_[0-9a-f]{16}$")
#: archives older than this are removed when a new export starts (they are only a hand-over to the download)
KEEP_ARCHIVES_S = 7 * 24 * 3600
#: a folder copy never reads more than this many files of one linked folder (the KB indexes at most 500)
MAX_FOLDER_FILES = 2000
#: the key scan lists at most this many findings
MAX_FINDINGS = 50

#: what looks like a key in text the user wrote (the text is never changed; the user is told before sharing)
_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("sk-", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("ghp_", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}")),
    ("AKIA", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("AIza", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("xox", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("hf_", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("glpat-", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("Bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{24,}")),
    ("key=", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*[\"']?[A-Za-z0-9._~+/-]{16,}")),
)


class ExportError(Exception):
    """An export that cannot be done; `status` is the HTTP status the API answers with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class ExportCancelled(Exception):
    """The export was stopped: its temporary file is gone."""


@dataclass
class ExportOptions:
    """The dialog's switches. Chats and instructions are always in."""

    uploaded_files: bool = True
    media: bool = True
    results: bool = False  # code agent rows hold diffs and task text: only on an explicit opt-in
    folder_copies: bool = False
    memory: bool = False

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "ExportOptions":
        raw = raw or {}
        out = cls()
        for k in asdict(out):
            if k in raw:
                setattr(out, k, bool(raw[k]))
        return out


@dataclass
class Scope:
    kind: str  # "project" | "all"
    project_id: Optional[str] = None

    @classmethod
    def parse(cls, raw: str) -> "Scope":
        raw = (raw or "").strip()
        if raw == "all":
            return cls("all")
        if raw.startswith("project:") and _PROJECT_ID_RE.match(raw[8:]):
            return cls("project", raw[8:])
        raise ExportError(400, 'scope must be "all" or "project:<project id>".')


@dataclass
class ExportResult:
    path: Path
    name: str
    sha256: str
    bytes: int
    manifest: dict[str, Any]
    findings: list[dict[str, Any]] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slug(name: str, fallback: str = "project") -> str:
    """`Cucina nuova` -> `cucina-nuova`: ASCII letters and digits only, at most 40 characters."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii").lower()
    out = "-".join(re.findall(r"[a-z0-9]+", text))[:40].strip("-")
    return out or fallback


def scan_keys(text: str) -> Optional[str]:
    """The kind of key `text` seems to hold ("sk-", "private key", ...), or None."""
    if not text:
        return None
    for hint, pat in _KEY_PATTERNS:
        if pat.search(text):
            return hint
    return None


class _Scrubber:
    """Replaces the server's own folders (and secrets known to this process) in every string written."""

    def __init__(self) -> None:
        self._pairs: list[tuple[str, str]] = []
        self.hits = 0

    def add_path(self, path: Optional[Path | str], shown: str) -> None:
        if not path:
            return
        raw = str(path)
        if len(raw) < 2 or raw in {"/", "\\"}:
            return
        variants = {raw, raw.replace("\\", "/"), raw.replace("\\", "\\\\")}
        try:
            resolved = str(Path(raw).expanduser().resolve())
            variants |= {resolved, resolved.replace("\\", "/")}
        except (OSError, RuntimeError):
            pass
        for v in variants:
            if len(v) >= 2 and v not in {"/", "\\"}:
                self._pairs.append((v.rstrip("/\\"), shown))
        self._pairs.sort(key=lambda p: len(p[0]), reverse=True)

    def add_secret(self, value: Optional[str], shown: str = "[redacted]") -> None:
        if value and len(value) >= 8:
            self._pairs.append((value, shown))
            self._pairs.sort(key=lambda p: len(p[0]), reverse=True)

    def text(self, s: str) -> str:
        for old, new in self._pairs:
            if old in s:
                if new == "[redacted]":  # a secret goes wherever it is
                    self.hits += s.count(old)
                    s = s.replace(old, new)
                    continue
                # a path only as a whole path: /home/al never rewrites /home/al2 or /home/alex
                pat = re.compile(re.escape(old) + r"(?=[\\/]|$|[^\w.-])")
                s, n = pat.subn(new.replace("\\", "\\\\"), s)
                self.hits += n
        return s

    def value(self, v: Any) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, dict):
            return {self.text(str(k)): self.value(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self.value(x) for x in v]
        return v


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    have = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    return [c for c in COLUMNS[table] if c in have]


def _rows(conn: sqlite3.Connection, table: str, where: str = "", args: Iterable[Any] = (),
          order: str = "") -> list[dict[str, Any]]:
    cols = _table_columns(conn, table)
    if not cols:
        return []  # the table does not exist on this node (personal memory before step 8)
    sql = f"SELECT {', '.join(cols)} FROM {table}" + (f" WHERE {where}" if where else "") + (f" ORDER BY {order}" if order else "")
    return [dict(zip(cols, r)) for r in conn.execute(sql, list(args)).fetchall()]


def _in_rows(conn: sqlite3.Connection, table: str, col: str, ids: list[Any], order: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.extend(_rows(conn, table, f"{col} IN ({','.join('?' * len(chunk))})", chunk, order))
    return out


def _json_or(raw: Any, default: Any) -> Any:
    try:
        v = json.loads(raw) if isinstance(raw, str) and raw else default
    except ValueError:
        return default
    return v


class Exporter:
    """Builds the archives of this node. `projects_root`: the projects' uploads (`<root>/<pid>/files/<sha256>`);
    `out_dir`: where finished archives wait for their download; `secrets`: values known to this process that must
    never be written (the owner token)."""

    def __init__(self, store: "SessionStore", *, projects_root: Path, out_dir: Path,
                 library: Optional["MediaLibrary"] = None, kb: Optional["KnowledgeBase"] = None,
                 app_version: str = "", secrets_: Iterable[Optional[str]] = (),
                 private_paths: Iterable[tuple[Path, str]] = ()) -> None:
        self.store = store
        self.projects_root = projects_root
        self.out_dir = out_dir
        self.library = library
        self.kb = kb
        self.app_version = app_version
        self._secrets = [s for s in secrets_ if s]
        self._private = list(private_paths)
        self._lock = threading.Lock()
        try:  # "kept 7 days" holds even when no new export starts (the app starts often)
            self._sweep()
        except OSError:
            pass

    # ---- what is in scope ----

    def _scrubber(self) -> _Scrubber:
        sc = _Scrubber()
        data_dir = self.store.db_path.parent
        sc.add_path(data_dir, "<localmesh>")
        sc.add_path(self.projects_root, "<localmesh>/projects")
        for p, shown in self._private:
            sc.add_path(p, shown)
        try:
            sc.add_path(Path.home(), "~")
        except RuntimeError:
            pass
        for s in self._secrets:
            sc.add_secret(s)
        return sc

    def _collect(self, scope: Scope, opts: ExportOptions) -> dict[str, Any]:
        """Every row in scope, read in one transaction (a chat saved meanwhile is either all in or all out)."""
        conn = sqlite3.connect(str(self.store.db_path), timeout=30.0)
        try:
            conn.execute("BEGIN")
            if scope.kind == "project":
                projects = _rows(conn, "projects", "project_id = ?", [scope.project_id])
                if not projects:
                    raise ExportError(404, "Project not found.")
                sessions = _rows(conn, "sessions", "project_id = ?", [scope.project_id], "created_at, session_id")
                sources = _rows(conn, "project_sources", "project_id = ?", [scope.project_id], "added_at, source_ref")
                items = _rows(conn, "project_items", "project_id = ?", [scope.project_id], "created_at, item_ref")
                memory = (_rows(conn, "memory_items", "project_id = ?", [scope.project_id], "created_at, memory_id")
                          if opts.memory else [])
            else:
                projects = _rows(conn, "projects", order="created_at, project_id")
                sessions = _rows(conn, "sessions", order="created_at, session_id")
                sources = _rows(conn, "project_sources", order="added_at, source_ref")
                items = _rows(conn, "project_items", order="created_at, item_ref")
                memory = _rows(conn, "memory_items", order="created_at, memory_id") if opts.memory else []
            sids = [s["session_id"] for s in sessions]
            messages = _in_rows(conn, "messages", "session_id", sids, "id")
            # the mark of an answer still being written is left out: in the archive it would read as stopped forever
            live = self.store.live_run_ids()
            if live:
                messages = [m for m in messages if not (m.get("role") == "assistant"
                                                        and self.store.is_live_mark(m.get("telemetry_json"), live))]
            mids = [m["id"] for m in messages]
            context = _in_rows(conn, "message_context", "message_id", mids, "message_id, ord")
            conn.execute("COMMIT")
            # a memory item's words travel only with the memory itself: when it is not chosen, or the item is not in
            # this archive (deleted since, or another scope), the answer's row keeps only that an item was used
            kept = {str(m.get("memory_id")) for m in memory}
            for c in context:
                if c.get("kind") == "memory" and str(c.get("ref") or "") not in kept:
                    c.update(excerpt="", content_hash="", label="")
        finally:
            conn.close()
        agent = [i for i in items if i["kind"] == "agent"]
        items = [i for i in items if i["kind"] != "agent" or opts.results]
        return {"projects": projects, "sessions": sessions, "messages": messages, "message_context": context,
                "project_sources": sources, "project_items": items, "memory_items": memory, "_agent_all": agent}

    def _media(self, scope: Scope, rows: dict[str, Any]) -> list[dict[str, Any]]:
        if self.library is None:
            return []
        if scope.kind == "all":
            return self.library.select()
        filed = {i["ref"] for i in rows["project_items"] if i["kind"] == "media"}
        return self.library.for_project({s["session_id"] for s in rows["sessions"]}, filed)

    def _upload_path(self, row: dict[str, Any]) -> Optional[Path]:
        pid, sha = str(row.get("project_id") or ""), str(row.get("sha256") or "")
        if not _PROJECT_ID_RE.match(pid) or not _SHA_RE.match(sha):
            return None
        p = self.projects_root / pid / "files" / sha
        return p if p.is_file() and not p.is_symlink() else None

    def _folder(self, root_id: str) -> tuple[Optional[Path], list[str]]:
        """A linked folder (server side only) and the files of it the KB indexed (relative paths)."""
        if self.kb is None or not root_id:
            return None, []
        root = self.kb.root_path(root_id)
        if root is None:
            return None, []
        with self.kb._connect() as conn:
            rels = [str(r[0]) for r in conn.execute(
                "SELECT rel_path FROM kb_sources WHERE root_id = ? AND rel_path IS NOT NULL ORDER BY rel_path",
                (root_id,)).fetchall()]
        return root, rels[:MAX_FOLDER_FILES]

    def _folder_files(self, root: Optional[Path], rels: list[str]) -> Iterator[tuple[str, Path]]:
        """The indexed files of a linked folder that are still there, inside it (no link out of it), never a file
        of a LocalMesh data folder or one of the names an export never opens."""
        if root is None or not root.is_dir():
            return
        base = root.resolve()
        data_dir = self.store.db_path.parent.resolve()
        for rel in rels:
            if not rel or rel.startswith(("/", "\\")) or ".." in Path(rel).parts:
                continue
            p = base / rel
            try:
                real = p.resolve()
            except OSError:
                continue
            if not real.is_relative_to(base) or real.is_relative_to(data_dir) or p.is_symlink():
                continue
            if real.name in NEVER_OPENED or not real.is_file():
                continue
            yield rel.replace("\\", "/"), real

    @staticmethod
    def _agent_data(raw: Any) -> dict[str, Any]:
        data = _json_or(raw, {})
        if not isinstance(data, dict):
            return {}
        folder = data.pop("folder", None)
        if folder:
            data["folder_name"] = Path(str(folder).replace("\\", "/")).name
        return data

    def _sanitize_rows(self, rows: dict[str, Any], sc: _Scrubber) -> None:
        """Server-only details out: `_`-keys of a source's state (a folder's absolute path), an agent row's folder.
        Every agent workspace and linked folder becomes a known path to scrub, shown by its last name."""
        for r in rows["_agent_all"]:
            data = _json_or(r.get("data_json"), {})
            folder = data.get("folder") if isinstance(data, dict) else None
            if folder:
                sc.add_path(str(folder), Path(str(folder).replace("\\", "/")).name or "<folder>")
        for r in rows["project_sources"]:
            detail = _json_or(r.get("state_detail"), {})
            if isinstance(detail, dict):
                if detail.get("_path"):
                    sc.add_path(str(detail["_path"]), str(r.get("display_name") or "<folder>"))
                detail = {k: v for k, v in detail.items() if not str(k).startswith("_")}
                r["state_detail"] = json.dumps(detail, ensure_ascii=False) if detail else ""
            else:
                r["state_detail"] = ""
            if r.get("kind") == "folder":
                root, _rels = self._folder(str(r.get("kb_key") or ""))
                if root is not None:
                    sc.add_path(root, str(r.get("display_name") or root.name))
        for r in rows["project_items"]:
            if r.get("kind") == "agent":
                r["data_json"] = json.dumps(self._agent_data(r.get("data_json")), ensure_ascii=False)

    # ---- the dialog: sizes and the key scan ----

    def _findings(self, rows: dict[str, Any], opts: ExportOptions) -> tuple[list[dict[str, Any]], int]:
        titles = {s["session_id"]: s.get("title") or "" for s in rows["sessions"]}
        found: list[dict[str, Any]] = []
        total = 0

        def note(entry: dict[str, Any]) -> None:
            nonlocal total
            total += 1
            if len(found) < MAX_FINDINGS:
                found.append(entry)

        for p in rows["projects"]:
            hint = scan_keys(p.get("instructions") or "")
            if hint:
                note({"where": "instructions", "project_id": p["project_id"], "title": p.get("name") or "", "hint": hint})
        for m in rows["messages"]:
            hint = scan_keys(m.get("content") or "")
            if hint:
                note({"where": "message", "session_id": m["session_id"], "message_id": m["id"],
                      "title": titles.get(m["session_id"], ""), "role": m.get("role"), "hint": hint})
        if opts.results:
            for i in rows["project_items"]:
                if i.get("kind") == "agent":
                    hint = scan_keys(i.get("data_json") or "")
                    if hint:
                        note({"where": "result", "item_ref": i["item_ref"], "title": i.get("title") or "", "hint": hint})
        for mem in rows["memory_items"]:
            hint = scan_keys(mem.get("text") or "")
            if hint:
                note({"where": "memory", "memory_id": mem["memory_id"], "title": "", "hint": hint})
        return found, total

    def _memory_available(self) -> bool:
        with self.store._connect() as conn:
            return bool(_table_columns(conn, "memory_items"))

    def plan(self, scope: Scope, opts: Optional[ExportOptions] = None) -> dict[str, Any]:
        """What each switch adds (count and bytes), and what the key scan found, for the dialog."""
        everything = ExportOptions(uploaded_files=True, media=True, results=True, folder_copies=True, memory=True)
        rows = self._collect(scope, everything)
        msg_bytes = sum(len((m.get("content") or "").encode("utf-8")) + len(m.get("telemetry_json") or "")
                        + len(m.get("artifacts_json") or "") for m in rows["messages"])
        msg_bytes += sum(len(c.get("excerpt") or "") for c in rows["message_context"])
        att_n, att_bytes = 0, 0
        for s in rows["sessions"]:
            for _name, p in self._attachments(str(s["session_id"])):
                att_n += 1
                att_bytes += p.stat().st_size
        files = [r for r in rows["project_sources"] if r.get("kind") == "file"]
        up_bytes = sum(p.stat().st_size for p in (self._upload_path(r) for r in files) if p is not None)
        media = self._media(scope, rows)
        media_bytes = sum(int(m.get("bytes") or 0) for m in media)
        folders = []
        for r in rows["project_sources"]:
            if r.get("kind") != "folder":
                continue
            root, rels = self._folder(str(r.get("kb_key") or ""))
            n, size = 0, 0
            for _rel, p in self._folder_files(root, rels):
                n += 1
                try:
                    size += p.stat().st_size
                except OSError:
                    pass
            folders.append({"source_ref": r["source_ref"], "name": r.get("display_name") or "", "files": n, "bytes": size})
        agent = rows["_agent_all"]
        agent_bytes = sum(len(a.get("data_json") or "") for a in agent)
        canvas = sum(1 for i in rows["project_items"] if i.get("kind") == "canvas")
        for m in rows["messages"]:
            arts = _json_or(m.get("artifacts_json"), [])
            canvas += len(arts) if isinstance(arts, list) else 0
        findings, total = self._findings(rows, everything)
        mem_ok = self._memory_available()
        return {
            "scope": self._scope_view(scope, rows),
            "chats": {"sessions": len(rows["sessions"]), "messages": len(rows["messages"]),
                      "attachments": att_n, "bytes": msg_bytes + att_bytes,
                      "instructions": sum(1 for p in rows["projects"] if (p.get("instructions") or "").strip())},
            "uploaded_files": {"count": len(files), "bytes": up_bytes},
            "media": {"count": len(media), "bytes": media_bytes},
            "results": {"agent": len(agent), "canvas": canvas, "bytes": agent_bytes},
            "folder_copies": {"folders": folders, "files": sum(f["files"] for f in folders),
                              "bytes": sum(f["bytes"] for f in folders)},
            "memory": {"available": mem_ok, "count": len(rows["memory_items"]) if mem_ok else 0,
                       "bytes": sum(len(m.get("text") or "") for m in rows["memory_items"])},
            "findings": findings, "findings_total": total,
            "defaults": asdict(ExportOptions()),
            "never": EXCLUDED,
        }

    @staticmethod
    def _scope_view(scope: Scope, rows: dict[str, Any]) -> dict[str, Any]:
        if scope.kind == "project":
            p = rows["projects"][0]
            return {"kind": "project", "id": p["project_id"], "name": p.get("name") or ""}
        return {"kind": "all"}

    def _shared_upload_keys(self) -> set[str]:
        """Uploads folder names that more than one chat maps to (the folder name is a lossy form of the chat id:
        "x.y" and "x_y" share "x_y"). Such a folder cannot be told apart, so it is never exported."""
        seen: dict[str, int] = {}
        with self.store._connect() as conn:
            for (sid,) in conn.execute("SELECT session_id FROM sessions"):
                key = self.store._safe_session_key(str(sid))
                seen[key] = seen.get(key, 0) + 1
        return {k for k, n in seen.items() if n > 1}

    def _attachments(self, session_id: str, missing: Optional[list[str]] = None) -> list[tuple[str, Path]]:
        """A chat's attachments: the files of its own uploads folder (plain names, no links). A file with a reserved
        name (token, devices.json...) is skipped and listed in `missing`."""
        d = self.store.uploads_dir / self.store._safe_session_key(session_id)
        if not d.is_dir() or d.is_symlink():
            return []
        out: list[tuple[str, Path]] = []
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.is_symlink():
                continue
            if p.name in NEVER_OPENED:
                if missing is not None:
                    missing.append(f"attachment:{session_id}/{p.name}")
                continue
            out.append((p.name, p))
        return out

    # ---- the archive ----

    def _sweep(self) -> None:
        """Half archives a crash left (temporary names) and finished archives older than KEEP_ARCHIVES_S."""
        if not self.out_dir.is_dir():
            return
        now = time.time()
        for p in self.out_dir.iterdir():
            try:
                age = now - p.stat().st_mtime
            except OSError:
                continue
            try:
                if not p.is_file() or p.is_symlink():
                    continue
                if p.name.startswith(".") and p.name.endswith(".part") and age > 3600:
                    p.unlink(missing_ok=True)
                elif p.name.startswith("localmesh-") and p.suffix == ".zip" and age > KEEP_ARCHIVES_S:
                    p.unlink(missing_ok=True)
            except OSError:
                continue

    def _final_name(self, scope: Scope, rows: dict[str, Any]) -> str:
        day = datetime.now().strftime("%Y-%m-%d")
        stem = f"localmesh-{slug(rows['projects'][0].get('name') or '')}-{day}" if scope.kind == "project" \
            else f"localmesh-all-{day}"
        name, n = f"{stem}.zip", 2
        while (self.out_dir / name).exists():
            name, n = f"{stem}-{n}.zip", n + 1
        return name

    def write(self, scope: Scope, opts: ExportOptions, *, on_phase: Optional[Callable[[str, str], None]] = None,
              cancel: Optional[threading.Event] = None) -> ExportResult:
        """Write the archive; returns where it is and its SHA-256. ExportCancelled when `cancel` is set."""
        phase = on_phase or (lambda _p, _d: None)

        def check() -> None:
            if cancel is not None and cancel.is_set():
                raise ExportCancelled()

        phase("collect", "")
        rows = self._collect(scope, opts)
        sc = self._scrubber()
        self._sanitize_rows(rows, sc)
        findings, findings_total = self._findings(rows, opts)
        media = self._media(scope, rows) if opts.media else []
        check()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:  # two exports at once get two names
            self._sweep()
            final_name = self._final_name(scope, rows)
            final = self.out_dir / final_name
            tmp = self.out_dir / f".{final_name}.{secrets.token_hex(4)}.part"
            tmp.touch()
        files: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        try:
            phase("write", "")
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
                written: set[str] = set()

                def put_bytes(name: str, data: bytes) -> None:
                    written.add(name)
                    zf.writestr(name, data)
                    files.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})

                def put_file(name: str, src: Path) -> Optional[str]:
                    h = hashlib.sha256()
                    size = 0
                    try:
                        with src.open("rb") as fh, zf.open(name, "w", force_zip64=True) as out:
                            for block in iter(lambda: fh.read(1024 * 1024), b""):
                                check()  # a Stop is honoured inside one big file too
                                h.update(block)
                                out.write(block)
                                size += len(block)
                    except FileNotFoundError:
                        return None  # gone meanwhile: the row stays, the manifest says the file is missing
                    written.add(name)
                    files.append({"path": name, "sha256": h.hexdigest(), "bytes": size})
                    return h.hexdigest()

                put_bytes("README.txt", _README.encode("utf-8"))
                for table in COLUMNS:
                    if table == "memory_items" and not opts.memory:
                        continue
                    data = rows[table]
                    if table == "project_sources":
                        data = self._with_folder_files(data, opts, put_file, sc, check)
                    lines = [json.dumps(sc.value(r), ensure_ascii=False) for r in data]
                    put_bytes(f"data/{table}.jsonl", ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))
                    counts[table] = len(data)
                    check()
                missing: list[str] = []
                if opts.uploaded_files:
                    seen: set[str] = set()
                    for r in rows["project_sources"]:
                        if r.get("kind") != "file" or r.get("sha256") in seen:
                            continue
                        src = self._upload_path(r)
                        if src is None:
                            missing.append(str(r["source_ref"]))
                            continue
                        seen.add(str(r["sha256"]))
                        if put_file(f"files/sources/{r['sha256']}", src) is None:
                            missing.append(str(r["source_ref"]))
                        check()
                n_att = 0
                shared = self._shared_upload_keys()
                for s in rows["sessions"]:
                    sid = str(s["session_id"])
                    key = self.store._safe_session_key(sid)
                    if key in shared:  # another chat (maybe of another project) has the same folder: never mixed in
                        missing.append(f"attachments:{sid}")
                        continue
                    for name, p in self._attachments(sid, missing):
                        entry = f"files/attachments/{key}/{name}"
                        if entry in written:
                            continue
                        if put_file(entry, p) is not None:
                            n_att += 1
                    check()
                n_media = 0
                for meta in media:
                    mid = str(meta.get("id") or "")
                    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", mid):
                        continue
                    kept = [n for n in meta.get("files") or [] if isinstance(n, str) and _MEDIA_NAME_RE.match(n)]
                    stored = []
                    for n in kept:
                        try:
                            src = self.library.file_path(mid, n) if self.library is not None else None
                        except ValueError:
                            src = None
                        if src is not None and src.is_file() and not src.is_symlink() \
                                and put_file(f"files/media/{mid}/{n}", src) is not None:
                            stored.append(n)
                    clean = {k: meta.get(k) for k in _MEDIA_META_KEYS if k in meta}
                    clean["files"] = stored
                    raw_extra = meta.get("extra")
                    extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
                    clean["extra"] = {str(k): v for k, v in extra.items()
                                      if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) <= 200)}
                    put_bytes(f"files/media/{mid}/meta.json",
                              json.dumps(sc.value(clean), ensure_ascii=False).encode("utf-8"))
                    n_media += 1
                    check()
                n_agent = 0
                if opts.results:
                    for i in rows["project_items"]:
                        if i.get("kind") != "agent" or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(i.get("ref") or "")):
                            continue
                        body = {"ref": i["ref"], "project_id": i["project_id"], "title": i.get("title") or "",
                                "created_at": i.get("created_at"), "result": _json_or(i.get("data_json"), {})}
                        put_bytes(f"files/agent/{i['ref']}.json",
                                  json.dumps(sc.value(body), ensure_ascii=False, indent=1).encode("utf-8"))
                        n_agent += 1
                folder_files = sum(len(r.get("files") or []) for r in rows["project_sources"] if r.get("kind") == "folder")
                manifest = {
                    "format": FORMAT, "format_version": FORMAT_VERSION, "app_version": self.app_version,
                    "schemas": self._schemas(), "created_at": _now_iso(),
                    "scope": self._scope_view(scope, rows), "options": {"chats": True, **asdict(opts)},
                    "counts": {"projects": counts.get("projects", 0), "sessions": counts.get("sessions", 0),
                               "messages": counts.get("messages", 0), "message_context": counts.get("message_context", 0),
                               "sources": counts.get("project_sources", 0), "items": counts.get("project_items", 0),
                               "media": n_media, "results": n_agent, "attachments": n_att,
                               "folder_files": folder_files, "memory": counts.get("memory_items", 0)},
                    "files": list(files),
                    "missing_files": missing,
                    "paths_made_relative": sc.hits,
                    "key_warnings": findings_total,
                    "excluded": EXCLUDED,
                }
                manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
                put_bytes("manifest.json", manifest_bytes)
                sums = "".join(f"{f['sha256']}  {f['path']}\n" for f in files)
                zf.writestr("checksums.sha256", sums.encode("utf-8"))
            check()
            phase("verify", "")
            self.verify(tmp)
            digest, size = _file_sha256(tmp)
            check()
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return ExportResult(path=final, name=final_name, sha256=digest, bytes=size, manifest=manifest,
                            findings=findings)

    def _with_folder_files(self, rows: list[dict[str, Any]], opts: ExportOptions, put_file: Callable[[str, Path], Optional[str]],
                           sc: _Scrubber, check: Callable[[], None]) -> list[dict[str, Any]]:
        """A linked folder's row gets its files' relative paths, sizes and hashes; with folder copies, the files
        themselves go in under files/sources/<sha256>."""
        out = []
        copied: set[str] = set()
        for r in rows:
            if r.get("kind") != "folder":
                out.append(r)
                continue
            root, rels = self._folder(str(r.get("kb_key") or ""))
            listing = []
            for rel, p in self._folder_files(root, rels):
                if opts.folder_copies:
                    h = hashlib.sha256()
                    try:
                        with p.open("rb") as fh:
                            for block in iter(lambda: fh.read(1024 * 1024), b""):
                                check()  # a Stop is honoured inside one big file too
                                h.update(block)
                    except OSError:
                        continue
                    digest = h.hexdigest()
                    if digest not in copied and put_file(f"files/sources/{digest}", p) is not None:
                        copied.add(digest)
                else:
                    digest, _n = _file_sha256(p)
                listing.append({"path": rel, "bytes": p.stat().st_size, "sha256": digest,
                                "copied": bool(opts.folder_copies)})
                check()
            out.append({**r, "files": listing})
        rows[:] = out  # the manifest counts the listed files
        return out

    def _schemas(self) -> dict[str, int]:
        out = {}
        with self.store._connect() as conn:
            out["sessions"] = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if self.kb is not None:
            with self.kb._connect() as conn:
                out["knowledge"] = int(conn.execute("PRAGMA user_version").fetchone()[0])
        return out

    @staticmethod
    def verify(path: Path) -> dict[str, Any]:
        """Read an archive back: every file listed once in checksums.sha256 with a matching hash, nothing unlisted,
        and the manifest agreeing. ExportError otherwise."""
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise ExportError(500, "The archive holds a file twice.")
            listed: dict[str, str] = {}
            for line in zf.read("checksums.sha256").decode("utf-8").splitlines():
                digest, _sp, name = line.partition("  ")
                listed[name] = digest
            if set(listed) != set(names) - {"checksums.sha256"}:
                raise ExportError(500, "The archive's checksums do not list every file.")
            for name, digest in listed.items():
                h = hashlib.sha256()
                with zf.open(name) as fh:
                    for block in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != digest:
                    raise ExportError(500, f"The archive's file {name} does not match its checksum.")
            manifest = json.loads(zf.read("manifest.json"))
            if {f["path"]: f["sha256"] for f in manifest["files"]} != {k: v for k, v in listed.items() if k != "manifest.json"}:
                raise ExportError(500, "The archive's manifest does not match its checksums.")
        return manifest


def _file_sha256(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


_README = """LocalMesh export
================

This .zip was made by LocalMesh (Settings -> Data, or a project's menu -> Export).
It holds chats, their messages and the context each answer saw, project instructions
and sources, and, if chosen when it was made, uploaded files, media, code agent results
and personal memory. manifest.json says what is inside.

It never holds access tokens, device tokens, API keys, mesh peer tokens, MCP server
settings, the search index, vectors, models, logs or caches.

Check it without LocalMesh:
    unzip localmesh-*.zip -d export && cd export && sha256sum -c checksums.sha256

Restore it: in LocalMesh, Projects -> ... -> Restore from archive (or Settings -> Data).
A restore always checks the file first and never replaces what is already there.
"""
