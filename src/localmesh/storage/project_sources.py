"""A project's sources (#153, 0.10.0): files uploaded into the project and KB folders linked to it, with their state.

The rows live in `sessions.db` (`project_sources`, created by SessionStore's schema step), the text in
`knowledge.db`. An uploaded file is stored once under `<localmesh dir>/projects/<project_id>/files/<sha256>` (the
name people gave it is never part of a path) and indexed as the KB source `proj:<project_id>:<sha256>`, which only
that project's chats search. A linked folder is a folder of the node's KB: the project searches the files under it.

States: `ready` (indexed completely), `partial` (a limit cut it short; the coverage is kept), `unreadable` (no text:
a scanned or encrypted PDF, an empty file; the reason is kept), `pending` (being read), `missing` (gone at the last
rescan; it drops out of the project's search at once). A missing upload's chunks go in the same step; a missing
linked folder stays in the node's KB (it belongs to the node, and other projects may link it: /api/kb/index
reconciles it), and every project that links it sees it as missing."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from localmesh.orchestrator.doc_parser import UnreadableDocument
from localmesh.storage.knowledge import INDEXABLE_EXTS, PROJECT_SOURCE_PREFIX, project_source_id, root_identity

if TYPE_CHECKING:
    from localmesh.storage.db import SessionStore
    from localmesh.storage.knowledge import KnowledgeBase

STATES = ("ready", "partial", "unreadable", "pending", "missing")
#: the states whose text a project chat searches
SEARCHABLE = ("ready", "partial")
#: why a source is unreadable, as the model is told it (#153)
UNREADABLE_REASONS = {
    "scanned_pdf": "a scanned PDF with no text",
    "encrypted": "an encrypted file",
    "empty": "the file has no text",
    "too_large": "the file is too large",
    "unsupported": "a file type that is not read",
    "parse_error": "the file could not be parsed",
}
#: one uploaded file at most (the request is refused above it, before anything is written)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
#: sources one project may hold
MAX_SOURCES = 200
MAX_NAME_CHARS = 160

_PROJECT_ID_RE = re.compile(r"^p_[0-9a-f]{16}$")
_REF_RE = re.compile(r"^ps_[0-9a-f]{16}$")
#: characters a file name may not hold: path separators, a drive colon, NUL and the other control characters
_BAD_NAME_RE = re.compile(r"[/\\:\x00-\x1f\x7f]")


class SourceError(Exception):
    """A request about a source that cannot be done; `status` is the HTTP status the API answers with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def clean_upload_name(raw: str) -> str:
    """The name an upload is shown with, or SourceError. A name that tries to be a path (`../x`, `a/b`, `C:x`,
    `..`) is refused, not rewritten: the stored file is named by its hash anyway, the name is only shown."""
    name = unicodedata.normalize("NFC", (raw or "").strip())
    if not name:
        raise SourceError(400, "The file has no name.")
    if _BAD_NAME_RE.search(name) or name in {".", ".."}:
        raise SourceError(400, "The file name cannot contain a path, '..' or control characters.")
    if len(name) > MAX_NAME_CHARS:
        raise SourceError(400, f"The file name is longer than {MAX_NAME_CHARS} characters.")
    ext = Path(name).suffix.lower()
    if ext not in INDEXABLE_EXTS:
        raise SourceError(415, f"Files of type '{ext or name}' cannot be read: use "
                               + ", ".join(sorted(INDEXABLE_EXTS)) + ".")
    return name


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ProjectSources:
    """The sources of every project on this node. `root` is the folder that holds the projects' uploads."""

    def __init__(self, store: "SessionStore", kb: "KnowledgeBase", root: Path) -> None:
        self.store = store
        self.kb = kb
        self.root = root

    # ---- paths ----

    def _project_dir(self, project_id: str) -> Path:
        if not _PROJECT_ID_RE.match(project_id or ""):
            raise SourceError(404, "Project not found.")
        base = self.root.resolve()
        path = (base / project_id).resolve()
        if path.parent != base:  # never outside the projects' folder, whatever the id
            raise SourceError(404, "Project not found.")
        return path

    def _file_path(self, project_id: str, sha256: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
            raise SourceError(500, "Corrupt source row.")
        return self._project_dir(project_id) / "files" / sha256

    # ---- rows ----

    @staticmethod
    def _row(r: sqlite3.Row) -> dict[str, Any]:
        row = dict(r)
        raw = row.pop("state_detail", "") or ""
        try:
            detail = json.loads(raw) if raw else {}
        except ValueError:
            detail = {"text": raw}
        # keys starting with "_" stay on the server (a linked folder's absolute path)
        row["detail"] = {k: v for k, v in detail.items() if not str(k).startswith("_")} if isinstance(detail, dict) else {}
        row.pop("kb_key", None)  # a server-side key (a folder identity): the UI does not need it
        row.pop("sha256", None)
        return row

    def _get(self, conn: sqlite3.Connection, project_id: str, ref: str) -> Optional[sqlite3.Row]:
        if not _REF_RE.match(ref or ""):
            return None
        return conn.execute("SELECT * FROM project_sources WHERE source_ref = ? AND project_id = ?",
                            (ref, project_id)).fetchone()

    def _require_project(self, conn: sqlite3.Connection, project_id: str) -> None:
        if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
            raise SourceError(404, "Project not found.")

    def _set_state(self, ref: str, state: str, detail: dict[str, Any]) -> None:
        with self.store._connect() as conn:
            conn.execute("UPDATE project_sources SET state = ?, state_detail = ? WHERE source_ref = ?",
                         (state, json.dumps(detail, ensure_ascii=False), ref))

    def _set_folder_state(self, kb_key: str, state: str, detail: dict[str, Any]) -> None:
        """The same state on every project's link to one KB folder: the folder is one, so is its state."""
        with self.store._connect() as conn:
            conn.execute("UPDATE project_sources SET state = ?, state_detail = ? WHERE kind = 'folder' AND kb_key = ?",
                         (state, json.dumps(detail, ensure_ascii=False), kb_key))

    def _one(self, project_id: str, ref: str) -> dict[str, Any]:
        with self.store._connect() as conn:
            row = self._get(conn, project_id, ref)
        if row is None:
            raise SourceError(404, "Source not found.")
        return self._row(row)

    def list(self, project_id: str) -> list[dict[str, Any]]:
        with self.store._connect() as conn:
            self._require_project(conn, project_id)
            rows = conn.execute("SELECT * FROM project_sources WHERE project_id = ? ORDER BY added_at DESC, source_ref",
                                (project_id,)).fetchall()
        return [self._row(r) for r in rows]

    def summary(self, project_id: str) -> dict[str, int]:
        """How many sources the project has in each state (every state present, 0 included)."""
        counts = dict.fromkeys(STATES, 0)
        with self.store._connect() as conn:
            for r in conn.execute("SELECT state, COUNT(*) AS n FROM project_sources WHERE project_id = ? GROUP BY state",
                                  (project_id,)):
                counts[str(r["state"])] = int(r["n"])
        counts["total"] = sum(counts[s] for s in STATES)
        return counts

    def scope(self, project_id: str) -> set[str]:
        """What a chat of this project searches: the KB keys of its readable sources (none: it searches nothing)."""
        marks = ",".join("?" * len(SEARCHABLE))
        with self.store._connect() as conn:
            return {str(r["kb_key"]) for r in conn.execute(
                f"SELECT kb_key FROM project_sources WHERE project_id = ? AND state IN ({marks})",
                (project_id, *SEARCHABLE))}

    def unreadable(self, project_id: str) -> "builtins.list[tuple[str, str]]":
        """The project's sources that could not be read, as (name, reason) for the model and Context used (#153)."""
        out: builtins.list[tuple[str, str]] = []
        with self.store._connect() as conn:
            for r in conn.execute("SELECT display_name, state_detail FROM project_sources WHERE project_id = ? AND"
                                  " state = 'unreadable' ORDER BY added_at, source_ref", (project_id,)):
                try:
                    detail = json.loads(r["state_detail"] or "{}")
                except ValueError:
                    detail = {}
                reason = str(detail.get("reason") or "") if isinstance(detail, dict) else ""
                out.append((str(r["display_name"]), UNREADABLE_REASONS.get(reason, "it could not be read")))
        return out

    def has_upload_named(self, project_id: str, name: str) -> bool:
        """Whether the project still holds an uploaded file with this name (not missing): an excerpt of an upload
        that is gone from the index was then replaced by a newer version, not removed (#153)."""
        with self.store._connect() as conn:
            return conn.execute(
                "SELECT 1 FROM project_sources WHERE project_id = ? AND kind = 'file' AND display_name = ?"
                " AND state != 'missing' LIMIT 1", (project_id, name)).fetchone() is not None

    def linked_roots(self, project_id: str) -> set[str]:
        """The identities of the KB folders linked to the project."""
        with self.store._connect() as conn:
            return {str(r["kb_key"]) for r in conn.execute(
                "SELECT kb_key FROM project_sources WHERE project_id = ? AND kind = 'folder'", (project_id,))}

    def _insert(self, conn: sqlite3.Connection, project_id: str, *, kind: str, kb_key: str, name: str,
                sha256: Optional[str] = None, size: Optional[int] = None) -> str:
        n = int(conn.execute("SELECT COUNT(*) FROM project_sources WHERE project_id = ?", (project_id,)).fetchone()[0])
        if n >= MAX_SOURCES:
            raise SourceError(409, f"A project holds at most {MAX_SOURCES} sources: remove one first.")
        ref = "ps_" + secrets.token_hex(8)
        conn.execute(
            "INSERT INTO project_sources (source_ref, project_id, kind, kb_key, display_name, sha256, bytes, state,"
            " state_detail, added_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', ?)",
            (ref, project_id, kind, kb_key, name, sha256, size, _now()),
        )
        return ref

    # ---- uploads ----

    def add_upload(self, project_id: str, name: str, data: bytes) -> dict[str, Any]:
        """Store and index one uploaded file. The same bytes uploaded again into the same project give back the
        source that holds them (`duplicate`); the same name with other bytes is another source."""
        shown = clean_upload_name(name)
        if len(data) > MAX_UPLOAD_BYTES:
            raise SourceError(413, f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        sha = hashlib.sha256(data).hexdigest()
        target = self._file_path(project_id, sha)
        key = project_source_id(project_id, sha)
        with self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # the project check, the duplicate check and the insert see the same rows
            self._require_project(conn, project_id)
            dup = conn.execute("SELECT * FROM project_sources WHERE project_id = ? AND kind = 'file' AND sha256 = ?",
                               (project_id, sha)).fetchone()
            if dup is not None and dup["state"] != "missing":
                return {**self._row(dup), "duplicate": True}
            if dup is not None:  # uploaded again after it went missing: the same source comes back
                ref = str(dup["source_ref"])
                conn.execute("UPDATE project_sources SET display_name = ?, bytes = ?, state = 'pending',"
                             " state_detail = '' WHERE source_ref = ?", (shown, len(data), ref))
            else:
                ref = self._insert(conn, project_id, kind="file", kb_key=key, name=shown, sha256=sha, size=len(data))
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tmp = target.with_name(f".{sha}.{secrets.token_hex(4)}.part")
                tmp.write_bytes(data)
                os.replace(tmp, target)
        self._index_file(ref, data, shown, key)
        return self._one(project_id, ref)

    def _index_file(self, ref: str, data: bytes, shown: str, key: str) -> None:
        try:
            chunks, coverage = self.kb.index_document(data, shown, source_id=key, display_name=shown)
        except UnreadableDocument as exc:
            self._set_state(ref, "unreadable", {"reason": exc.reason, "message": str(exc)})
            return
        except Exception as exc:  # a parser failure: the reason is kept, nothing half-indexed stays searchable
            self.kb.remove_source(key)
            self._set_state(ref, "unreadable", {"reason": "parse_error", "message": type(exc).__name__})
            return
        if coverage:
            self._set_state(ref, "partial", {"chunks": chunks, **coverage})
        else:
            self._set_state(ref, "ready", {"chunks": chunks})

    # ---- folders ----

    def link_folder(self, project_id: str, *, root_id: Optional[str] = None, path: Optional[Path] = None) -> dict[str, Any]:
        """Link a KB folder to the project: one the node has already indexed (`root_id`), or a folder to index now
        (`path`, with the KB's refusal of a whole disk or home folder). Linking the same folder again gives back
        its source (`duplicate`)."""
        stats: Optional[dict[str, Any]] = None
        if path is not None:
            if not path.expanduser().is_absolute():  # never relative to the server's working folder
                path = Path.home() / path
            # the project and its room first: nothing is indexed for a request that is refused anyway
            with self.store._connect() as conn:
                self._require_project(conn, project_id)
                dup = conn.execute("SELECT 1 FROM project_sources WHERE project_id = ? AND kind = 'folder'"
                                   " AND kb_key = ?", (project_id, root_identity(path.expanduser().resolve()))).fetchone()
                n = int(conn.execute("SELECT COUNT(*) FROM project_sources WHERE project_id = ?",
                                     (project_id,)).fetchone()[0])
            if dup is None and n >= MAX_SOURCES:
                raise SourceError(409, f"A project holds at most {MAX_SOURCES} sources: remove one first.")
            try:
                stats = self.kb.index_folder(path)
            except FileNotFoundError as exc:
                raise SourceError(404, str(exc)) from exc
            except ValueError as exc:
                raise SourceError(400, str(exc)) from exc
            folder = path.expanduser().resolve()
            root_id, name = root_identity(folder), folder.name
        else:
            known = {r["root_id"]: r for r in self.kb.roots()}
            found = self.kb.root_path(root_id) if root_id and root_id in known else None
            if not root_id or found is None:
                raise SourceError(404, "This folder is not in the Knowledge Base of this node.")
            folder, name = found, str(known[root_id]["name"])
        with self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._require_project(conn, project_id)
            dup = conn.execute("SELECT * FROM project_sources WHERE project_id = ? AND kind = 'folder' AND kb_key = ?",
                               (project_id, root_id)).fetchone()
            if dup is not None and stats is None:
                return {**self._row(dup), "duplicate": True}
            ref = str(dup["source_ref"]) if dup is not None else self._insert(
                conn, project_id, kind="folder", kb_key=root_id, name=name)
        self._folder_state(ref, root_id, stats, folder)
        return self._one(project_id, ref)

    def _folder_state(self, ref: str, root_id: str, stats: Optional[dict[str, Any]], folder: Path) -> None:
        """`_path` is kept (server side only) so a rescan finds the folder again after it went missing. After the
        folder was indexed (`stats`), every project that links it gets the new state."""
        if stats is None:
            files = [r for r in self.kb.roots() if r["root_id"] == root_id]
            where = self.kb.root_path(root_id)
            if not files or (where is not None and not where.is_dir()):
                # not indexed, or the folder is gone (its old chunks are still in the node's KB): not searched
                self._set_state(ref, "missing", {"reason": "folder_gone", "_path": str(folder)})
                return
            self._set_state(ref, "ready", {"files": files[0]["files"], "chunks": files[0]["chunks"],
                                           "_path": str(folder)})
            return
        detail = {"_path": str(folder), "files": int(stats.get("files_indexed", 0)), "chunks": int(stats.get("chunks_indexed", 0)),
                  "files_failed": int(stats.get("files_failed", 0)), "files_skipped": int(stats.get("files_skipped", 0)),
                  "files_removed": int(stats.get("files_removed", 0)), "truncated": bool(stats.get("truncated"))}
        partial = not stats.get("complete") or detail["files_failed"] or detail["files_skipped"]
        self._set_folder_state(root_id, "partial" if partial else "ready", detail)

    # ---- rescan, remove ----

    def rescan(self, project_id: str, ref: str) -> dict[str, Any]:
        """Read a source again. An upload whose file is gone becomes `missing` and its chunks go in the same step. A
        linked folder that is gone (or on a drive that is not mounted) becomes `missing` in every project that
        links it, so none of them searches it; the node's KB keeps its index (a project never deletes it)."""
        with self.store._connect() as conn:
            row = self._get(conn, project_id, ref)
        if row is None:
            raise SourceError(404, "Source not found.")
        key = str(row["kb_key"])
        if row["kind"] == "file":
            target = self._file_path(project_id, str(row["sha256"]))
            if not target.is_file():
                self.kb.remove_source(key)
                self._set_state(ref, "missing", {"reason": "file_gone"})
            else:
                self._set_state(ref, "pending", {})
                self._index_file(ref, target.read_bytes(), str(row["display_name"]), key)
        else:
            try:
                saved = json.loads(row["state_detail"] or "{}").get("_path")
            except (ValueError, AttributeError):
                saved = None
            folder = self.kb.root_path(key) or (Path(saved) if saved else None)
            if folder is None or not folder.is_dir():
                self._set_folder_state(key, "missing",
                                       {"reason": "folder_gone", **({"_path": str(folder)} if folder else {})})
            else:
                try:
                    stats = self.kb.index_folder(folder)
                except (FileNotFoundError, ValueError) as exc:
                    raise SourceError(400, str(exc)) from exc
                self._folder_state(ref, key, stats, folder)
        return self._one(project_id, ref)

    def remove(self, project_id: str, ref: str) -> bool:
        """Take a source out of the project. An upload's file and chunks go with it; a linked folder stays in the
        node's KB (it was only linked)."""
        with self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._get(conn, project_id, ref)
            if row is None:
                return False
            conn.execute("DELETE FROM project_sources WHERE source_ref = ?", (ref,))
        if row["kind"] == "file":
            self.kb.remove_source(str(row["kb_key"]))
            self._file_path(project_id, str(row["sha256"])).unlink(missing_ok=True)
        return True

    def drop_project(self, project_id: str) -> None:
        """After a project is deleted (its rows go with it in SessionStore.delete_project): its uploaded files and
        their chunks."""
        try:
            folder = self._project_dir(project_id)
        except SourceError:
            return
        self.kb.remove_prefix(f"{PROJECT_SOURCE_PREFIX}{project_id}:")
        shutil.rmtree(folder, ignore_errors=True)
