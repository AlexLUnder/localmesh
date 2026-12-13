"""Restore an export archive (#154, 0.10.0, step 10): a dry run first, always, then one transaction.

**Inspect (dry run).** The upload is written to a staging folder (`<data dir>/restore/<inspect id>/`, removed when
the restore is done or cancelled, or after 24 hours) and checked before anything is unpacked:

* every entry name is a plain relative path (no `..`, no absolute path, no drive letter, no backslash, no control
  character) and no entry is a link;
* no entry is a credential file (`token`, `devices.json`, `mesh_state.json`, `mcp.yaml`, `custom_models.yaml`, in
  any folder): an archive that holds one is refused, and nothing of it is written;
* zip-bomb limits: the number of entries, the total unpacked size, and the compression ratio of each entry and of
  the whole archive (and the free disk space);
* `manifest.json` names a known format, and a `format_version` this LocalMesh can read (a newer one is refused:
  "update LocalMesh");
* every name fits the archive layout export.py writes, and nothing else;
* every file matches its SHA-256 in `checksums.sha256`, every file is listed there, and the manifest agrees.

Then the rows are compared with this node's: what will be **added**, what is already **present and identical**
(skipped), and each **conflict** (an id that exists with different content) with its choices: keep both (`copy`,
the default: new ids, the name gets "(restored)"), `merge` (projects only: add what is missing, change nothing) or
`skip`. There is no "replace": a restore never deletes or overwrites anything.

**Apply.** The files are copied to temporary names next to their final ones (each checked against its hash again),
the rows are written in one transaction on sessions.db (the only database a restore writes; the search index is
rebuilt afterwards by reading the sources again), the temporary files are renamed, and only then is the transaction
committed. Any failure or a Stop rolls the transaction back and removes every file it copied: the install is left
as it was. Ids are kept unless they are taken; a new id goes through one mapping, so every reference (`session_id`,
`project_id`, `variant_of`, message ids in `message_context` and Canvas items, library ids) follows it.

Files are only ever written under the chats' uploads folder, the library and the projects' uploads folder of this
node, and never under a name an export never opens.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from localmesh.storage.export import COLUMNS, FORMAT, FORMAT_VERSION, NEVER_OPENED

if TYPE_CHECKING:
    from localmesh.storage.db import SessionStore
    from localmesh.storage.library import MediaLibrary
    from localmesh.storage.project_sources import ProjectSources

#: the largest upload accepted (bytes)
MAX_ARCHIVE_BYTES = 16 * 1024**3
#: the most an archive may unpack to (bytes)
MAX_UNPACKED_BYTES = 32 * 1024**3
#: the most entries an archive may hold
MAX_ENTRIES = 200_000
#: the highest compression ratio accepted for an entry (or the whole archive) larger than RATIO_MIN_BYTES
MAX_RATIO = 200
RATIO_MIN_BYTES = 1024**2
#: manifest.json and checksums.sha256 are read into memory: at most this many bytes each
MAX_META_BYTES = 64 * 1024**2
#: a staging folder is removed after this long, whatever happened to the dialog
KEEP_STAGING_S = 24 * 3600
#: a temporary file of an interrupted apply is removed after this long
KEEP_TEMP_S = 3600
#: the choices of a conflict; there is no "replace"
CHOICES = ("copy", "merge", "skip")
#: what a copy's name gets when the client sends nothing
DEFAULT_SUFFIX = " (restored)"

_SECRET_NAMES = frozenset(n.lower() for n in NEVER_OPENED)
_INSPECT_RE = re.compile(r"^ri_[0-9a-f]{16}$")
_PROJECT_ID_RE = re.compile(r"^p_[0-9a-f]{16}$")
_SOURCE_REF_RE = re.compile(r"^ps_[0-9a-f]{16}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_MEDIA_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MEDIA_KINDS = ("image", "video", "part", "music")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
#: every name an archive may hold (export.py's layout); anything else is refused
_LAYOUT = re.compile(
    r"^(?:manifest\.json|checksums\.sha256|README\.txt"
    r"|data/(?:" + "|".join(COLUMNS) + r")\.jsonl"
    r"|files/sources/[0-9a-f]{64}"
    r"|files/media/[A-Za-z0-9_-]{4,64}/[A-Za-z0-9_.-]{1,64}"
    r"|files/agent/[A-Za-z0-9_-]{1,80}\.json"
    r"|files/attachments/[A-Za-z0-9_-]{1,200}/[^/\\:\x00-\x1f\x7f]{1,255})$"
)


class RestoreError(Exception):
    """A restore that cannot be done. `status`: the HTTP status; `code`: what the dialog says about it."""

    def __init__(self, status: int, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


class RestoreCancelled(Exception):
    """The restore was stopped before its commit: nothing was written."""


def _rename(src: Path, dst: Path) -> None:
    """A temporary file or folder takes its final name (a module function, so tests can fail it halfway)."""
    os.replace(src, dst)


def unsafe_name(name: str) -> Optional[str]:
    """Why a zip entry name is unsafe to unpack ("..", absolute, drive, backslash, control characters), or None."""
    if not name or len(name) > 1024:
        return "an empty or overlong name"
    if "\\" in name:
        return "a backslash in a name"
    if name.startswith("/") or _DRIVE_RE.match(name):
        return "an absolute path"
    if _CTRL_RE.search(name):
        return "a control character in a name"
    parts = name.rstrip("/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        return "a '..' or empty path part"
    return None


def _is_link(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _secret_part(name: str) -> bool:
    return any(p.lower() in _SECRET_NAMES for p in name.rstrip("/").split("/"))


def _safe_key(session_id: str) -> str:
    from localmesh.storage.db import SessionStore

    return SessionStore._safe_session_key(session_id)


def _inside(base: Path, target: Path) -> bool:
    try:
        return target.resolve().is_relative_to(base.resolve())
    except (OSError, RuntimeError):
        return False


def _new_id(prefix: str, taken: set[str]) -> str:
    while True:
        out = prefix + secrets.token_hex(8)
        if out not in taken:
            taken.add(out)
            return out


def _text(v: Any, default: str = "") -> str:
    return v if isinstance(v, str) else default


def _int(v: Any, default: int = 0) -> int:
    return int(v) if isinstance(v, (int, float)) else default


# ---- the archive, unpacked and checked ----------------------------------------------------------------------


@dataclass
class Archive:
    root: Path  # the unpacked files
    manifest: dict[str, Any]
    hashes: dict[str, str]  # archive path -> sha256
    rows: dict[str, list[dict[str, Any]]]
    media: list[dict[str, Any]]  # clean meta.json of each library item
    attachments: dict[str, list[str]]  # uploads key -> file names


def _row_error(table: str, line: int, what: str) -> RestoreError:
    return RestoreError(422, f"data/{table}.jsonl, line {line}: {what}.", "bad_data")


def _check_row(table: str, line: int, r: dict[str, Any]) -> dict[str, Any]:
    """Only the allowlisted columns, with the types the tables need; RestoreError for a row that cannot be one."""
    out = {k: r[k] for k in COLUMNS[table] if k in r}

    def need_text(*keys: str) -> None:
        for k in keys:
            if not isinstance(out.get(k), str):
                raise _row_error(table, line, f"'{k}' is missing")

    if table == "projects":
        need_text("project_id", "name", "created_at", "updated_at")
        if not _PROJECT_ID_RE.match(out["project_id"]):
            raise _row_error(table, line, "not a project id")
    elif table == "sessions":
        need_text("session_id", "created_at", "updated_at")
        sid = out["session_id"]
        if not sid.strip() or len(sid) > 200 or _CTRL_RE.search(sid):
            raise _row_error(table, line, "not a chat id")
        out["title"] = _text(out.get("title"))
        if out.get("project_id") is not None and not _PROJECT_ID_RE.match(_text(out.get("project_id"))):
            out["project_id"] = None
    elif table == "messages":
        need_text("session_id", "role", "content", "created_at")
        if not isinstance(out.get("id"), int):
            raise _row_error(table, line, "the message has no id")
    elif table == "message_context":
        need_text("kind")
        if not isinstance(out.get("message_id"), int) or not isinstance(out.get("ord"), int):
            raise _row_error(table, line, "the context row has no message")
    elif table == "project_sources":
        need_text("source_ref", "project_id", "kind", "kb_key", "display_name", "added_at")
        if not _SOURCE_REF_RE.match(out["source_ref"]) or out["kind"] not in ("file", "folder"):
            raise _row_error(table, line, "not a source")
        if out["kind"] == "file" and not _SHA_RE.match(_text(out.get("sha256"))):
            raise _row_error(table, line, "an uploaded file without its SHA-256")
    elif table == "project_items":
        need_text("item_ref", "project_id", "kind", "ref", "created_at")
        if out["kind"] not in ("media", "agent", "canvas") or len(out["item_ref"]) > 80:
            raise _row_error(table, line, "not a project item")
    elif table == "memory_items":
        need_text("memory_id", "text", "created_at", "updated_at")
        if len(out["memory_id"]) > 200:
            raise _row_error(table, line, "not a memory item")
    return out


# ---- the plan -------------------------------------------------------------------------------------------------


@dataclass
class Plan:
    total: int = 0  # elements written: projects, chats, sources, items, media, memory
    adds: dict[str, int] = field(default_factory=dict)
    same: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    projects: list[dict[str, Any]] = field(default_factory=list)
    sessions: list[tuple[dict[str, Any], str]] = field(default_factory=list)  # (row with target id, archive id)
    same_msgs: dict[int, int] = field(default_factory=dict)  # archive message id -> existing id (identical chats)
    sources: list[dict[str, Any]] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)
    memory: list[dict[str, Any]] = field(default_factory=list)
    media: list[tuple[dict[str, Any], str]] = field(default_factory=list)  # (meta with target id, archive id)
    files: list[tuple[str, Path]] = field(default_factory=list)  # (archive path, destination)
    media_map: dict[str, str] = field(default_factory=dict)

    def add(self, what: str, n: int = 1) -> None:
        self.adds[what] = self.adds.get(what, 0) + n

    def same_(self, what: str, n: int = 1) -> None:
        self.same[what] = self.same.get(what, 0) + n

    def skip(self, what: str, n: int = 1) -> None:
        self.skipped[what] = self.skipped.get(what, 0) + n


@dataclass
class _Db:
    """What the plan needs to know about this node, read once."""

    projects: dict[str, dict[str, Any]]
    sessions: dict[str, str]  # session id -> title (only the archive's ids)
    msgs: dict[str, list[tuple[int, str, str, str]]]  # session id -> (id, role, content, created_at)
    source_keys: set[tuple[str, str, str]]  # (project, kind, kb_key)
    source_refs: set[str]
    item_keys: set[tuple[str, str, str]]  # (project, kind, ref)
    item_refs: set[str]
    memory: Optional[dict[str, tuple[str, Optional[str]]]]  # None: this node has no personal memory
    all_project_ids: set[str]
    all_session_ids: set[str]
    columns: dict[str, list[str]]


class Restorer:
    """Restores archives into this node. `staging_root`: where uploads are unpacked; `projects_root`: the projects'
    uploads (`<root>/<pid>/files/<sha256>`)."""

    def __init__(self, store: "SessionStore", *, projects_root: Path, staging_root: Path,
                 library: Optional["MediaLibrary"] = None, sources: Optional["ProjectSources"] = None) -> None:
        self.store = store
        self.projects_root = projects_root
        self.staging_root = staging_root
        self.library = library
        self.sources = sources
        self._lock = threading.Lock()  # one apply at a time
        try:
            self.sweep()
        except OSError:
            pass

    # ---- staging ----

    def sweep(self) -> None:
        """Staging folders older than KEEP_STAGING_S, and temporary files an interrupted apply left behind."""
        now = time.time()
        if self.staging_root.is_dir():
            for d in self.staging_root.iterdir():
                try:
                    if d.is_dir() and not d.is_symlink() and _INSPECT_RE.match(d.name) \
                            and now - d.stat().st_mtime > KEEP_STAGING_S:
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    continue
        bases = [self.store.uploads_dir, self.projects_root]
        if self.library is not None:
            bases.append(self.library.root)
        for base in bases:
            if not base.is_dir():
                continue
            for p in [*base.glob(".restore-*"), *base.glob("*/.*.restore-*.part"), *base.glob("*/files/.*.restore-*.part")]:
                try:
                    if now - p.stat().st_mtime > KEEP_TEMP_S:
                        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                except OSError:
                    continue

    def begin(self) -> tuple[str, Path]:
        """A new staging folder: (inspect id, the path the upload is written to)."""
        self.sweep()
        self.staging_root.mkdir(parents=True, exist_ok=True)
        inspect_id = "ri_" + secrets.token_hex(8)
        d = self.staging_root / inspect_id
        d.mkdir()
        return inspect_id, d / "archive.zip"

    def _dir(self, inspect_id: str) -> Path:
        if not _INSPECT_RE.match(inspect_id or ""):
            raise RestoreError(404, "No such restore: upload the archive again.", "gone")
        d = self.staging_root / inspect_id
        if not d.is_dir():
            raise RestoreError(404, "This restore is no longer on this node (over 24 hours old, or done): upload the "
                                    "archive again.", "gone")
        return d

    def discard(self, inspect_id: str) -> bool:
        try:
            d = self._dir(inspect_id)
        except RestoreError:
            return False
        shutil.rmtree(d, ignore_errors=True)
        return True

    # ---- inspect ----

    def inspect(self, inspect_id: str, name: str = "") -> dict[str, Any]:
        """Check and unpack the uploaded archive, then compare it with this node. Nothing outside the staging
        folder is written. RestoreError (and the staging folder removed) when the archive is refused."""
        d = self._dir(inspect_id)
        try:
            manifest, hashes = self._unpack(d / "archive.zip", d / "x")
            ar = self._load(d / "x", manifest, hashes)
            plan = self._plan(ar, {}, DEFAULT_SUFFIX)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        size = (d / "archive.zip").stat().st_size
        (d / "archive.zip").unlink()  # the unpacked copy is what a restore reads
        info = {"name": (name or "archive.zip")[:200], "bytes": size}
        (d / "info.json").write_text(json.dumps(info), encoding="utf-8")
        return self._report(inspect_id, info, ar, plan)

    def report(self, inspect_id: str) -> dict[str, Any]:
        """The report again (the dialog going back a step), against this node as it is now."""
        d = self._dir(inspect_id)
        ar = self._reload(d)
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        return self._report(inspect_id, info, ar, self._plan(ar, {}, DEFAULT_SUFFIX))

    def _reload(self, d: Path) -> Archive:
        x = d / "x"
        manifest = json.loads((x / "manifest.json").read_text(encoding="utf-8"))
        hashes = json.loads((d / "hashes.json").read_text(encoding="utf-8"))
        return self._load(x, manifest, hashes)

    def _unpack(self, src: Path, out: Path) -> tuple[dict[str, Any], dict[str, str]]:
        try:
            zf = zipfile.ZipFile(src)
        except (zipfile.BadZipFile, OSError):
            raise RestoreError(400, "This file is not a .zip archive.", "not_zip") from None
        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_ENTRIES:
                raise RestoreError(413, f"The archive holds more than {MAX_ENTRIES} files.", "too_large")
            names: set[str] = set()
            total = 0
            files: list[zipfile.ZipInfo] = []
            for info in infos:
                why = unsafe_name(info.filename)
                if why or _is_link(info):
                    raise RestoreError(400, f"The archive has an unsafe entry ({why or 'a link'}): it is refused.",
                                       "unsafe_path")
                if _secret_part(info.filename):
                    raise RestoreError(400, "The archive holds a credential file (a token or key file): it is refused.",
                                       "credentials")
                if info.flag_bits & 0x1:
                    raise RestoreError(400, "The archive is encrypted.", "unsafe_path")
                if info.filename in names:
                    raise RestoreError(400, "The archive holds a file twice.", "bad_layout")
                names.add(info.filename)
                if info.is_dir():
                    continue
                total += info.file_size
                if info.file_size > RATIO_MIN_BYTES and info.file_size > MAX_RATIO * max(info.compress_size, 1):
                    raise RestoreError(413, "The archive is compressed too much to be a LocalMesh export (a zip bomb?).",
                                       "too_large")
                files.append(info)
            if total > MAX_UNPACKED_BYTES:
                raise RestoreError(413, f"The archive unpacks to more than {MAX_UNPACKED_BYTES // 1024**3} GB.", "too_large")
            if total > RATIO_MIN_BYTES and total > MAX_RATIO * max(src.stat().st_size, 1):
                raise RestoreError(413, "The archive is compressed too much to be a LocalMesh export (a zip bomb?).",
                                   "too_large")
            # the format first: a newer archive may have another layout, and it is told so
            if "manifest.json" not in names:
                raise RestoreError(422, "This is not a LocalMesh export (no manifest.json).", "bad_format")
            raw = self._read_small(zf, "manifest.json")
            try:
                manifest = json.loads(raw)
            except ValueError:
                raise RestoreError(422, "The archive's manifest.json cannot be read.", "bad_format") from None
            if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
                raise RestoreError(422, "This is not a LocalMesh export.", "bad_format")
            version = manifest.get("format_version")
            if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                raise RestoreError(422, "The archive's format version cannot be read.", "bad_format")
            if version > FORMAT_VERSION:
                raise RestoreError(422, f"The archive was made by a newer LocalMesh (archive format {version}): update "
                                        "LocalMesh to restore it.", "newer_format")
            for info in files:
                if not _LAYOUT.match(info.filename):
                    raise RestoreError(400, f"The archive holds a file a LocalMesh export never has ({info.filename[:120]}).",
                                       "bad_layout")
            if "checksums.sha256" not in names:
                raise RestoreError(422, "The archive has no checksums.sha256.", "bad_format")
            listed: dict[str, str] = {}
            for line in self._read_small(zf, "checksums.sha256").decode("utf-8", "replace").splitlines():
                digest, _sp, name = line.partition("  ")
                if not _SHA_RE.match(digest) or not name or name in listed:
                    raise RestoreError(422, "The archive's checksums.sha256 cannot be read.", "bad_format")
                listed[name] = digest
            present = {i.filename for i in files} - {"checksums.sha256"}
            if set(listed) != present:
                raise RestoreError(422, "The archive's checksums do not list exactly its files: it was changed.",
                                   "hash_mismatch")
            mfiles = manifest.get("files")
            if not isinstance(mfiles, list) or not all(isinstance(f, dict) for f in mfiles) \
                    or {str(f.get("path")): str(f.get("sha256")) for f in mfiles} != {k: v for k, v in listed.items()
                                                                                       if k != "manifest.json"}:
                raise RestoreError(422, "The archive's manifest does not match its checksums: it was changed.",
                                   "hash_mismatch")
            try:
                free = shutil.disk_usage(out.parent).free
            except OSError:
                free = None
            if free is not None and free < total + 256 * 1024**2:
                raise RestoreError(507, "Not enough free disk space to unpack the archive.", "no_space")
            out.mkdir(parents=True, exist_ok=True)
            base = out.resolve()
            for info in files:
                if info.filename == "checksums.sha256":
                    continue
                target = out / info.filename
                if not target.resolve().is_relative_to(base):  # unreachable after unsafe_name, kept as a backstop
                    raise RestoreError(400, "The archive has an unsafe entry: it is refused.", "unsafe_path")
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                written = 0
                try:
                    with zf.open(info) as fh, target.open("xb") as dst:
                        for block in iter(lambda: fh.read(1024 * 1024), b""):
                            written += len(block)
                            if written > info.file_size:
                                raise RestoreError(413, "An entry is larger than the archive says.", "too_large")
                            h.update(block)
                            dst.write(block)
                except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError):
                    raise RestoreError(422, f"The file {info.filename[:120]} cannot be unpacked: the archive is "
                                            "damaged.", "hash_mismatch") from None
                if h.hexdigest() != listed[info.filename]:
                    raise RestoreError(422, f"The file {info.filename[:120]} does not match its SHA-256: the archive was "
                                            "changed or damaged, and it is refused.", "hash_mismatch")
        (out.parent / "hashes.json").write_text(json.dumps(listed), encoding="utf-8")
        return manifest, listed

    @staticmethod
    def _read_small(zf: zipfile.ZipFile, name: str) -> bytes:
        info = zf.getinfo(name)
        if info.file_size > MAX_META_BYTES:
            raise RestoreError(413, f"The archive's {name} is too large.", "too_large")
        return zf.read(name)

    def _load(self, x: Path, manifest: dict[str, Any], hashes: dict[str, str]) -> Archive:
        rows: dict[str, list[dict[str, Any]]] = {}
        for table in COLUMNS:
            p = x / "data" / f"{table}.jsonl"
            out: list[dict[str, Any]] = []
            if p.is_file():
                with p.open("r", encoding="utf-8") as fh:
                    for n, line in enumerate(fh, 1):
                        if not line.strip():
                            continue
                        try:
                            r = json.loads(line)
                        except ValueError:
                            raise _row_error(table, n, "not JSON") from None
                        if not isinstance(r, dict):
                            raise _row_error(table, n, "not an object")
                        out.append(_check_row(table, n, r))
            rows[table] = out
        for table, key in (("projects", "project_id"), ("sessions", "session_id"), ("messages", "id"),
                           ("project_sources", "source_ref"), ("project_items", "item_ref"), ("memory_items", "memory_id")):
            ids = [r[key] for r in rows[table]]
            if len(ids) != len(set(ids)):
                raise RestoreError(422, f"data/{table}.jsonl holds an id twice.", "bad_data")
        media: list[dict[str, Any]] = []
        mroot = x / "files" / "media"
        if mroot.is_dir():
            for d in sorted(mroot.iterdir()):
                meta_p = d / "meta.json"
                if not meta_p.is_file():
                    continue
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except ValueError:
                    raise RestoreError(422, f"files/media/{d.name}/meta.json cannot be read.", "bad_data") from None
                if not isinstance(meta, dict) or meta.get("id") != d.name or meta.get("kind") not in _MEDIA_KINDS:
                    raise RestoreError(422, f"files/media/{d.name}/meta.json is not a library item.", "bad_data")
                names = [n for n in meta.get("files") or [] if isinstance(n, str)]
                if any(not _MEDIA_NAME_RE.match(n) or n == "meta.json" or not (d / n).is_file() for n in names):
                    raise RestoreError(422, f"files/media/{d.name} does not hold the files its meta.json lists.",
                                       "bad_data")
                raw_extra = meta.get("extra")
                extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
                media.append({"id": d.name, "kind": meta["kind"], "prompt": _text(meta.get("prompt"))[:2000],
                              "created": meta.get("created") if isinstance(meta.get("created"), (int, float)) else time.time(),
                              "session_id": meta.get("session_id") if isinstance(meta.get("session_id"), str) else None,
                              "files": names, "protected": bool(meta.get("protected")),
                              "extra": {str(k): v for k, v in extra.items()
                                        if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) <= 200)},
                              "_hashes": sorted((n, hashes.get(f"files/media/{d.name}/{n}", "")) for n in names)})
        attachments: dict[str, list[str]] = {}
        aroot = x / "files" / "attachments"
        if aroot.is_dir():
            for d in sorted(aroot.iterdir()):
                if d.is_dir():
                    attachments[d.name] = sorted(p.name for p in d.iterdir() if p.is_file())
        return Archive(root=x, manifest=manifest, hashes=hashes, rows=rows, media=media, attachments=attachments)

    # ---- comparing with this node ----

    def _read_db(self, ar: Archive) -> _Db:
        sids = [s["session_id"] for s in ar.rows["sessions"]]
        conn = sqlite3.connect(str(self.store.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN")
            cols = {t: [str(r[1]) for r in conn.execute(f"PRAGMA table_info({t})").fetchall()] for t in COLUMNS}
            projects = {str(r["project_id"]): dict(r) for r in conn.execute("SELECT * FROM projects")}
            all_sids = {str(r[0]) for r in conn.execute("SELECT session_id FROM sessions")}
            sessions: dict[str, str] = {}
            msgs: dict[str, list[tuple[int, str, str, str]]] = {}
            present = [s for s in sids if s in all_sids]
            for i in range(0, len(present), 500):
                chunk = present[i:i + 500]
                marks = ",".join("?" * len(chunk))
                for r in conn.execute(f"SELECT session_id, title FROM sessions WHERE session_id IN ({marks})", chunk):
                    sessions[str(r[0])] = str(r[1])
                for r in conn.execute(f"SELECT id, session_id, role, content, created_at FROM messages"
                                      f" WHERE session_id IN ({marks}) ORDER BY id", chunk):
                    msgs.setdefault(str(r[1]), []).append((int(r[0]), str(r[2]), str(r[3]), str(r[4])))
            source_keys = {(str(r[0]), str(r[1]), str(r[2]))
                           for r in conn.execute("SELECT project_id, kind, kb_key FROM project_sources")}
            source_refs = {str(r[0]) for r in conn.execute("SELECT source_ref FROM project_sources")}
            item_keys = {(str(r[0]), str(r[1]), str(r[2])) for r in conn.execute("SELECT project_id, kind, ref FROM project_items")}
            item_refs = {str(r[0]) for r in conn.execute("SELECT item_ref FROM project_items")}
            memory = None
            if cols["memory_items"]:
                memory = {str(r[0]): (str(r[1]), r[2]) for r in
                          conn.execute("SELECT memory_id, text, project_id FROM memory_items")}
            conn.execute("COMMIT")
        finally:
            conn.close()
        return _Db(projects=projects, sessions=sessions, msgs=msgs, source_keys=source_keys, source_refs=source_refs,
                   item_keys=item_keys, item_refs=item_refs, memory=memory, all_project_ids=set(projects),
                   all_session_ids=all_sids, columns=cols)

    def _library_fp(self, item_id: str) -> Optional[list[tuple[str, str]]]:
        """The (name, sha256) of a library item's files, or None when this node has no such item."""
        if self.library is None:
            return None
        d = self.library.root / item_id
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        out = []
        for n in meta.get("files") or []:
            p = d / str(n)
            if not p.is_file():
                out.append((str(n), ""))
                continue
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for block in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(block)
            out.append((str(n), h.hexdigest()))
        return sorted(out)

    def _plan(self, ar: Archive, decisions: dict[str, str], suffix: str, db: Optional[_Db] = None,
              lib_fp: Optional[dict[str, Optional[list[tuple[str, str]]]]] = None) -> Plan:
        """What a restore with these decisions writes. Conflicts not in `decisions` take their default (copy)."""
        db = db or self._read_db(ar)
        if lib_fp is None:
            lib_fp = {m["id"]: self._library_fp(m["id"]) for m in ar.media}
        plan = Plan()
        rows = ar.rows
        arch_pids = {p["project_id"] for p in rows["projects"]}
        msgs_by_sid: dict[str, list[dict[str, Any]]] = {}
        for m in rows["messages"]:
            msgs_by_sid.setdefault(m["session_id"], []).append(m)
        for lst in msgs_by_sid.values():
            lst.sort(key=lambda m: m["id"])
        sess_by_pid: dict[Optional[str], list[dict[str, Any]]] = {}
        for s in rows["sessions"]:
            pid = s.get("project_id")
            sess_by_pid.setdefault(pid if pid in arch_pids else None, []).append(s)

        # each chat against this node: new, identical (same title and messages) or different
        sess_state: dict[str, str] = {}
        same_map: dict[str, dict[int, int]] = {}
        for s in rows["sessions"]:
            sid = s["session_id"]
            if sid not in db.all_session_ids:
                sess_state[sid] = "new"
                continue
            mine = [(m["role"], m["content"], m["created_at"]) for m in msgs_by_sid.get(sid, [])]
            theirs = db.msgs.get(sid, [])
            if db.sessions.get(sid) == s.get("title") and mine == [(r, c, t) for _i, r, c, t in theirs]:
                sess_state[sid] = "identical"
                same_map[sid] = {m["id"]: theirs[i][0] for i, m in enumerate(msgs_by_sid.get(sid, []))}
            else:
                sess_state[sid] = "different"

        def media_state(m: dict[str, Any]) -> str:
            fp = lib_fp.get(m["id"])
            if fp is None:
                return "new"
            return "identical" if fp == m["_hashes"] else "different"

        media_by_sid: dict[Optional[str], list[dict[str, Any]]] = {}
        for m in ar.media:
            media_by_sid.setdefault(m["session_id"] if m["session_id"] in sess_state else None, []).append(m)
        items_by_pid: dict[str, list[dict[str, Any]]] = {}
        for it in rows["project_items"]:
            items_by_pid.setdefault(it["project_id"], []).append(it)
        sources_by_pid: dict[str, list[dict[str, Any]]] = {}
        for src in rows["project_sources"]:
            sources_by_pid.setdefault(src["project_id"], []).append(src)

        def item_ref_same(it: dict[str, Any]) -> str:
            """An item's ref as this node would hold it if its chats are the identical ones already here."""
            if it["kind"] == "canvas":
                head, _sep, tail = it["ref"].partition(":")
                for mp in same_map.values():
                    if head.isdigit() and int(head) in mp:
                        return f"{mp[int(head)]}:{tail}"
            return it["ref"]

        # each project: new, identical (its row and everything under it already here) or a conflict
        proj_state: dict[str, str] = {}
        for p in rows["projects"]:
            pid = p["project_id"]
            have = db.projects.get(pid)
            if have is None:
                proj_state[pid] = "new"
                continue
            same = all(_text(have.get(k)) == _text(p.get(k), "em" if k == "color" else "")
                       for k in ("name", "color", "instructions"))
            same = same and all(sess_state[s["session_id"]] == "identical" for s in sess_by_pid.get(pid, []))
            same = same and all((pid, src["kind"], src["kb_key"]) in db.source_keys for src in sources_by_pid.get(pid, []))
            same = same and all((pid, it["kind"], item_ref_same(it)) in db.item_keys for it in items_by_pid.get(pid, []))
            proj_state[pid] = "identical" if same else "conflict"

        def choose(cid: str, allowed: tuple[str, ...]) -> str:
            v = decisions.get(cid, "copy")
            return v if v in allowed else "copy"

        taken_p = set(db.all_project_ids) | arch_pids
        taken_s = set(db.all_session_ids) | set(sess_state)
        taken_src = set(db.source_refs) | {s["source_ref"] for s in rows["project_sources"]}
        taken_items = set(db.item_refs) | {i["item_ref"] for i in rows["project_items"]}
        taken_media = {m["id"] for m in ar.media} | ({p.name for p in self.library.root.iterdir()}
                                                    if self.library is not None and self.library.root.is_dir() else set())

        pmap: dict[str, str] = {}  # archive project -> target project (projects written or already here)
        paction: dict[str, str] = {}
        for p in rows["projects"]:
            pid = p["project_id"]
            st = proj_state[pid]
            if st == "new":
                act = "add"
            elif st == "identical":
                act = "same"
            else:
                act = choose(f"project:{pid}", CHOICES)
                plan.conflicts.append({"id": f"project:{pid}", "kind": "project", "name": p["name"],
                                       "choices": list(CHOICES), "default": "copy",
                                       "existing": _text(db.projects[pid].get("name"))})
            paction[pid] = act
            if act == "add":
                pmap[pid] = pid
                plan.projects.append(dict(p))
                plan.add("projects")
            elif act == "copy":
                new = _new_id("p_", taken_p)
                pmap[pid] = new
                name = p["name"][: max(1, 80 - len(suffix))] + suffix
                plan.projects.append({**p, "project_id": new, "name": name})
                plan.add("projects")
            elif act in ("same", "merge"):
                pmap[pid] = pid
                if act == "same":
                    plan.same_("projects")
            else:
                plan.skip("projects")

        # chats
        smap: dict[str, str] = {}
        sact: dict[str, str] = {}
        for s in rows["sessions"]:
            sid = s["session_id"]
            pid = s.get("project_id") if s.get("project_id") in arch_pids else None
            st = sess_state[sid]
            if pid is not None:
                pa = paction[pid]
                if pa == "add":  # a new project: an identical chat is already here, a different one is copied
                    act = {"new": "add", "identical": "same"}.get(st, "renew")
                elif pa == "copy":  # keep both: the copy gets every chat, with new ids where they are taken
                    act = "add" if st == "new" else "renew"
                elif pa == "same":
                    act = "same"
                elif pa == "merge":
                    act = {"new": "add", "identical": "same"}.get(st, "skip")
                else:
                    act = "skip"
            elif st == "new":
                act = "add"
            elif st == "identical":
                act = "same"
            else:
                c = choose(f"session:{sid}", ("copy", "skip"))
                plan.conflicts.append({"id": f"session:{sid}", "kind": "session", "name": s.get("title") or "",
                                       "choices": ["copy", "skip"], "default": "copy",
                                       "existing": db.sessions.get(sid, "")})
                act = "renew_titled" if c == "copy" else "skip"
            sact[sid] = act
            if act == "skip":
                plan.skip("sessions")
                continue
            if act == "same":
                smap[sid] = sid
                plan.same_("sessions")
                plan.same_msgs.update(same_map.get(sid, {}))
                continue
            target = sid if act == "add" else _new_id("c_", taken_s)
            smap[sid] = target
            row = {**s, "session_id": target, "project_id": pmap.get(pid) if pid else None}
            if act == "renew_titled":
                row["title"] = (s.get("title") or "")[: max(1, 64 - len(suffix))] + suffix
            plan.sessions.append((row, sid))
            plan.add("sessions")
            plan.add("messages", len(msgs_by_sid.get(sid, [])))
        for row, _sid in plan.sessions:
            v = row.get("variant_of")
            if isinstance(v, str) and v in smap:
                row["variant_of"] = smap[v]

        # library items follow their chat; a different one with the same id is a conflict
        dropped_pids = {pid for pid, a in paction.items() if a == "skip"}
        for m in ar.media:
            owner = m["session_id"] if m["session_id"] in sess_state else None
            st = media_state(m)
            if owner is not None and sact[owner] == "skip":
                plan.skip("media")
                continue
            if owner is None:
                refs = [it for it in rows["project_items"] if it["kind"] == "media" and it["ref"] == m["id"]]
                if refs and all(it["project_id"] in dropped_pids for it in refs):
                    plan.skip("media")
                    continue
            renewed = owner is not None and smap.get(owner) != owner
            if renewed:
                act = "add" if st == "new" else "renew"
            elif st == "new":
                act = "add"
            elif st == "identical":
                act = "same"
            else:
                c = choose(f"media:{m['id']}", ("copy", "skip"))
                plan.conflicts.append({"id": f"media:{m['id']}", "kind": "media", "name": m["prompt"][:120] or m["id"],
                                       "choices": ["copy", "skip"], "default": "copy", "existing": m["id"]})
                act = "renew" if c == "copy" else "skip"
            if act == "skip":
                plan.skip("media")
                continue
            if act == "same":
                plan.media_map[m["id"]] = m["id"]
                plan.same_("media")
                continue
            target = m["id"] if act == "add" else _new_id(f"{m['kind']}_", taken_media)
            plan.media_map[m["id"]] = target
            meta = {k: v for k, v in m.items() if k != "_hashes"}
            meta["id"] = target
            meta["session_id"] = smap.get(owner, m["session_id"]) if owner else m["session_id"]
            plan.media.append((meta, m["id"]))
            plan.add("media")

        # sources and items of the projects written or merged
        arch_media = {m["id"] for m in ar.media}
        msg_sid = {m["id"]: m["session_id"] for m in rows["messages"]}
        for p in rows["projects"]:
            pid = p["project_id"]
            act = paction[pid]
            if act not in ("add", "copy", "merge"):
                continue
            tpid = pmap[pid]
            for src in sources_by_pid.get(pid, []):
                kb_key = src["kb_key"]
                if src["kind"] == "file":
                    kb_key = f"proj:{tpid}:{src['sha256']}"
                if (tpid, src["kind"], kb_key) in db.source_keys:
                    plan.same_("sources")
                    continue
                ref = src["source_ref"] if src["source_ref"] not in db.source_refs else _new_id("ps_", taken_src)
                plan.sources.append({**{k: src.get(k) for k in COLUMNS["project_sources"]}, "source_ref": ref,
                                     "project_id": tpid, "kb_key": kb_key, "state": "pending", "state_detail": ""})
                plan.add("sources")
                if src["kind"] == "file":
                    apath = f"files/sources/{src['sha256']}"
                    if apath in ar.hashes:
                        plan.files.append((apath, self.projects_root / tpid / "files" / src["sha256"]))
            for it in items_by_pid.get(pid, []):
                ref = it["ref"]
                key_ref = ref
                if it["kind"] == "media":
                    if ref in arch_media and ref not in plan.media_map:
                        plan.skip("items")
                        continue
                    ref = key_ref = plan.media_map.get(ref, ref)
                elif it["kind"] == "canvas":
                    head, _sep, tail = ref.partition(":")
                    owner_sid = msg_sid.get(int(head)) if head.isdigit() else None
                    if owner_sid is None or owner_sid not in smap:
                        plan.skip("items")
                        continue
                    if sact[owner_sid] == "same":  # its message is the one already here
                        ref = key_ref = item_ref_same(it)
                    else:  # resolved after the messages are written (their new ids)
                        ref = f"@{head}:{tail}"
                        key_ref = ""
                if key_ref and (tpid, it["kind"], key_ref) in db.item_keys:
                    plan.same_("items")
                    continue
                iref = it["item_ref"] if it["item_ref"] not in db.item_refs else _new_id("pi_", taken_items)
                plan.items.append({**it, "item_ref": iref, "project_id": tpid, "ref": ref})
                plan.add("items")

        # personal memory: only when both the archive and this node have it
        if db.memory is not None:
            for mem in rows["memory_items"]:
                pid = mem.get("project_id")
                if isinstance(pid, str) and pid in arch_pids:
                    if paction[pid] == "skip":
                        plan.skip("memory")
                        continue
                    mpid: Optional[str] = pmap[pid]
                    renewed = mpid != pid
                elif isinstance(pid, str) and pid in db.all_project_ids:
                    mpid, renewed = pid, False
                else:
                    mpid, renewed = None, False
                old = db.memory.get(mem["memory_id"])
                if old is None:
                    act = "add"
                elif renewed:
                    act = "renew"
                elif old == (mem["text"], mpid):
                    act = "same"
                else:
                    c = choose(f"memory:{mem['memory_id']}", ("copy", "skip"))
                    plan.conflicts.append({"id": f"memory:{mem['memory_id']}", "kind": "memory",
                                           "name": mem["text"][:120], "choices": ["copy", "skip"], "default": "copy",
                                           "existing": old[0][:120]})
                    act = "renew" if c == "copy" else "skip"
                if act == "skip":
                    plan.skip("memory")
                    continue
                if act == "same":
                    plan.same_("memory")
                    continue
                mid = mem["memory_id"] if act == "add" else _new_id("m_", set(db.memory))
                origin = mem.get("origin")
                plan.memory.append({**mem, "memory_id": mid, "project_id": mpid,
                                    "origin": smap.get(origin, origin) if isinstance(origin, str) else ""})
                plan.add("memory")
        elif rows["memory_items"]:
            plan.skip("memory", len(rows["memory_items"]))

        # attachments follow their chat; a file already there is never overwritten
        key_to_sid: dict[str, Optional[str]] = {}
        for sid in sess_state:
            k = _safe_key(sid)
            key_to_sid[k] = None if k in key_to_sid else sid  # a shared folder cannot be told apart: left out
        for key, names in ar.attachments.items():
            sid = key_to_sid.get(key)
            if sid is None or sid not in smap:
                continue
            dest = self.store.uploads_dir / _safe_key(smap[sid])
            for n in names:
                if n.lower() in _SECRET_NAMES:
                    continue
                target = dest / n
                if target.exists():
                    plan.same_("attachments")
                    continue
                plan.files.append((f"files/attachments/{key}/{n}", target))
                plan.add("attachments")
        plan.total = sum(plan.adds.get(k, 0) for k in ("projects", "sessions", "sources", "items", "media", "memory"))
        return plan

    def _report(self, inspect_id: str, info: dict[str, Any], ar: Archive, plan: Plan) -> dict[str, Any]:
        db = self._read_db(ar)
        lib_fp = {m["id"]: self._library_fp(m["id"]) for m in ar.media}
        for c in plan.conflicts:  # what each choice adds, against the default (the dialog's running total)
            deltas = {}
            for ch in c["choices"]:
                if ch == c["default"]:
                    deltas[ch] = 0
                    continue
                other = self._plan(ar, {c["id"]: ch}, DEFAULT_SUFFIX, db=db, lib_fp=lib_fp)
                deltas[ch] = other.total - plan.total
            c["delta"] = deltas
        # what is added whatever the choices (the "To add" card): every conflict skipped
        base = self._plan(ar, {c["id"]: "skip" for c in plan.conflicts}, DEFAULT_SUFFIX, db=db, lib_fp=lib_fp)
        m = ar.manifest
        folder_files = sum(len(r.get("files") or []) for r in self._raw_sources(ar) if r.get("kind") == "folder")
        notes = []
        if m.get("missing_files"):
            notes.append({"id": "missing_files", "count": len(m["missing_files"])})
        if folder_files:
            notes.append({"id": "folders", "count": folder_files})
        if ar.rows["memory_items"] and db.memory is None:
            notes.append({"id": "memory_unavailable", "count": len(ar.rows["memory_items"])})
        return {
            "inspect_id": inspect_id,
            "archive": {**info, "app_version": _text(m.get("app_version")), "created_at": _text(m.get("created_at")),
                        "format_version": m.get("format_version"), "scope": m.get("scope") or {},
                        "files": len(ar.hashes)},
            "checks": [{"id": "format", "ok": True, "format_version": m.get("format_version")},
                       {"id": "hashes", "ok": True, "files": len(ar.hashes)},
                       {"id": "credentials", "ok": True}],
            "adds": plan.adds, "base": {"adds": base.adds, "total": base.total}, "same": plan.same,
            "skipped": plan.skipped,
            "conflicts": plan.conflicts, "total": plan.total, "notes": notes,
            "choices": list(CHOICES),
        }

    @staticmethod
    def _raw_sources(ar: Archive) -> list[dict[str, Any]]:
        p = ar.root / "data" / "project_sources.jsonl"
        if not p.is_file():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(r)
        return out

    # ---- apply ----

    def apply(self, inspect_id: str, decisions: Optional[dict[str, str]] = None, *, suffix: str = DEFAULT_SUFFIX,
              on_phase: Optional[Callable[[str, str], None]] = None,
              cancel: Optional[threading.Event] = None) -> dict[str, Any]:
        """Write what the plan says, all or nothing. Returns the counts; RestoreCancelled when stopped first."""
        phase = on_phase or (lambda _p, _d: None)
        decisions = dict(decisions or {})
        for k, v in decisions.items():
            if v not in CHOICES:
                raise RestoreError(400, f"Unknown choice {v!r} for {k}: use copy, merge or skip.", "bad_request")
        suffix = (suffix or DEFAULT_SUFFIX)[:40]

        def check() -> None:
            if cancel is not None and cancel.is_set():
                raise RestoreCancelled()

        d = self._dir(inspect_id)
        with self._lock:
            phase("check", "")
            ar = self._reload(d)
            plan = self._plan(ar, decisions, suffix)
            check()
            self._write(ar, plan, phase, check)
        shutil.rmtree(d, ignore_errors=True)
        reindex = [(s["project_id"], s["source_ref"]) for s in plan.sources]
        return {"total": plan.total, "adds": plan.adds, "same": plan.same, "skipped": plan.skipped,
                "projects": [p["project_id"] for p in plan.projects], "reindex": reindex}

    def reindex(self, refs: Iterable[tuple[str, str]], check: Callable[[], None] = lambda: None) -> int:
        """Read the restored sources again (the search index is never in an archive). Returns how many."""
        if self.sources is None:
            return 0
        n = 0
        for pid, ref in refs:
            check()
            try:
                self.sources.rescan(pid, ref)
                n += 1
            except Exception:  # noqa: BLE001 - a source that cannot be read shows its own state
                continue
        return n

    def _write(self, ar: Archive, plan: Plan, phase: Callable[[str, str], None], check: Callable[[], None]) -> None:
        bases = [self.store.uploads_dir, self.projects_root]
        if self.library is not None:
            bases.append(self.library.root)
        temps: list[tuple[Path, Path]] = []  # (temporary, final)
        placed: list[Path] = []
        made_dirs: list[Path] = []

        def mkdirs(p: Path) -> None:
            missing = []
            q = p
            while not q.exists():
                missing.append(q)
                q = q.parent
            for m in reversed(missing):
                m.mkdir()
                made_dirs.append(m)

        def copy_checked(src: Path, dst: Path, digest: str) -> None:
            h = hashlib.sha256()
            with src.open("rb") as fh, dst.open("xb") as out:
                for block in iter(lambda: fh.read(1024 * 1024), b""):
                    check()
                    h.update(block)
                    out.write(block)
            if h.hexdigest() != digest:
                raise RestoreError(422, "A file of the archive changed after it was checked.", "hash_mismatch")

        conn: Optional[sqlite3.Connection] = None
        try:
            phase("copy", "")
            for apath, final in plan.files:
                if not any(_inside(b, final.parent) or final.parent == b for b in bases) \
                        or final.name.lower() in _SECRET_NAMES:
                    raise RestoreError(400, "A file would be written outside LocalMesh's folders.", "unsafe_path")
                mkdirs(final.parent)
                if not any(_inside(b, final) for b in bases):
                    raise RestoreError(400, "A file would be written outside LocalMesh's folders.", "unsafe_path")
                tmp = final.parent / f".{final.name[:80]}.restore-{secrets.token_hex(4)}.part"
                temps.append((tmp, final))
                copy_checked(ar.root / apath, tmp, ar.hashes[apath])
            if plan.media and self.library is not None:
                mkdirs(self.library.root)
                for meta, arch_id in plan.media:
                    tmp = self.library.root / f".restore-{secrets.token_hex(4)}-{meta['id']}"
                    temps.append((tmp, self.library.root / meta["id"]))
                    tmp.mkdir()
                    size = 0
                    for n in meta["files"]:
                        apath = f"files/media/{arch_id}/{n}"
                        copy_checked(ar.root / apath, tmp / n, ar.hashes[apath])
                        size += (tmp / n).stat().st_size
                    clean = {k: meta[k] for k in ("id", "kind", "prompt", "created", "session_id", "files", "extra")}
                    clean["bytes"] = size
                    if meta.get("protected"):
                        clean["protected"] = True
                    (tmp / "meta.json").write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
            check()
            phase("write", "")
            conn = sqlite3.connect(str(self.store.db_path), timeout=30.0, isolation_level=None)
            conn.execute("BEGIN IMMEDIATE")
            cols = {t: [str(r[1]) for r in conn.execute(f"PRAGMA table_info({t})").fetchall()] for t in COLUMNS}

            def insert(table: str, row: dict[str, Any], skip: tuple[str, ...] = ()) -> int:
                keys = [k for k in COLUMNS[table] if k in cols[table] and k in row and k not in skip]
                cur = conn.execute(f"INSERT INTO {table} ({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})",
                                   [row[k] for k in keys])
                return int(cur.lastrowid or 0)

            for p in plan.projects:
                insert("projects", {**p, "color": p.get("color") or "em", "instructions": p.get("instructions") or "",
                                    "pinned": _int(p.get("pinned")), "archived": _int(p.get("archived"))})
            msgs_by_sid: dict[str, list[dict[str, Any]]] = {}
            for m in ar.rows["messages"]:
                msgs_by_sid.setdefault(m["session_id"], []).append(m)
            ctx_by_mid: dict[int, list[dict[str, Any]]] = {}
            for c in ar.rows["message_context"]:
                ctx_by_mid.setdefault(c["message_id"], []).append(c)
            mmap: dict[int, int] = dict(plan.same_msgs)
            for row, arch_sid in plan.sessions:
                insert("sessions", {**row, "title": row.get("title") or "", "profile": row.get("profile") or "general",
                                    "compacted_turns": _int(row.get("compacted_turns")),
                                    "compacted_summary": row.get("compacted_summary") or "",
                                    "pinned": _int(row.get("pinned")), "archived": _int(row.get("archived"))})
                for m in sorted(msgs_by_sid.get(arch_sid, []), key=lambda m: m["id"]):
                    new = insert("messages", {**m, "session_id": row["session_id"],
                                              "telemetry_json": m.get("telemetry_json") or "{}",
                                              "artifacts_json": m.get("artifacts_json") or "[]"}, skip=("id",))
                    mmap[m["id"]] = new
                    for c in ctx_by_mid.get(m["id"], []):
                        insert("message_context", {**c, "message_id": new, "status": c.get("status") or "ok",
                                                   "ref": c.get("ref") or "", "label": c.get("label") or "",
                                                   "excerpt": c.get("excerpt") or "", "detail": c.get("detail") or "",
                                                   "tokens": _int(c.get("tokens"))})
                check()
            for s in plan.sources:
                insert("project_sources", s)
            for it in plan.items:
                ref = it["ref"]
                if ref.startswith("@"):
                    head, _sep, tail = ref[1:].partition(":")
                    new_mid = mmap.get(int(head))
                    if new_mid is None:
                        continue
                    ref = f"{new_mid}:{tail}"
                    if conn.execute("SELECT 1 FROM project_items WHERE project_id = ? AND kind = ? AND ref = ?",
                                    (it["project_id"], it["kind"], ref)).fetchone():
                        continue
                insert("project_items", {**it, "ref": ref, "title": it.get("title") or "",
                                         "data_json": it.get("data_json") or "{}"})
            for mem in plan.memory:
                insert("memory_items", mem)
            check()
            phase("place", "")
            for tmp, final in temps:
                if final.exists():  # appeared meanwhile: never overwritten
                    shutil.rmtree(tmp, ignore_errors=True) if tmp.is_dir() else tmp.unlink(missing_ok=True)
                    continue
                _rename(tmp, final)
                placed.append(final)
            check()
            conn.execute("COMMIT")
        except BaseException:
            if conn is not None:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            for final in placed:
                shutil.rmtree(final, ignore_errors=True) if final.is_dir() else final.unlink(missing_ok=True)
            for tmp, _final in temps:
                shutil.rmtree(tmp, ignore_errors=True) if tmp.is_dir() else tmp.unlink(missing_ok=True)
            for dd in reversed(made_dirs):
                try:
                    dd.rmdir()
                except OSError:
                    pass
            raise
        finally:
            if conn is not None:
                conn.close()
