"""The media library: every image, video and printable part LocalMesh made, kept on disk.

Results used to live only in memory or in the page that asked for them: a 10-minute video or a generated image
was gone after a reload, a restart or a chat switch. Now each result is an item in ~/.localmesh/library:

    library/<item id>/meta.json   {id, kind, prompt, created, session_id, files, extra}
    library/<item id>/<files>     image.png, video.mp4, song.mp3, part.stl, part.3mf, part.scad ...

The library is bounded (oldest items go first past `max_items` or `max_bytes`) so it never fills the disk.
Protected items (`meta.protected`) are never rotated out: when only protected items are left over the limits,
rotation stops and `usage()` says so (over_limit) instead of deleting them. Rotation runs only when a result is
added (and at startup), never when an item is unprotected; results still being added are never rotated out.

Images get a small thumbnail (`.thumb.webp`, at most THUMB_SIZE px a side) made once, on first request, next to
the item; it needs Pillow, which is optional (no Pillow: no thumbnail, the UI shows the original lazily).
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, List, Optional

KINDS = ("image", "video", "part", "music")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MEDIA_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".mp4": "video/mp4",
    ".mp3": "audio/mpeg", ".flac": "audio/flac",
    ".stl": "model/stl", ".3mf": "model/3mf", ".scad": "text/plain; charset=utf-8", ".json": "application/json",
}


THUMB_SIZE = 320
THUMB_NAME = ".thumb.webp"  # a dot name: never one of the item's files, never served by file_path()
THUMB_FAILED = ".thumb.none"  # the image could not be thumbnailed: not decoded again on every request
THUMB_MAX_PIXELS = 50_000_000  # larger sources get no thumbnail (decoding them costs too much memory)
_THUMB_SOURCES = ("image.png", "image.webp", "image.jpg")


class LibraryError(ValueError):
    pass


class MediaLibrary:
    def __init__(self, root: Path, *, max_items: int = 1000, max_bytes: int = 20 * 1024**3) -> None:
        self.root = root
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._last_created = 0.0
        self._fresh: dict[str, float] = {}  # items whose add() is still running (id -> created): never rotated
        #: called with the ids rotation removed (the store unfiles them from projects, #152)
        self.on_removed: Optional[Callable[[list[str]], None]] = None

    # -- helpers -------------------------------------------------------------------------------
    def _dir(self, item_id: str) -> Path:
        if not _ID_RE.match(item_id or ""):
            raise LibraryError("Invalid item id.")
        return self.root / item_id

    @staticmethod
    def _read_meta(d: Path) -> Optional[dict]:
        try:
            return json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # -- API -----------------------------------------------------------------------------------
    def add(self, kind: str, prompt: str, files: dict[str, Any], *, session_id: Optional[str] = None,
            item_id: Optional[str] = None, extra: Optional[dict] = None, origin: Optional[str] = None) -> dict:
        """Store a result. `files` maps a file name to bytes or to an existing Path (copied). `origin`: the node
        that asked for it when it was not the owner ("peer:<device id>", #151)."""
        if kind not in KINDS:
            raise LibraryError(f"Unknown kind '{kind}'.")
        item_id = item_id or f"{kind}_{uuid.uuid4().hex[:16]}"
        d = self._dir(item_id)
        tmp = self.root / f".tmp-{item_id}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        names: list[str] = []
        size = 0
        for name, content in files.items():
            if not _NAME_RE.match(name):
                raise LibraryError(f"Invalid file name '{name}'.")
            target = tmp / name
            if isinstance(content, (bytes, bytearray)):
                target.write_bytes(content)
            else:
                shutil.copyfile(Path(content), target)
            size += target.stat().st_size
            names.append(name)
        with self._lock:
            # strictly increasing: Windows' clock ticks every ~16 ms, so items made in a burst got equal times
            # and the order (newest first, oldest pruned first) was arbitrary
            created = max(time.time(), self._last_created + 1e-6)
            self._last_created = created
            # kept from rotation: this result, any added after it, and any whose add overlaps this one (two
            # results finishing together must not delete each other, whichever prunes last)
            keep_from = min([created, *self._fresh.values()])
            self._fresh[item_id] = created
        try:
            meta = {"id": item_id, "kind": kind, "prompt": (prompt or "")[:2000], "created": created,
                    "session_id": session_id, "files": names, "bytes": size, "extra": extra or {}}
            if origin:
                meta["origin"] = origin
            with self._lock:
                old = self._read_meta(d)
                if old and old.get("protected"):
                    meta["protected"] = True  # the same item stored again (a re-render) stays protected
                (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                shutil.rmtree(d, ignore_errors=True)
                tmp.replace(d)
            self.prune(keep_from=keep_from)
        finally:
            with self._lock:
                self._fresh.pop(item_id, None)
        return meta

    def list(self, *, kind: Optional[str] = None, session_id: Optional[str] = None, limit: int = 60,
             before: Optional[float] = None) -> list[dict]:
        """Newest first; `before` (a created timestamp) pages backwards."""
        return self.select(kind=kind, session_id=session_id, before=before)[: max(1, min(limit, 500))]

    def for_project(self, session_ids: "set[str]", item_ids: "set[str]") -> List[dict]:
        """A project's media (#152): the items made in one of its chats, plus the items filed in it, newest first."""
        if not session_ids and not item_ids:
            return []
        return self.select(match=lambda m: m.get("session_id") in session_ids or m.get("id") in item_ids)

    def select(self, *, kind: Optional[str] = None, session_id: Optional[str] = None,
               before: Optional[float] = None, match: Any = None) -> List[dict]:
        """Every item that passes the filters, newest first (no limit)."""
        items: List[dict] = []
        if not self.root.is_dir():
            return items
        for d in self.root.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            meta = self._read_meta(d)
            if meta is None:
                continue
            if kind and meta.get("kind") != kind:
                continue
            if session_id and meta.get("session_id") != session_id:
                continue
            if before is not None and meta.get("created", 0) >= before:
                continue
            if match is not None and not match(meta):
                continue
            items.append(meta)
        items.sort(key=lambda m: m.get("created", 0), reverse=True)
        return items

    def get(self, item_id: str) -> Optional[dict]:
        return self._read_meta(self._dir(item_id))

    def file_path(self, item_id: str, name: str) -> Path:
        meta = self.get(item_id)
        if meta is None or name not in meta.get("files", []) or not _NAME_RE.match(name):
            raise LibraryError("No such file.")
        return self._dir(item_id) / name

    def set_protected(self, item_id: str, protected: bool) -> dict:
        """Mark an item as kept (rotation skips it) or not; returns the updated metadata.

        Never rotates: an unprotected item over the limits goes only when the next result is added."""
        d = self._dir(item_id)
        with self._lock:
            meta = self._read_meta(d)
            if meta is None:
                raise LibraryError("No such item.")
            meta["protected"] = bool(protected)
            tmp = d / ".meta.json.tmp"
            tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            tmp.replace(d / "meta.json")
        return meta

    def thumb_path(self, item_id: str) -> Optional[Path]:
        """The item's thumbnail, made once and kept next to it; None for kinds without one or without Pillow."""
        meta = self.get(item_id)
        if meta is None or meta.get("kind") != "image":
            return None
        d = self._dir(item_id)
        thumb = d / THUMB_NAME
        if thumb.is_file():
            return thumb
        failed = d / THUMB_FAILED
        if failed.exists():
            return None
        source = next((d / n for n in _THUMB_SOURCES if n in meta.get("files", [])), None)
        if source is None or not source.is_file():
            return None
        try:
            from PIL import Image, ImageOps
        except ImportError:
            return None  # no Pillow: not a failure of this image (Pillow may be installed later)
        tmp = d / f".thumb-{uuid.uuid4().hex[:8]}.webp"
        try:
            with Image.open(source) as src:
                w, h = src.size  # read from the header: nothing decoded yet
                if w * h > THUMB_MAX_PIXELS:
                    raise ValueError("image too large for a thumbnail")
                if src.format == "JPEG":
                    src.draft("RGB", (THUMB_SIZE * 2, THUMB_SIZE * 2))  # decode at a reduced scale
                im = ImageOps.exif_transpose(src) or src
                if im.mode == "P":
                    im = im.convert("RGBA" if "transparency" in im.info else "RGB")
                elif im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
                im.thumbnail((THUMB_SIZE, THUMB_SIZE))
                im.save(tmp, "WEBP", quality=80)
            tmp.replace(thumb)
        except Exception:  # unreadable, truncated, a decompression bomb ...: no thumbnail, and remember it
            tmp.unlink(missing_ok=True)
            try:
                failed.touch()
            except OSError:
                pass
            return None
        return thumb

    def usage(self) -> dict:
        """Space used against the limits; over_limit when only protected items keep the library over them."""
        items = self._all() if self.root.is_dir() else []
        total = sum(int(m.get("bytes") or 0) for m in items)
        return {"items": len(items), "bytes": total, "max_items": self.max_items, "max_bytes": self.max_bytes,
                "protected": sum(1 for m in items if m.get("protected")),
                "over_limit": len(items) > self.max_items or total > self.max_bytes}

    def delete(self, item_id: str) -> bool:
        return self._remove(self._dir(item_id), rotation=False)

    def _remove(self, d: Path, *, rotation: bool) -> bool:
        """The one place items are removed. For rotation the item is checked again under the lock: one protected
        (or still being added) since the snapshot the caller looked at is kept."""
        with self._lock:
            if not d.is_dir():
                return False
            if rotation:
                meta = self._read_meta(d)
                if meta is None or meta.get("protected") or d.name in self._fresh:
                    return False
            shutil.rmtree(d, ignore_errors=True)
        return True

    def prune(self, *, keep_from: Optional[float] = None) -> list[str]:
        """Drop the oldest unprotected items beyond the count or size limit; also leftovers of interrupted writes.
        Returns the ids removed, which are also passed to `on_removed` (the store unfiles them from projects).

        Never removed: protected items, items still being added, and items created at or after `keep_from` (the
        result just added and any added since: two results finishing together do not remove each other). When
        nothing else is left, rotation stops over the limits (usage() reports over_limit)."""
        removed: list[str] = []
        if not self.root.is_dir():
            return removed
        self._sweep_leftovers()
        items = self._all()
        total = sum(int(m.get("bytes") or 0) for m in items)
        count = len(items)
        with self._lock:
            fresh = set(self._fresh)
        candidates = [m for m in items if not m.get("protected") and m.get("id") not in fresh
                      and (keep_from is None or float(m.get("created") or 0) < keep_from)]
        while candidates and (count > self.max_items or total > self.max_bytes):
            oldest = candidates.pop()
            try:
                d = self._dir(str(oldest.get("id") or ""))
            except LibraryError:
                continue
            if self._remove(d, rotation=True):
                count -= 1
                total -= int(oldest.get("bytes") or 0)
                removed.append(d.name)
        if removed and self.on_removed is not None:
            try:
                self.on_removed(list(removed))
            except Exception:  # noqa: BLE001 - unfiling is best effort; the startup sweep catches what is left
                pass
        return removed

    def _sweep_leftovers(self) -> None:
        """Interrupted writes (.tmp-*), stale thumbnail temp files, and folders left with only a thumbnail (an item
        deleted while its thumbnail was being made)."""
        now = time.time()
        for d in self.root.iterdir():
            try:
                if not d.is_dir():
                    continue
                if d.name.startswith(".tmp-"):
                    if now - d.stat().st_mtime > 3600:
                        shutil.rmtree(d, ignore_errors=True)
                    continue
                if d.name.startswith("."):
                    continue
                entries = list(d.iterdir())
                if not (d / "meta.json").exists():
                    if entries and all(e.name.startswith(".thumb") for e in entries):
                        shutil.rmtree(d, ignore_errors=True)
                    continue
                for e in entries:
                    if e.name.startswith(".thumb-") and now - e.stat().st_mtime > 3600:
                        e.unlink(missing_ok=True)
            except OSError:
                continue

    def all_ids(self) -> set[str]:
        """The ids of every item on disk (folder names only: cheap)."""
        if not self.root.is_dir():
            return set()
        return {d.name for d in self.root.iterdir() if d.is_dir() and not d.name.startswith(".")}

    def _all(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                meta = self._read_meta(d)
                if meta is not None:
                    out.append(meta)
        out.sort(key=lambda m: m.get("created", 0), reverse=True)
        return out


def media_type(name: str) -> str:
    return MEDIA_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")


def sweep_old_dirs(root: Path, *, max_age_s: float, keep: Optional[set[str]] = None) -> int:
    """Remove subdirectories of `root` untouched for `max_age_s` (orphaned agent workspaces, old CAD folders)."""
    removed = 0
    if not root.is_dir():
        return 0
    now = time.time()
    for d in root.iterdir():
        if not d.is_dir() or (keep and d.name in keep):
            continue
        try:
            if now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed
