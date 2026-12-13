"""The media library: every image, video and printable part LocalMesh made, kept on disk.

Results used to live only in memory or in the page that asked for them: a 10-minute video or a generated image
was gone after a reload, a restart or a chat switch. Now each result is an item in ~/.localmesh/library:

    library/<item id>/meta.json   {id, kind, prompt, created, session_id, files, extra}
    library/<item id>/<files>     image.png, video.mp4, song.mp3, part.stl, part.3mf, part.scad ...

The library is bounded (oldest items go first past `max_items` or `max_bytes`) so it never fills the disk.
Protected items (`meta.protected`) are never rotated out: when only protected items are left over the limits,
rotation stops and `usage()` says so (over_limit) instead of deleting them.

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
from typing import Any, Optional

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
            item_id: Optional[str] = None, extra: Optional[dict] = None) -> dict:
        """Store a result. `files` maps a file name to bytes or to an existing Path (copied)."""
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
        meta = {"id": item_id, "kind": kind, "prompt": (prompt or "")[:2000], "created": created,
                "session_id": session_id, "files": names, "bytes": size, "extra": extra or {}}
        (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with self._lock:
            shutil.rmtree(d, ignore_errors=True)
            tmp.replace(d)
        self.prune(keep=item_id)
        return meta

    def list(self, *, kind: Optional[str] = None, session_id: Optional[str] = None, limit: int = 60,
             before: Optional[float] = None) -> list[dict]:
        """Newest first; `before` (a created timestamp) pages backwards."""
        items = []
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
            items.append(meta)
        items.sort(key=lambda m: m.get("created", 0), reverse=True)
        return items[: max(1, min(limit, 500))]

    def get(self, item_id: str) -> Optional[dict]:
        return self._read_meta(self._dir(item_id))

    def file_path(self, item_id: str, name: str) -> Path:
        meta = self.get(item_id)
        if meta is None or name not in meta.get("files", []) or not _NAME_RE.match(name):
            raise LibraryError("No such file.")
        return self._dir(item_id) / name

    def set_protected(self, item_id: str, protected: bool) -> dict:
        """Mark an item as kept (rotation skips it) or not; returns the updated metadata."""
        d = self._dir(item_id)
        with self._lock:
            meta = self._read_meta(d)
            if meta is None:
                raise LibraryError("No such item.")
            meta["protected"] = bool(protected)
            tmp = d / ".meta.json.tmp"
            tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            tmp.replace(d / "meta.json")
        if not protected:
            self.prune()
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
        source = next((d / n for n in _THUMB_SOURCES if n in meta.get("files", [])), None)
        if source is None or not source.is_file():
            return None
        try:
            from PIL import Image
        except ImportError:
            return None
        tmp = d / f".thumb-{uuid.uuid4().hex[:8]}.webp"
        try:
            with Image.open(source) as im:
                im.thumbnail((THUMB_SIZE, THUMB_SIZE))
                if im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
                im.save(tmp, "WEBP", quality=80)
            tmp.replace(thumb)
        except (OSError, ValueError):
            tmp.unlink(missing_ok=True)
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
        d = self._dir(item_id)
        if not d.is_dir():
            return False
        with self._lock:
            shutil.rmtree(d, ignore_errors=True)
        return True

    def prune(self, *, keep: Optional[str] = None) -> int:
        """Drop the oldest unprotected items beyond the count or size limit; also leftovers of interrupted writes.

        Protected items and `keep` (the item just added: a new result is never thrown away on arrival) stay; when
        nothing else is left, rotation stops over the limits (usage() reports over_limit)."""
        removed = 0
        if not self.root.is_dir():
            return 0
        for d in self.root.glob(".tmp-*"):
            if time.time() - d.stat().st_mtime > 3600:
                shutil.rmtree(d, ignore_errors=True)
        items = self._all()
        total = sum(int(m.get("bytes") or 0) for m in items)
        count = len(items)
        candidates = [m for m in items if not m.get("protected") and m.get("id") != keep]
        while candidates and (count > self.max_items or total > self.max_bytes):
            oldest = candidates.pop()
            if self.delete(oldest["id"]):
                count -= 1
                total -= int(oldest.get("bytes") or 0)
                removed += 1
        return removed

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
