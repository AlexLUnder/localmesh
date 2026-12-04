"""Minimal GGUF header reader: MTP (next-token-prediction) layers, split-file parts, cached SHA-256.

Only the key/value header is parsed (never tensor data), so reading a 30 GB model costs a few MB of I/O.
"""

from __future__ import annotations

import hashlib
import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Optional

_GGUF_MAGIC = b"GGUF"
# GGUF value types -> struct format (fixed-size scalars)
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
_MAX_KV = 100_000
_MAX_STR = 64 * 1024 * 1024

_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def split_part_names(filename: str) -> list[str]:
    """All file names of a split GGUF ("x-00001-of-00003.gguf" -> 3 names); [filename] when not split."""
    m = _SPLIT_RE.match(filename)
    if not m:
        return [filename]
    count = int(m.group("count"))
    stem = m.group("stem")
    width = len(m.group("count"))
    return [f"{stem}-{i:0{width}d}-of-{count:0{width}d}.gguf" for i in range(1, count + 1)]


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError("truncated GGUF header")
    return data


def _read_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > _MAX_STR:
        raise ValueError("GGUF string too long")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int, *, keep: bool) -> Any:
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        (val,) = struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))
        return val
    if vtype == _STRING:
        return _read_str(f)
    if vtype == _ARRAY:
        (etype,) = struct.unpack("<I", _read_exact(f, 4))
        (count,) = struct.unpack("<Q", _read_exact(f, 8))
        if etype in _SCALARS and not keep:
            f.seek(struct.calcsize(_SCALARS[etype]) * count, 1)  # skip fixed-size arrays without reading
            return None
        items = [_read_value(f, etype, keep=keep) for _ in range(count)]
        return items if keep else None
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf_metadata(path: Path, *, skip_arrays: bool = True) -> dict[str, Any]:
    """Return the GGUF key/value metadata (arrays skipped by default: the tokenizer vocab is huge)."""
    out: dict[str, Any] = {}
    with Path(path).open("rb") as f:
        if _read_exact(f, 4) != _GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        _n_tensors, n_kv = struct.unpack("<QQ", _read_exact(f, 16))
        for _ in range(min(n_kv, _MAX_KV)):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = not (skip_arrays and vtype == _ARRAY)
            val = _read_value(f, vtype, keep=keep)
            if keep:
                out[key] = val
    return out


@lru_cache(maxsize=64)
def _mtp_layers_cached(path: str, size: int, mtime: float) -> int:
    try:
        meta = read_gguf_metadata(Path(path))
    except (OSError, ValueError, struct.error):
        return 0
    arch = str(meta.get("general.architecture", ""))
    val = meta.get(f"{arch}.nextn_predict_layers")
    if val is None:  # some converters write it under a different arch prefix
        val = next((v for k, v in meta.items() if k.endswith(".nextn_predict_layers")), 0)
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def gguf_mtp_layers(path: Path) -> int:
    """Number of built-in multi-token-prediction (MTP / NextN) layers in a GGUF (0 = none)."""
    try:
        st = Path(path).stat()
    except OSError:
        return 0
    return _mtp_layers_cached(str(Path(path).resolve()), st.st_size, st.st_mtime)


def sha256_sidecar(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".sha256")


def write_sha256_sidecar(path: Path, digest: str) -> None:
    """Remember the verified SHA-256 next to the file (hashing 17 GB again on every start is too slow)."""
    try:
        st = Path(path).stat()
        sha256_sidecar(path).write_text(f"{digest.lower()} {st.st_size}\n", encoding="utf-8")
    except OSError:
        pass


def known_sha256(path: Path) -> Optional[str]:
    """SHA-256 recorded in the sidecar, if it still matches the file size; None when unknown."""
    side = sha256_sidecar(path)
    try:
        digest, _, size = side.read_text(encoding="utf-8").strip().partition(" ")
        if size and int(size) != Path(path).stat().st_size:
            return None
        return digest.lower() if re.fullmatch(r"[0-9a-f]{64}", digest.lower()) else None
    except (OSError, ValueError):
        return None


def compute_sha256(path: Path, *, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
