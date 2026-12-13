"""Photo to clip (#155): the format, quality and crop of a clip made from a photo.

The crop is chosen on the phone and applied here, before the first frame reaches the video worker, so the clip
shows exactly the part of the photo the preview showed. A crop is normalised (fractions of the photo's width and
height, 0..1), so the preview may use a downscaled copy of the photo. Everything here is pure maths plus one Pillow
call; the route turns a CropError into an HTTP 400.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import secrets
from pathlib import Path
from typing import Any, Optional

#: the formats the sheet offers; "source" keeps the photo's own ratio
ASPECTS: dict[str, tuple[int, int]] = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1)}
ASPECT_NAMES = (*ASPECTS, "source")

#: quality -> denoising steps and the pixel budget of the clip (both measured on a 24 GB card with Wan 2.2 TI2V-5B:
#: a 960x544 clip at 20 steps takes about a third of a 1280x704 one at 40)
QUALITIES: dict[str, dict[str, Any]] = {
    "draft": {"steps": 20, "native": (544, 960)},
    "final": {"steps": 40, "native": (704, 1280)},
}
#: the older names the API took before #155 (OpenAI-like "quality"): steps only, always 720p
LEGACY_STEPS = {"low": 20, "fast": 20, "high": 50}
DEFAULT_STEPS = 30

#: a crop narrower than this (in source pixels) is refused: the clip would be an upscaled smear
MIN_CROP_PX = 64
#: a photo larger than this is refused before decoding (decompression bombs)
MAX_SOURCE_PIXELS = 25_000_000  # ~100 MB decoded as RGBA: decoded in the request pool, several at once
#: how far a crop's ratio may be from the chosen format's (rounding to whole pixels on small photos)
RATIO_TOLERANCE = 0.03

_REF_ID = re.compile(r"^[0-9a-f]{32}$")


class CropError(ValueError):
    """A crop, format or photo the route refuses with HTTP 400 (the message is shown to the user)."""


# -- sizes ---------------------------------------------------------------------------------------------------
def clip_size(w: float, h: float, native: tuple[int, int] = (704, 1280)) -> tuple[int, int]:
    """The clip's size for a w:h shape at the budget of `native` (portrait short x long side). The native shapes
    stay exact; others keep the same pixel count, sides multiples of 32 (what the model needs)."""
    w, h = max(1e-9, float(w)), max(1e-9, float(h))
    short, long_ = native
    if abs(w / h - short / long_) < 0.02:
        return short, long_
    if abs(w / h - long_ / short) < 0.06:
        return long_, short
    k = math.sqrt(short * long_ / (w * h))
    hi = max(long_, 1280)

    def snap(v: float) -> int:
        return max(256, min(hi, int(v * k) // 32 * 32))

    return snap(w), snap(h)


def quality_params(quality: Optional[str]) -> tuple[int, tuple[int, int], Optional[str]]:
    """(steps, native size, the quality name stored with the clip or None) for an asked quality."""
    q = (quality or "").strip().lower()
    if q in QUALITIES:
        short, long_ = QUALITIES[q]["native"]
        return int(QUALITIES[q]["steps"]), (int(short), int(long_)), q
    if q in LEGACY_STEPS:
        return LEGACY_STEPS[q], (704, 1280), q
    if q:
        raise CropError("quality must be draft or final.")
    return DEFAULT_STEPS, (704, 1280), None


def aspect_ratio(aspect: Optional[str], source: Optional[tuple[int, int]] = None) -> Optional[float]:
    """width / height of a format; "source" needs the photo. None when no format was asked."""
    if aspect is None or aspect == "":
        return None
    a = str(aspect).strip().lower()
    if a in ASPECTS:
        w, h = ASPECTS[a]
        return w / h
    if a in ("source", "original"):
        if source is None:
            raise CropError("The photo's own format needs a photo.")
        return source[0] / source[1]
    raise CropError("aspect must be 16:9, 9:16, 1:1 or source.")


# -- crops ---------------------------------------------------------------------------------------------------
def default_crop(src_w: int, src_h: int, ratio: float) -> dict[str, float]:
    """The largest crop of `ratio` (width / height) inside the photo, centred: what the preview starts with."""
    if src_w <= 0 or src_h <= 0 or not ratio > 0:
        raise CropError("The photo has no size.")
    if src_w / src_h > ratio:  # the photo is wider: full height, part of the width
        w = (src_h * ratio) / src_w
        return {"x": round((1 - w) / 2, 6), "y": 0.0, "w": round(w, 6), "h": 1.0}
    h = (src_w / ratio) / src_h
    return {"x": 0.0, "y": round((1 - h) / 2, 6), "w": 1.0, "h": round(h, 6)}


def _num(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise CropError(f"crop.{name} must be a number.")
    f = float(v)
    if not math.isfinite(f):
        raise CropError(f"crop.{name} must be a finite number.")
    return f


def validate_crop(crop: Any, src_w: int, src_h: int, ratio: float) -> tuple[dict[str, float], tuple[int, int, int, int]]:
    """A normalised crop checked against the photo: (the crop as stored, the pixel box left, top, right, bottom).
    Refused: missing or non-numeric fields, anything outside the photo, a crop too small, a crop whose shape is
    not the chosen format's."""
    if not isinstance(crop, dict):
        raise CropError("crop must be an object with x, y, w and h (fractions of the photo, 0 to 1).")
    unknown = set(crop) - {"x", "y", "w", "h"}
    if unknown:
        raise CropError(f"crop has unknown fields: {', '.join(sorted(map(str, unknown)))}.")
    x, y, w, h = (_num(crop.get(k), k) for k in ("x", "y", "w", "h"))
    eps = 1e-4  # a fraction rounded in the browser may overshoot by a hair
    if x < -eps or y < -eps or w <= 0 or h <= 0 or x + w > 1 + eps or y + h > 1 + eps:
        raise CropError("The crop must lie inside the photo.")
    x, y = max(0.0, x), max(0.0, y)
    w, h = min(w, 1.0 - x), min(h, 1.0 - y)
    left, top = round(x * src_w), round(y * src_h)
    right, bottom = min(src_w, round((x + w) * src_w)), min(src_h, round((y + h) * src_h))
    pw, ph = right - left, bottom - top
    if pw < min(MIN_CROP_PX, src_w) or ph < min(MIN_CROP_PX, src_h):
        raise CropError(f"The crop is too small (at least {MIN_CROP_PX} pixels a side).")
    if abs((pw / ph) / ratio - 1) > RATIO_TOLERANCE + 1.0 / min(pw, ph):
        raise CropError("The crop does not have the shape of the chosen format.")
    stored = {"x": round(x, 6), "y": round(y, 6), "w": round(w, 6), "h": round(h, 6)}
    return stored, (left, top, right, bottom)


# -- the photo -----------------------------------------------------------------------------------------------
def open_photo(data: bytes) -> Any:
    """The photo as an RGB Pillow image, upright (EXIF orientation applied: the phone's preview shows it upright)."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - Pillow is a dependency
        raise CropError("This node cannot read photos (Pillow is missing).") from exc
    try:
        img: Any = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_SOURCE_PIXELS:
            raise CropError("The photo is too large.")
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except CropError:
        raise
    except Exception as exc:
        raise CropError("The reference is not a readable image.") from exc


def first_frame(data: bytes, aspect: Optional[str], crop: Any) -> tuple[bytes, dict[str, Any]]:
    """The cropped first frame (PNG) and what was applied: {"aspect", "ratio", "crop", "source": [w, h],
    "crop_px": [w, h]}. Without a format the photo's own ratio is kept; without a crop the centred one is used."""
    img = open_photo(data)
    src = (img.width, img.height)
    name = (aspect or "source").strip().lower()
    if name == "original":
        name = "source"
    ratio = aspect_ratio(name, src)
    assert ratio is not None
    if crop is None:
        crop = default_crop(src[0], src[1], ratio)
    stored, box = validate_crop(crop, src[0], src[1], ratio)
    out = img.crop(box)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue(), {"aspect": name, "ratio": ratio, "crop": stored, "source": list(src),
                            "crop_px": [box[2] - box[0], box[3] - box[1]]}


# -- the photos kept for Retry and "same settings again" ------------------------------------------------------
class ReferenceStore:
    """The photos clips were made from, by content hash: Retry and "same settings again" send the same photo and
    crop again, even after the chat attachment is gone or the library item rotated out. The oldest go first."""

    def __init__(self, root: Path, max_files: int = 200) -> None:
        self.root = root
        self.max_files = max_files

    def put(self, data: bytes) -> str:
        ref = hashlib.sha256(data).hexdigest()[:32]
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{ref}.img"
        try:
            os.utime(path)  # used again: kept longer (never creates an empty file if pruning just took it)
            return ref
        except FileNotFoundError:
            pass
        except PermissionError:  # Windows: being replaced by another put of the same photo this instant
            return ref
        tmp = self.root / f".{ref}.{secrets.token_hex(4)}.tmp"  # two puts of one photo never share a temp file
        tmp.write_bytes(data)
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Windows: another put of the same photo is replacing it right now; same content, so theirs is ours
            tmp.unlink(missing_ok=True)
            if not path.is_file():
                raise
            return ref
        self._prune()
        return ref

    def get(self, ref: Any) -> bytes:
        if not isinstance(ref, str) or not _REF_ID.match(ref):
            raise CropError("input_reference_id is not a valid reference.")
        try:
            return (self.root / f"{ref}.img").read_bytes()
        except OSError:
            raise CropError("The photo of this clip is no longer kept: start it again from the photo.") from None

    def _prune(self) -> None:
        try:
            files = sorted(self.root.glob("*.img"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return
        for p in files[: max(0, len(files) - self.max_files)]:
            try:
                p.unlink()
            except OSError:
                pass
