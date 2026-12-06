"""Characters for the voice mode: a folder per character under ``~/.localmesh/characters/<id>/``.

    character.json   {"name": "Claudia", "description": "...", "persona": "persona.md" | {"it": "persona.it.md", ...},
                      "voices": {"it": "it_IT-paola-medium", "en": "en_GB-cori-high"},
                      "face": {"module": "face/face.js"}, "credits": "Claudia by anabology"}

The persona is the character's own system text (it goes to the model with every spoken turn, never into the saved
chat). The face is an ES module the folder ships itself: ``export async function createFace(canvas, baseUrl)``
returning ``{setExpression(name), speak(visemes, startMs), stop(), destroy()}``; LocalMesh only hosts it, so a
character's images and renderer stay on the owner's disk (this repository never contains them).
Face files are served under ``/characters/<id>/<key>/...`` with a random key handed out to signed-in clients,
so the page, its images and relative imports load like ordinary files.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Optional

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
#: what a face may load: code, data, images, audio and video
FACE_TYPES = {
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".json": "application/json",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".svg": "image/svg+xml",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".mp4": "video/mp4", ".webm": "video/webm",
    ".glb": "model/gltf-binary", ".vrm": "model/gltf-binary", ".bin": "application/octet-stream",
}
MAX_PERSONA_CHARS = 12000


def characters_dir() -> Path:
    return Path(os.environ.get("LOCALMESH_CHARACTERS") or Path.home() / ".localmesh" / "characters")


class Character:
    def __init__(self, cid: str, root: Path, meta: dict[str, Any]) -> None:
        self.id, self.root, self.meta = cid, root, meta
        self.name = str(meta.get("name") or cid)[:60]

    def persona(self, lang: str) -> str:
        spec = self.meta.get("persona")
        if isinstance(spec, dict):
            spec = spec.get(lang) or spec.get("default") or next(iter(spec.values()), None)
        if not spec:
            return ""
        path = self.file(str(spec))
        if path is None:
            return str(spec)[:MAX_PERSONA_CHARS] if "\n" in str(spec) or len(str(spec)) > 80 else ""
        return path.read_text(encoding="utf-8", errors="replace")[:MAX_PERSONA_CHARS]

    def voice(self, lang: str) -> Optional[str]:
        voices = self.meta.get("voices") or {}
        return str(voices[lang]) if isinstance(voices, dict) and voices.get(lang) else None

    @property
    def face_module(self) -> Optional[str]:
        face = self.meta.get("face") or {}
        module = face.get("module") if isinstance(face, dict) else None
        return str(module) if module and self.file(str(module)) is not None else None

    @property
    def face_aspect(self) -> Optional[float]:
        """face.aspect: the face's width / height ("887:1112", "887/1112" or 0.8). With it the web app shows the whole
        face at that shape instead of filling the screen (a photo then is not cropped, nor its background imitated)."""
        face = self.meta.get("face") or {}
        raw = face.get("aspect") if isinstance(face, dict) else None
        try:
            if isinstance(raw, str) and re.fullmatch(r"\s*\d+(\.\d+)?\s*[:/]\s*\d+(\.\d+)?\s*", raw):
                w, h = (float(x) for x in re.split(r"[:/]", raw))
                value = w / h
            else:
                value = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return round(value, 4) if 0.2 <= value <= 5 else None

    def file(self, rel: str) -> Optional[Path]:
        """A file inside the folder (no way out of it), or None."""
        try:
            path = (self.root / rel).resolve()
        except (OSError, ValueError):
            return None
        if self.root.resolve() not in path.parents or not path.is_file():
            return None
        return path

    def summary(self, key: str) -> dict[str, Any]:
        module = self.face_module
        return {"id": self.id, "name": self.name, "description": str(self.meta.get("description") or "")[:300],
                "credits": str(self.meta.get("credits") or "")[:200], "voices": self.meta.get("voices") or {},
                "face": f"/characters/{self.id}/{key}/{module}" if module else None,
                "face_aspect": self.face_aspect if module else None}


class Characters:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = root or characters_dir()
        self.key = secrets.token_urlsafe(18)  # changes at every start: face URLs are not shareable for long

    def all(self) -> list[Character]:
        out: list[Character] = []
        if not self.root.is_dir():
            return out
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or not _ID_RE.match(d.name):
                continue
            try:
                meta = json.loads((d / "character.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(meta, dict):
                out.append(Character(d.name, d, meta))
        return out

    def get(self, cid: str) -> Optional[Character]:
        return next((c for c in self.all() if c.id == cid), None)
