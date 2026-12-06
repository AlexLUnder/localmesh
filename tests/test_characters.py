"""Characters: folders under ~/.localmesh/characters with a persona, voices and a face the folder ships itself."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app


def _make(root: Path) -> None:
    c = root / "claudia"
    (c / "face").mkdir(parents=True)
    (c / "character.json").write_text(json.dumps({
        "name": "Claudia", "persona": "persona.md", "voices": {"it": "it_IT-paola-medium"},
        "face": {"module": "face/face.js"}, "credits": "Claudia by anabology"}), encoding="utf-8")
    (c / "persona.md").write_text("Sei Claudia, una cantante pop.", encoding="utf-8")
    (c / "face" / "face.js").write_text("export async function createFace() { return {}; }", encoding="utf-8")
    (c / "face" / "photo.jpg").write_bytes(b"\xff\xd8fake")
    (root / "broken").mkdir()
    (root / "broken" / "character.json").write_text("{not json", encoding="utf-8")
    (root / "Bad Name").mkdir()


def test_characters_are_listed_and_their_face_files_need_the_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALMESH_CHARACTERS", str(tmp_path / "chars"))
    _make(tmp_path / "chars")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    chars = client.get("/api/characters").json()["characters"]
    assert [c["id"] for c in chars] == ["claudia"] and chars[0]["credits"] == "Claudia by anabology"
    face = chars[0]["face"]
    assert face.startswith("/characters/claudia/") and face.endswith("/face/face.js")
    r = client.get(face)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
    base = face.rsplit("/face/face.js", 1)[0]
    assert client.get(base + "/face/photo.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(base + "/persona.md").status_code == 404  # only face file types are served
    assert client.get(base + "/../broken/character.json").status_code == 404
    assert client.get("/characters/claudia/wrong-key/face/face.js").status_code == 404


def test_a_character_turn_uses_its_persona_and_voice_but_saves_only_the_words(tmp_path: Path, monkeypatch) -> None:
    from test_voice_mode import FakePiper

    import localmesh.routes_voice as rv

    monkeypatch.setenv("LOCALMESH_CHARACTERS", str(tmp_path / "chars"))
    _make(tmp_path / "chars")
    piper = FakePiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    seen = {}
    real = rv._guidance

    def spy(lang, face, persona=""):
        seen["persona"] = persona
        return real(lang, face, persona)

    monkeypatch.setattr(rv, "_guidance", spy)
    with client.stream("POST", "/api/voice/turn", json={"text": "Ciao", "lang": "it", "session_id": "c1",
                                                         "character": "claudia"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events[-1]["type"] == "done" and seen["persona"] == "Sei Claudia, una cantante pop."
    assert all(v == "it_IT-paola-medium" for v, _t in piper.said)
    saved = client.get("/api/sessions/c1").json()["messages"]
    assert saved[0]["content"] == "Ciao" and "cantante" not in saved[0]["content"]


def test_face_aspect_is_parsed_and_only_sent_with_a_face(tmp_path: Path) -> None:
    from localmesh.characters import Character

    def aspect(value, module="face/face.js"):
        root = tmp_path / "c"
        (root / "face").mkdir(parents=True, exist_ok=True)
        (root / "face" / "face.js").write_text("x", encoding="utf-8")
        return Character("c", root, {"face": {"module": module, "aspect": value}}).summary("k")["face_aspect"]

    assert aspect("887:1112") == round(887 / 1112, 4) and aspect("16/9") == round(16 / 9, 4) and aspect(0.8) == 0.8
    assert aspect(None) is None and aspect("wide") is None and aspect("1:0") is None and aspect(40) is None
    assert aspect("887:1112", module="face/missing.js") is None  # no face, no shape
