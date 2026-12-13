"""The music studio (#156): lyrics before composing, limits, A/B takes, same settings again, another style."""

from __future__ import annotations

import time

import pytest

from localmesh.routes_music import MAX_LYRICS_CHARS, check_lyrics, limits, max_sung_lines, variant_seeds
from localmesh.runtime.gpu_governor import GpuGovernor, song_info

LYRICS = "[Verse]\nSabbia calda sotto i piedi  \nIl mare canta piano\n\n[Chorus]\nL'estate è qui, è qui\n"


class FakeTenant:
    def __init__(self, name: str, loaded: bool = False) -> None:
        self.name, self.loaded = name, loaded

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.loaded = False

    def prepare(self) -> None:
        self.loaded = True


class FakeMusic(FakeTenant):
    """Answers like the real worker: the song and what it was made with (the seed it got, its default steps)."""

    model = "acestep-v15-xl-turbo"
    lm = "acestep-5Hz-lm-1.7B"

    def __init__(self) -> None:
        super().__init__("music")
        self.bodies: list[dict] = []

    def generate_song(self, body):
        assert self.loaded
        self.bodies.append(dict(body))
        audio = f"ID3 {body['seed']} {body['caption']} {body['lyrics']}".encode()
        return audio, "audio/mpeg", {"seed": body["seed"], "steps": body.get("steps", 8), "model": self.model,
                                     "model_version": "1.5.0"}

    def cancel(self):
        pass


def _app(tmp_path, writer=None):
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    music = FakeMusic()
    gov = GpuGovernor({"llm": FakeTenant("llm", loaded=True), "music": music}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    app.state.ctx.music_writer = writer or (lambda p: {"title": "Estate", "caption": "italian pop, female vocals",
                                                       "language": "it", "duration": 60, "bpm": 118,
                                                       "lyrics": LYRICS})
    return TestClient(app), music


def _wait(client, mid):
    snap = {}
    for _ in range(300):
        snap = client.get(f"/api/music/{mid}").json()
        if snap["status"] in {"completed", "failed", "cancelled"}:
            return snap
        time.sleep(0.02)
    return snap


# -- lyrics checks and limits ---------------------------------------------------------------------------------

def test_lyrics_are_counted_against_the_workers_limits() -> None:
    rep = check_lyrics(LYRICS, 60)
    assert rep["ok"] and rep["errors"] == [] and rep["warnings"] == []
    assert rep["lines"] == 3 and rep["sections"] == ["Verse", "Chorus"] and rep["chars"] == len(LYRICS)
    assert rep["max_chars"] == MAX_LYRICS_CHARS == limits()["max_lyrics_chars"]
    assert rep["max_lines"] == max_sung_lines(60) == 15
    # numbered and annotated tags are tags
    assert check_lyrics("[Verse 2]\nla\n[Chorus: x2]\nla", 60)["sections"] == ["Verse", "Chorus"]


@pytest.mark.parametrize("text, code", [
    ("x" * (MAX_LYRICS_CHARS + 1), "too_long"),
    ("la la [Chorus]", None),  # words that end with a tag on the same line are sung as written
    ("[Verse 1 - Rap]\nyo", None),
])
def test_only_unusable_lyrics_are_errors(text, code) -> None:
    rep = check_lyrics(text, 60)
    codes = [e["code"] for e in rep["errors"]]
    assert (code in codes) if code else codes == []
    assert rep["ok"] is (code is None)
    assert [e["code"] for e in check_lyrics("  \n", 60, required=True)["errors"]] == ["empty"]
    assert check_lyrics("", 60)["ok"]  # empty lyrics are an instrumental unless words are required


@pytest.mark.parametrize("text, code", [
    ("[Verse\nla la", "broken_tag"),
    ("Chorus]\nla", "broken_tag"),
    ("[Verse] parole sulla stessa riga", "broken_tag"),
    ("[]\nla", "empty_tag"),
])
def test_odd_tags_are_warnings_not_errors(text, code) -> None:
    rep = check_lyrics(text, 60)
    assert rep["ok"] and rep["errors"] == [] and code in [w["code"] for w in rep["warnings"]]


def test_free_form_and_unicode_tags_are_tags() -> None:
    rep = check_lyrics("[Verse 1 - Rap]\nyo\n[Pré-refrain]\nla\n[Chorus x2]\nla\n[Ritornello]\nla\n[1]\nla", 60)
    assert rep["ok"] and rep["sections"] == ["Verse", "Pré-refrain", "Chorus", "Ritornello", "1"]
    msgs = " ".join(w["message"] for w in rep["warnings"])
    assert "empty" not in msgs  # a tag with text in it is never called empty
    assert "[Chorus x2]" not in msgs and "[Verse]" not in msgs  # known tags with a suffix are known
    assert "[Pré-refrain]" in msgs and "[Ritornello]" in msgs


def test_advice_is_a_warning_not_an_error() -> None:
    long = "[Verse]\n" + "\n".join(f"riga {i}" for i in range(20))
    rep = check_lyrics(long, 30)
    assert rep["ok"] and [w["code"] for w in rep["warnings"]] == ["too_many_lines"]
    assert [w["code"] for w in check_lyrics("solo parole", 60)["warnings"]] == ["no_tags"]
    assert [w["code"] for w in check_lyrics("[Rap]\nyo", 60)["warnings"]] == ["unknown_tag"]
    assert check_lyrics("[Instrumental]", 10)["instrumental"] is True


def test_the_limits_endpoint_and_bad_lyrics_are_refused_before_anything_starts(tmp_path) -> None:
    client, music = _app(tmp_path)
    lim = client.get("/api/music/limits").json()
    assert lim["max_lyrics_chars"] == MAX_LYRICS_CHARS and lim["max_seconds"] == 240 and "Chorus" in lim["section_tags"]
    r = client.post("/api/music", json={"prompt": "x", "caption": "pop", "lyrics": "x" * (MAX_LYRICS_CHARS + 1)})
    assert r.status_code == 422
    r = client.post("/api/music/variants", json={"prompt": "x", "caption": "pop", "lyrics": "", "instrumental": False})
    assert r.status_code == 400 and "lyrics" in r.json()["detail"]
    assert music.bodies == []


@pytest.mark.parametrize("lyrics", [
    "[Verse\nla la",                       # a tag not closed
    "[Verse] parole sulla stessa riga",    # a tag and words on one line
    "[]\nla",                              # an empty tag
    "[Verse 1 - Rap]\nyo",                 # a free-form suffix
    "[Pré-refrain]\nla\n[Ritornello]\nla",  # Unicode and unknown tags
    "solo parole, nessun tag",
    "",                                    # an instrumental, as before
])
def test_api_music_accepts_every_lyrics_it_accepted_before(tmp_path, lyrics) -> None:
    client, music = _app(tmp_path)
    r = client.post("/api/music", json={"prompt": "x", "caption": "pop", "lyrics": lyrics, "duration": 30})
    assert r.status_code == 200, r.text
    assert _wait(client, r.json()["id"])["status"] == "completed"
    src = r.json()["id"]
    if lyrics.strip():  # and again / another style of it too
        assert client.post(f"/api/music/{src}/again", json={}).status_code == 200
        assert client.post(f"/api/music/{src}/restyle", json={"caption": "rock"}).status_code == 200


@pytest.mark.parametrize("sent, stored", [(-1, None), (2**31, 0), (2**40 + 5, (2**40 + 5) % 2**31), (0, 0),
                                          (123, 123)])
def test_any_int_seed_is_accepted_and_the_effective_one_stored(tmp_path, sent, stored) -> None:
    client, music = _app(tmp_path)
    r = client.post("/api/music", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS, "seed": sent})
    assert r.status_code == 200, r.text
    snap = _wait(client, r.json()["id"])
    got = music.bodies[0]["seed"]
    assert 0 <= got <= 2**31 - 1 and snap["seed"] == got
    if stored is not None:
        assert got == stored
    assert client.get(f"/api/library/{snap['id']}").json()["extra"]["seed"] == got


def test_group_id_is_validated(tmp_path) -> None:
    client, music = _app(tmp_path)
    r = client.post("/api/music", json={"prompt": "x", "caption": "pop", "group_id": "../etc", "variant": "A"})
    assert r.status_code == 422
    ok = client.post("/api/music", json={"prompt": "x", "caption": "pop", "group_id": "grp_0123456789abcdef"})
    assert ok.status_code == 200


def test_lyrics_are_written_without_composing(tmp_path) -> None:
    client, music = _app(tmp_path)
    r = client.post("/api/music/lyrics", json={"prompt": "una canzone sull'estate", "duration": 45})
    assert r.status_code == 200
    out = r.json()
    assert out["planned"] is True and out["lyrics"] == LYRICS.strip() and out["caption"] == "italian pop, female vocals"
    assert out["duration"] == 45 and out["check"]["sections"] == ["Verse", "Chorus"] and out["limits"]["max_seconds"] == 240
    assert music.bodies == [] and client.get("/api/jobs").json()["jobs"] == []


def test_lyrics_the_model_cannot_write_are_left_for_the_person_to_type(tmp_path) -> None:
    def broken(prompt):
        raise ValueError("not JSON")

    client, _ = _app(tmp_path, broken)
    out = client.post("/api/music/lyrics", json={"prompt": "una canzone sull'estate"}).json()
    assert out["planned"] is False and out["lyrics"] == "" and out["notice"] and out["caption"]
    # and A/B without lyrics cannot pretend: refused with the reason
    r = client.post("/api/music/variants", json={"prompt": "una canzone sull'estate"})
    assert r.status_code == 503


# -- effective parameters ------------------------------------------------------------------------------------

def test_a_song_stores_its_effective_parameters_and_again_reproduces_them(tmp_path) -> None:
    client, music = _app(tmp_path)
    edited = LYRICS.strip().replace("piano", "forte")
    r = client.post("/api/music", json={"prompt": "estate", "title": "La mia estate", "caption": "acoustic folk",
                                        "lyrics": edited, "language": "it", "duration": 50, "session_id": "s1"})
    assert r.status_code == 200
    snap = _wait(client, r.json()["id"])
    assert snap["status"] == "completed", snap
    seed = music.bodies[0]["seed"]
    assert isinstance(seed, int) and seed > 0  # LocalMesh picked one: the song knows it
    ex = client.get(f"/api/library/{snap['id']}").json()["extra"]
    assert ex["lyrics"] == edited and ex["caption"] == "acoustic folk" and ex["title"] == "La mia estate"
    assert ex["duration"] == 50 and ex["seed"] == seed and ex["steps"] == 8
    assert ex["model"] == "acestep-v15-xl-turbo" and ex["model_version"] == "1.5.0" and ex["lm"] == "acestep-5Hz-lm-1.7B"
    assert snap["seed"] == seed and snap["model_version"] == "1.5.0"  # the job and its library item say the same

    again = client.post(f"/api/music/{snap['id']}/again", json={})
    assert again.status_code == 200
    snap2 = _wait(client, again.json()["id"])
    assert snap2["status"] == "completed" and snap2["id"] != snap["id"]
    first, second = music.bodies
    assert second == {**first, "steps": 8}  # same everything, the stored steps sent explicitly
    a = client.get(f"/api/music/{snap['id']}/content").content
    b = client.get(f"/api/music/{snap2['id']}/content").content
    assert a == b  # the (deterministic) fake worker makes the same song from the same settings
    assert client.get(f"/api/library/{snap2['id']}").json()["session_id"] == "s1"


def test_again_refuses_a_song_made_before_settings_were_stored(tmp_path) -> None:
    client, _ = _app(tmp_path)
    lib = client.app.state.ctx.library
    lib.add("music", "old", {"song.mp3": b"ID3"}, item_id="music_old0000000000000000",
            extra={"title": "Old", "caption": "pop", "lyrics": LYRICS.strip()})
    r = client.post("/api/music/music_old0000000000000000/again", json={})
    assert r.status_code == 409 and "another style" in r.json()["detail"]
    assert client.post("/api/music/music_nope/again", json={}).status_code == 404


def test_the_worker_headers_become_the_songs_parameters() -> None:
    info = song_info({"x-seed": "42", "x-steps": "8", "x-model": "acestep-v15-xl-turbo", "x-model-version": "1.5.1"})
    assert info == {"seed": 42, "steps": 8, "model": "acestep-v15-xl-turbo", "model_version": "1.5.1"}
    assert song_info({"x-seed": "?"}) == {}


# -- same lyrics, another style ------------------------------------------------------------------------------

def test_another_style_keeps_the_lyrics_byte_identical(tmp_path) -> None:
    client, music = _app(tmp_path)
    lyrics = "[Verse]\nCaffè, perché? — «sì»\t ok\n\n\n[Chorus]\n🎵 ancora 🎵"
    r = client.post("/api/music", json={"prompt": "x", "caption": "pop", "lyrics": lyrics, "duration": 30})
    src = _wait(client, r.json()["id"])
    stored = client.get(f"/api/library/{src['id']}").json()["extra"]["lyrics"]
    assert stored == lyrics
    assert client.post(f"/api/music/{src['id']}/restyle", json={"caption": "  "}).status_code == 400
    r = client.post(f"/api/music/{src['id']}/restyle", json={"caption": "dark synthwave, male vocals",
                                                             "lyrics": "ignored"})
    assert r.status_code == 200
    new = _wait(client, r.json()["id"])
    assert new["status"] == "completed"
    body = music.bodies[1]
    assert body["lyrics"].encode("utf-8") == lyrics.encode("utf-8")
    assert body["caption"] == "dark synthwave, male vocals" and body["duration"] == 30
    assert body["seed"] != music.bodies[0]["seed"]
    assert client.get(f"/api/library/{new['id']}").json()["extra"]["lyrics"].encode() == lyrics.encode()


def test_another_style_as_two_takes(tmp_path) -> None:
    client, music = _app(tmp_path)
    src = _wait(client, client.post("/api/music", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS}).json()["id"])
    r = client.post(f"/api/music/{src['id']}/restyle", json={"caption": "jazz", "variants": 2})
    assert r.status_code == 200 and r.json()["object"] == "music.variants"
    for snap in r.json()["data"]:
        _wait(client, snap["id"])
    takes = music.bodies[1:]
    assert len(takes) == 2 and {b["caption"] for b in takes} == {"jazz"}
    assert takes[0]["lyrics"] == takes[1]["lyrics"] == LYRICS.strip()
    assert takes[0]["seed"] != takes[1]["seed"]


# -- A/B takes -----------------------------------------------------------------------------------------------

def test_variant_seeds_differ() -> None:
    for _ in range(50):
        a, b = variant_seeds()
        assert a != b
    assert variant_seeds(7)[0] == 7


def test_ab_makes_two_jobs_with_different_seeds_and_one_group(tmp_path) -> None:
    asked: list[str] = []

    def writer(prompt):
        asked.append(prompt)
        return {"title": "Estate", "caption": "italian pop", "language": "it", "duration": 40, "lyrics": LYRICS}

    client, music = _app(tmp_path, writer)
    r = client.post("/api/music/variants", json={"prompt": "una canzone sull'estate", "session_id": "s-ab"},
                    headers={"Idempotency-Key": "ab-1"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["object"] == "music.variants" and out["group_id"].startswith("grp_")
    a, b = out["data"]
    assert a["id"] != b["id"] and a["group_id"] == b["group_id"] == out["group_id"]
    assert (a["variant"], b["variant"]) == ("A", "B")
    sa, sb = _wait(client, a["id"]), _wait(client, b["id"])
    assert sa["status"] == sb["status"] == "completed"
    assert asked == ["una canzone sull'estate"]  # the lyrics were written once, for both
    ba, bb = music.bodies
    assert ba["seed"] != bb["seed"] and ba["lyrics"] == bb["lyrics"] and ba["caption"] == bb["caption"]
    for snap in (sa, sb):
        ex = client.get(f"/api/library/{snap['id']}").json()["extra"]
        assert ex["group_id"] == out["group_id"] and ex["variant"] == snap["variant"]
    # the request is in its chat once, with two results
    msgs = client.get("/api/sessions/s-ab").json()["messages"]
    assert sum(1 for m in msgs if m["role"] == "user") == 1
    # the same key again: the same pair, no new jobs
    again = client.post("/api/music/variants", json={"prompt": "una canzone sull'estate", "session_id": "s-ab"},
                        headers={"Idempotency-Key": "ab-1"}).json()
    assert [s["id"] for s in again["data"]] == [a["id"], b["id"]] and len(music.bodies) == 2


def test_keep_deletes_only_the_other_take(tmp_path) -> None:
    client, _ = _app(tmp_path)
    other = _wait(client, client.post("/api/music", json={"prompt": "y", "caption": "rock", "lyrics": LYRICS}).json()["id"])
    out = client.post("/api/music/variants", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS}).json()
    a, b = (_wait(client, s["id"]) for s in out["data"])
    assert client.post(f"/api/music/{other['id']}/keep").status_code == 409  # not a take
    r = client.post(f"/api/music/{a['id']}/keep")
    assert r.status_code == 200 and r.json() == {"kept": a["id"], "deleted": [b["id"]], "group_id": out["group_id"]}
    ids = {i["id"] for i in client.get("/api/library?kind=music").json()["items"]}
    assert ids == {a["id"], other["id"]}
    # keeping again deletes nothing more
    assert client.post(f"/api/music/{a['id']}/keep").json()["deleted"] == []


# -- A/B is atomic from the caller's view (review of #203) ----------------------------------------------------

def _refuse(peer="gpu", text="This song is set to be made on gpu, which is offline: not sent."):
    from localmesh.mesh.forward import Decision

    return Decision("refuse", "forward_offline", peer_name=peer, refusal=text)


def _gate(music):
    """Songs wait for the returned event: a take stays in progress while the test looks at it."""
    import threading

    gate = threading.Event()
    real = music.generate_song

    def slow(body):
        gate.wait(10)
        return real(body)
    music.generate_song = slow
    return gate


def test_ab_refused_for_both_answers_the_refusal_and_starts_nothing(tmp_path, monkeypatch) -> None:
    client, music = _app(tmp_path)
    fw = client.app.state.ctx.forwarder
    monkeypatch.setattr(fw, "decide", lambda kind, **k: _refuse())
    r = client.post("/api/music/variants", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS})
    assert r.status_code == 503 and r.json()["detail"] == _refuse().refusal
    assert r.json()["error"]["type"] == "forward_refused"
    assert client.get("/api/music").json()["data"] == [] and music.bodies == []


def _refuse_take_b(monkeypatch, state):
    from localmesh.mesh import forward as fwd_mod

    real = fwd_mod.route

    def route(fw, kind, **kw):
        if kw["fields"].get("variant") == "B" and state["refuse"]:
            return None, fw.refusal_response(_refuse(text="gpu refused take B.")), None
        return real(fw, kind, **kw)
    monkeypatch.setattr(fwd_mod, "route", route)


def test_take_b_refused_without_a_key_stops_take_a_and_never_answers_500(tmp_path, monkeypatch) -> None:
    client, music = _app(tmp_path)
    gate = _gate(music)
    _refuse_take_b(monkeypatch, {"refuse": True})
    r = client.post("/api/music/variants", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS})
    assert r.status_code == 503, r.text
    body = r.json()
    a_id = body["take_a"]["id"]
    assert "gpu refused take B." in body["detail"] and a_id in body["detail"] and "stopped" in body["detail"]
    gate.set()
    assert _wait(client, a_id)["status"] == "cancelled"  # no half pair left running


def test_take_b_refused_with_a_key_names_take_a_and_a_retry_completes_the_same_pair(tmp_path, monkeypatch) -> None:
    calls: list[str] = []

    def writer(prompt):  # different words every time: B must reuse A's, never get new ones
        calls.append(prompt)
        return {"title": "Estate", "caption": f"italian pop {len(calls)}", "language": "it", "duration": 40,
                "lyrics": f"[Verse]\nparole numero {len(calls)}\n"}
    client, music = _app(tmp_path, writer)
    state = {"refuse": True}
    _refuse_take_b(monkeypatch, state)
    req = {"prompt": "una canzone sull'estate"}
    r = client.post("/api/music/variants", json=req, headers={"Idempotency-Key": "ab-retry"})
    assert r.status_code == 207, r.text
    part = r.json()
    a = part["data"][0]
    assert part["partial"] is True and part["error"]["variant"] == "B" and a["id"] in part["detail"]
    assert a["variant"] == "A" and a["group_id"] == part["group_id"]
    assert _wait(client, a["id"])["status"] == "completed"  # take A was kept going
    # the cause is gone: the same request again makes take B in the same pair, with the same words and style
    state["refuse"] = False
    r2 = client.post("/api/music/variants", json=req, headers={"Idempotency-Key": "ab-retry"})
    assert r2.status_code == 200, r2.text
    out = r2.json()
    a2, b2 = out["data"]
    assert a2["id"] == a["id"] and a2.get("idempotent_replay") is True
    assert out["group_id"] == part["group_id"] == b2["group_id"]
    b_done = _wait(client, b2["id"])
    assert b_done["status"] == "completed" and b_done["variant"] == "B"
    ba, bb = music.bodies
    assert ba["lyrics"] == bb["lyrics"] == "[Verse]\nparole numero 1" and ba["caption"] == bb["caption"]
    assert ba["seed"] != bb["seed"] and calls == ["una canzone sull'estate"]  # written once
    lib = {i["id"]: i for i in client.get("/api/library?kind=music").json()["items"]}
    assert lib[a["id"]]["extra"]["group_id"] == lib[b2["id"]]["extra"]["group_id"] == out["group_id"]


def test_keep_waits_for_a_take_still_made_on_a_peer(tmp_path) -> None:
    from localmesh.mesh.forward import ForwardedJob

    client, _ = _app(tmp_path)
    ctx = client.app.state.ctx
    out = client.post("/api/music/variants", json={"prompt": "x", "caption": "pop", "lyrics": LYRICS}).json()
    a, b = (_wait(client, s["id"]) for s in out["data"])
    group = out["group_id"]
    # a third take of the group still coming back from a peer (forwarded here, this run)
    fj = ForwardedJob(ctx.forwarder, "music_fwd_test1", "music", "gpu", session_id=None, prompt="x",
                      body={"group_id": group, "variant": "B"}, limited=False)
    fj.extra["group_id"] = group
    fj.status = "running"
    ctx.forwarder.jobs[fj.id] = fj
    r = client.post(f"/api/music/{a['id']}/keep")
    assert r.status_code == 409 and r.json()["detail"] == "The other take is still being made."
    fj.status, fj.copy = "completed", "copying"  # done there, the file is still being copied here
    assert client.post(f"/api/music/{a['id']}/keep").status_code == 409
    del ctx.forwarder.jobs[fj.id]
    # only the job log knows it (a forwarded take of an earlier run, still running)
    ctx.job_log.create("music_fwd_test2", "music", state="running", request={"group_id": group, "variant": "B"})
    assert client.post(f"/api/music/{a['id']}/keep").status_code == 409
    ctx.job_log.update("music_fwd_test2", state="completed")
    r = client.post(f"/api/music/{a['id']}/keep")
    assert r.status_code == 200 and r.json()["deleted"] == [b["id"]]


# -- the web app -------------------------------------------------------------------------------------------------

def test_the_studio_module_is_served_cached_and_used(tmp_path) -> None:
    from pathlib import Path

    client, _ = _app(tmp_path)
    r = client.get("/assets/music-studio.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    for name in ("openLyricsEditor", "composeTakes", "decorateSong", "checkLyrics"):
        assert f"export function {name}" in r.text or f"export async function {name}" in r.text
    ui = Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui"
    assert '"/assets/music-studio.js"' in (ui / "sw.js").read_text(encoding="utf-8")
    assert "openLyricsEditor(text.trim())" in (ui / "app.js").read_text(encoding="utf-8")  # music mode: lyrics first
    assert "decorateSong(" in (ui / "hub.js").read_text(encoding="utf-8")  # the Library viewer has the actions
