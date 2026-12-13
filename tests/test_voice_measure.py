"""Hands-free voice (#157): no audio lost at the end of a turn, chunks in order and once, retries reported, and
per-turn measurements without any content."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import localmesh.routes_voice as rv
from localmesh.api import create_app
from localmesh.runtime.piper import PiperError

UI = Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui"
SAID = "Ciao, come stai oggi?"


class FakePiper:
    def voices(self) -> list[str]:
        return ["it_IT-paola-medium"]

    def voice_for(self, lang: str):
        return "it_IT-paola-medium" if lang == "it" else None

    def synthesize(self, text: str, voice: str) -> bytes:
        if not text:
            raise PiperError("empty")
        return b"RIFF" + text.encode()


class FakeSpeech:
    """A speech server that records the audio it was asked to transcribe."""

    def __init__(self, text: str = SAID) -> None:
        self.text = text
        self.heard: list[bytes] = []

    def status(self):
        return {"transcription": "fake-whisper", "speech": None}

    def transcribe(self, audio, filename, ctype, fields):
        self.heard.append(audio)
        return httpx.Response(200, json={"text": self.text})


@pytest.fixture
def voice(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rv, "FILLER_AFTER_S", 99)
    monkeypatch.setattr(rv, "LIVE_END_WAIT_S", 1.0)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=FakePiper())
    speech = FakeSpeech()
    app.state.ctx.speech = speech
    app.state.voice_stats.report_wait_s = 0  # log at once in tests, no timers left behind
    return TestClient(app), speech, app


def _pcm(value: int, frames: int = 3200) -> bytes:
    return value.to_bytes(2, "little", signed=True) * frames


def _end(client: TestClient, uid: str, **body) -> list[dict]:
    with client.stream("POST", f"/api/voice/live/{uid}/end", json=body) as r:
        assert r.status_code == 200
        return [json.loads(line) for line in r.iter_lines() if line]


def _start(client: TestClient, sid: str = "m1") -> str:
    return client.post("/api/voice/live", json={"lang": "it", "session_id": sid}).json()["id"]


def test_a_last_chunk_still_on_its_way_at_the_end_is_waited_for_and_kept(voice) -> None:
    """The end once went out before the last buffer: the last syllables were lost. The end now says how many chunks
    were sent, and the server waits for one that is late."""
    client, speech, _app = voice
    uid = _start(client)
    for seq in (0, 1):
        assert client.post(f"/api/voice/live/{uid}/audio?seq={seq}", content=_pcm(seq + 1)).status_code == 200

    def late() -> None:
        time.sleep(0.3)
        client.post(f"/api/voice/live/{uid}/audio?seq=2", content=_pcm(3))

    threading.Thread(target=late).start()
    events = _end(client, uid, chunks=3, lost=[])
    assert not [e for e in events if e["type"] == "audio_lost"]
    assert events[-1]["type"] == "done"
    wav = speech.heard[-1]
    assert wav.endswith(_pcm(1) + _pcm(2) + _pcm(3))  # all of it, the last chunk included, in order
    assert events[-1]["measure"]["chunks"] == 3 and events[-1]["measure"]["chunks_lost"] == 0


def test_out_of_order_and_duplicate_chunks_are_assembled_once_in_order(voice) -> None:
    client, speech, _app = voice
    uid = _start(client)
    for seq in (2, 0, 0, 1, 2):  # 2 comes early, 0 and 2 are retried after their first try did arrive
        r = client.post(f"/api/voice/live/{uid}/audio?seq={seq}", content=_pcm(seq + 10)).json()
    assert r["duplicate"] is True and r["bytes"] == 3 * len(_pcm(0))
    events = _end(client, uid, chunks=3, lost=[])
    assert speech.heard[-1].endswith(_pcm(10) + _pcm(11) + _pcm(12))
    assert len(speech.heard[-1]) == 44 + 3 * len(_pcm(0))  # WAV header + each chunk once
    measure = events[-1]["measure"]
    assert measure["chunks_duplicate"] == 2 and measure["chunks_out_of_order"] == 1


def test_a_chunk_that_never_arrives_is_reported_to_the_page_and_the_log(voice, caplog) -> None:
    client, speech, app = voice
    uid = _start(client)
    client.post(f"/api/voice/live/{uid}/audio?seq=0", content=_pcm(1))
    client.post(f"/api/voice/live/{uid}/audio?seq=2", content=_pcm(3))  # 1 was given up on by the page
    with caplog.at_level(logging.INFO, logger=rv._log.name):
        t0 = time.monotonic()
        events = _end(client, uid, chunks=3, lost=[1], retried=3)
    assert time.monotonic() - t0 < 1.0  # the page said 1 is lost: no waiting for it
    assert events[0] == {"type": "audio_lost", "chunks": 1, "of": 3}
    assert speech.heard[-1].endswith(_pcm(1) + _pcm(3))  # what came after the hole is kept, in order
    assert events[-1]["type"] == "done" and events[-1]["measure"]["chunks_lost"] == 1
    assert any("1 of 3 audio chunks never arrived" in r.getMessage() for r in caplog.records)
    turn = events[-1]["measure"]["turn"]
    client.post("/api/voice/stats", json={"turn": turn, "chunks_retried": 3, "chunks_lost": 1, "first_audible_ms": 900})
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(f"voice turn {turn}")]
    assert len(lines) == 1 and "chunks_lost=1" in lines[0]  # one line per turn
    summary = app.state.voice_stats.snapshot()["summary"]
    assert summary["chunks_lost"] == 1 and summary["turns_with_lost_audio"] == 1


def test_an_older_page_without_sequence_numbers_still_works(voice) -> None:
    client, speech, _app = voice
    uid = _start(client)
    client.post(f"/api/voice/live/{uid}/audio", content=_pcm(1))
    client.post(f"/api/voice/live/{uid}/audio", content=_pcm(2))
    events = _end(client, uid)
    assert events[-1]["type"] == "done" and speech.heard[-1].endswith(_pcm(1) + _pcm(2))


def test_stats_hold_numbers_only_and_need_the_owner(voice) -> None:
    client, _speech, app = voice
    uid = _start(client, "secret-chat")
    client.post(f"/api/voice/live/{uid}/audio?seq=0", content=_pcm(5))
    events = _end(client, uid, chunks=1, lost=[])
    reply = events[-1]["reply"]
    turn = events[-1]["measure"]["turn"]
    # the page reports its own numbers; anything else it sends (words, ids, nested values) is dropped
    assert client.post("/api/voice/stats", json={
        "turn": turn, "first_audible_ms": 1234, "heard_ms": 456, "barge_in": True, "false_barge_in": False,
        "text": SAID, "outcome": SAID, "session_id": "secret-chat", "heard_ms_extra": {"x": SAID}}).status_code == 200
    with client.stream("POST", "/api/voice/turn", json={"text": "Una domanda privata", "lang": "it"}) as r:
        [json.loads(line) for line in r.iter_lines() if line]
    stats = client.get("/api/voice/stats").json()
    dump = json.dumps(stats)
    for secret in (SAID, "Ciao", reply[:12], "secret-chat", "Una domanda privata"):
        assert secret not in dump
    hands_free = next(t for t in stats["turns"] if t["id"] == turn)
    assert hands_free["first_audible_ms"] == 1234 and hands_free["barge_in"] is True
    assert hands_free["outcome"] == "answered" and hands_free["mode"] == "hands-free"
    assert {"transcript_ms", "first_token_ms", "first_sentence_ms", "total_ms"} <= hands_free.keys()
    assert stats["turns"][0]["mode"] == "push"
    assert stats["summary"]["first_useful_sentence_ms"]["median"] == 1234
    assert stats["summary"]["barge_ins"] == 1
    allowed = set(rv._STAT_INTS) | set(rv._STAT_FLAGS) | set(rv._STAT_WORDS) | {"id", "at", "reported"}
    assert all(set(t) <= allowed for t in stats["turns"])
    # from another machine without a token: refused
    remote = TestClient(app, client=("192.168.1.50", 40000))
    assert remote.get("/api/voice/stats").status_code == 403
    assert client.post("/api/voice/stats", json={"turn": "nope"}).status_code == 404


def test_a_false_barge_in_too_short_to_send_is_counted(voice) -> None:
    client, _speech, app = voice
    uid = _start(client)
    assert client.post("/api/voice/stats", json={"turn": uid, "barge_in": True, "false_barge_in": True,
                                                 "outcome": "too_short"}).status_code == 200
    summary = app.state.voice_stats.snapshot()["summary"]
    assert summary["false_barge_ins"] == 1 and summary["turns"] == 1
    assert client.post(f"/api/voice/live/{uid}/pause").status_code == 404  # the utterance is gone


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_sends_the_last_chunk_retries_and_reports_lost_ones() -> None:
    """voice-live.js, run by node: the end sends the audio still buffered (the bug: it was cleared first); a failed
    chunk is tried again with the same sequence number; one that keeps failing is counted as lost."""
    script = """
import { LiveUtterance, VoiceMeter } from %s;
const out = {};
const calls = [];
let fail = new Map();
const send = async (path, body) => {
  calls.push(path);
  const m = path.match(/seq=(\\d+)/);
  if (m && fail.has(+m[1])) {
    const left = fail.get(+m[1]);
    if (left !== 0) { fail.set(+m[1], left - 1); if (left === "net") throw new Error("offline"); return { ok: false, status: 503 }; }
  }
  return { ok: true, status: 200 };
};
const frame = () => new Int16Array(320);
const noWait = async () => {};
// 1. 15 frames: one chunk of 10 goes at once, 5 stay in the buffer; the end must send them
let u = new LiveUtterance({ send, begin: async () => "u1", sleep: noWait });
for (let i = 0; i < 15; i++) u.push(frame());
let r = await u.end();
out.last = { chunks: r.chunks, lost: r.lost, sent: calls.filter((c) => c.includes("/audio")) };
// 2. chunk 0 fails twice (503) then passes; chunk 1 always fails
calls.length = 0;
fail = new Map([[0, 2], [1, 99]]);
const lostSeen = [];
u = new LiveUtterance({ send, begin: async () => "u2", sleep: noWait, onLost: (seq) => lostSeen.push(seq) });
for (let i = 0; i < 20; i++) u.push(frame());
r = await u.end();
out.retry = { chunks: r.chunks, lost: r.lost, retried: r.retried, lostSeen,
  tries0: calls.filter((c) => c.endsWith("seq=0")).length, tries1: calls.filter((c) => c.endsWith("seq=1")).length };
// 3. a refused chunk (404: the utterance expired) is not retried
calls.length = 0;
const refuse = async (path) => { calls.push(path); return { ok: false, status: 404 }; };
u = new LiveUtterance({ send: refuse, begin: async () => "u3", sleep: noWait });
u.push(frame()); r = await u.end();
out.refused = { lost: r.lost, tries: calls.length };
// 4. the meter: from the end of speech, barge-ins true and false
let now = 0;
const m = new VoiceMeter({ now: () => now });
const t1 = m.start(true); now = 1000; m.speechEnded(t1, 700); m.sent(t1, { id: "a", chunks: 3, retried: 1, lost: [] });
now = 1500; m.heard(t1); now = 2100; m.sentence(t1); m.audible(t1, 2300);
m.finish(t1, "answered", { first_token_ms: 400 });
const t2 = m.start(true); m.speechEnded(t2, 0); m.finish(t2, "too_short");
out.meter = { numbers: m.numbers(t1), report: m.report(t1), summary: m.summary(), report2: m.report(t2) };
console.log(JSON.stringify(out));
""" % json.dumps((UI / "voice-live.js").as_uri())
    run = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["last"]["chunks"] == 2 and out["last"]["lost"] == []
    assert out["last"]["sent"] == ["/api/voice/live/u1/audio?seq=0", "/api/voice/live/u1/audio?seq=1"]
    assert out["retry"]["tries0"] == 3 and out["retry"]["lost"] == [1] and out["retry"]["lostSeen"] == [1]
    assert out["retry"]["tries1"] == 4 and out["retry"]["retried"] == 2 + 3
    assert out["refused"] == {"lost": [0], "tries": 1}
    meter = out["meter"]
    assert meter["numbers"] == {"upload_ms": 700, "heard_ms": 1200, "first_token_ms": 1100, "first_sentence_ms": 1800,
                                "first_audible_ms": 2000}
    assert meter["report"]["first_audible_ms"] == 2000 and meter["report"]["chunks_retried"] == 1
    assert meter["summary"]["bargeIns"] == 1 and meter["summary"]["falseBargeIns"] == 1
    assert meter["summary"]["median"] == 2000
    assert meter["report2"]["false_barge_in"] is True and meter["report2"]["outcome"] == "too_short"


def test_the_page_wires_the_measurements_and_the_new_module_is_served(voice) -> None:
    client, _speech, _app = voice
    assert client.get("/assets/voice-live.js").status_code == 200
    sw = (UI / "sw.js").read_text(encoding="utf-8")
    assert '"/assets/voice-live.js"' in sw
    js = (UI / "voice.js").read_text(encoding="utf-8")
    assert "u.live.end().then" in js and "hfFlush" not in js  # the end flushes through the utterance itself
    assert '"/api/voice/stats"' in js and 'includes("voice")' in js and 'ev.type === "audio_lost"' in js
