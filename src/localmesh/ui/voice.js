// Voice mode: talk to the current chat and hear the answer sentence by sentence while it is being written.
// The server does the work (POST /api/voice/turn: transcription, the chat model, the voice); this module records
// the microphone, plays the sentences in order and shows them as subtitles. A turn is an ordinary chat turn.
import { apiFetch } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { trapFocus } from "/assets/layout.js";
import { LiveUtterance, VoiceMeter } from "/assets/voice-live.js";

const HOLD_MS = 350; // a press shorter than this is a tap: recording stays on until the next tap
const MIN_AUDIO_MS = 350;

/** helpers: { showToast, sessionId(), pendingProject(sid), guardRunActive(), onTurnDone(compaction, sent, done) } */
export function initVoice(helpers) {
  const panel = document.createElement("section");
  panel.id = "voicePanel";
  panel.className = "voice-panel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-modal", "true");
  panel.setAttribute("data-no-i18n", ""); // labels are translated here; what was said must never be
  panel.innerHTML = `
    <header class="voice-head">
      <h2 class="voice-title">${icon("mic", 17)} <span id="voiceTitle"></span></h2>
      <button id="voiceCloseBtn" class="btn-ghost btn-icon" type="button" aria-label="Close" title="Close">${icon("x", 16)}</button>
    </header>
    <div id="voiceCharacters" class="voice-characters" role="radiogroup" hidden></div>
    <div id="voiceFace" class="voice-face" hidden><canvas id="voiceFaceCanvas"></canvas><div id="voiceCredits" class="voice-credits"></div></div>
    <div class="voice-body" aria-live="polite">
      <p id="voiceYou" class="voice-you" hidden></p>
      <p id="voiceReply" class="voice-reply"></p>
    </div>
    <footer class="voice-foot">
      <section id="voiceDebug" class="voice-debug" hidden></section>
      <div id="voiceStatus" class="voice-status"></div>
      <button id="voiceTalkBtn" class="voice-talk" type="button">${icon("mic", 30)}</button>
      <label class="voice-handsfree"><span class="switch-pill"><input type="checkbox" id="voiceHandsFree" /><span class="switch-track"></span></span>
        <span id="voiceHandsFreeLabel"></span></label>
      <div id="voiceHint" class="voice-hint"></div>
    </footer>`;
  document.body.appendChild(panel);
  const $ = (id) => document.getElementById(id);
  const talkBtn = $("voiceTalkBtn");
  const youEl = $("voiceYou");
  const replyEl = $("voiceReply");

  let state = "idle"; // idle | recording | sending | thinking | speaking
  let stream = null;
  let recorder = null;
  let chunks = [];
  let recStart = 0;
  let pressAt = 0;
  let latched = false;
  let turn = null; // { ac, done }
  let ctx = null;
  let playHead = 0;
  let playing = new Set();
  let chain = Promise.resolve();
  let wakeLock = null;

  // -- measurements (#157): every turn is timed; ?debug=voice shows them here -------------------------------
  const meter = new VoiceMeter();
  const debugOn = new URLSearchParams(location.search).getAll("debug").join(",").split(",").includes("voice");
  const fmtMs = (v) => (v === null || v === undefined ? "–" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${v} ms`);
  function renderDebug() {
    const box = $("voiceDebug");
    if (!debugOn || !box) return;
    box.hidden = false;
    box.setAttribute("aria-label", t("Voice measurements"));
    const last = meter.turns[meter.turns.length - 1];
    const n = last ? meter.numbers(last) : {};
    const s = meter.summary();
    const row = (label, value) => `<div><dt>${label}</dt><dd>${value}</dd></div>`;
    box.innerHTML = `<h3 class="voice-debug-title">${t("Voice measurements")}</h3>
      <p class="voice-debug-sub">${t("From the end of speech, last turn")}</p>
      <dl class="voice-debug-grid">
        ${row(t("Heard"), fmtMs(n.heard_ms))}
        ${row(t("First token"), fmtMs(n.first_token_ms))}
        ${row(t("First sentence"), fmtMs(n.first_sentence_ms))}
        ${row(t("Audible"), fmtMs(n.first_audible_ms))}
      </dl>
      <p class="voice-debug-sub">${t("All turns")} (${s.turns})</p>
      <dl class="voice-debug-grid">
        ${row(t("Median"), fmtMs(s.median))}
        ${row("p95", fmtMs(s.p95))}
        ${row(t("Barge-ins"), String(s.bargeIns))}
        ${row(t("False barge-ins"), String(s.falseBargeIns))}
        ${row(t("Chunks retried"), String(s.retried))}
        ${row(t("Chunks lost"), String(s.lost))}
      </dl>`;
  }
  meter.onChange(renderDebug);
  /** What only the page can measure goes to the node's /api/voice/stats (numbers only). */
  function reportTurn(mt) {
    if (!mt || mt.reported || !mt.id) return;
    mt.reported = true;
    apiFetch("/api/voice/stats", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(meter.report(mt)) }).catch(() => {});
  }

  const STATUS = {
    idle: "Hold the button and talk",
    recording: "Listening…",
    sending: "Transcribing…",
    thinking: "Thinking…",
    speaking: "Speaking… press to interrupt",
  };
  function setState(next, statusText) {
    state = next;
    panel.dataset.state = next;
    faceCall("setState", next); // a face made of video loops plays listening, thinking or talking ones
    $("voiceStatus").textContent = statusText || t(STATUS[next]);
    // the icon says what a press does: push-to-talk stops the recording; hands-free only ever stops the answer
    const handsFree = panel.dataset.handsfree === "1";
    const ico = next === "sending" || next === "thinking" ? "loader"
      : next === "recording" ? (handsFree ? "mic" : "stop")
      : next === "speaking" && handsFree ? "stop" : "mic";
    talkBtn.innerHTML = icon(ico, 30);
    talkBtn.setAttribute("aria-pressed", String(next === "recording"));
    talkBtn.setAttribute("aria-label", t(next === "speaking" ? "Stop the answer" : "Talk"));
  }

  // -- playback: sentences in order, one after the other --------------------------------------------
  function audioCtx() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  }
  function stopPlayback() {
    faceCall("stop");
    for (const src of playing) { try { src.onended = null; src.stop(); } catch (_) {} }
    playing = new Set();
    playHead = 0;
    chain = Promise.resolve();
  }
  function maybeIdle(myTurn) {
    if (turn === myTurn && myTurn.done && playing.size === 0 && myTurn.pending === 0) {
      turn = null;
      setState("idle", hf.on ? t("Listening… talk whenever you want") : undefined);
    }
  }
  // how loud the sentence is every 10 ms (0..1, its loud parts near 1): the times of the mouth shapes are
  // estimated for most Piper voices, the loudness is the audio itself, so a face can open the mouth with the voice
  function loudness(buffer) {
    const data = buffer.getChannelData(0);
    const hop = Math.max(1, Math.round(buffer.sampleRate / 100));
    const values = [];
    for (let i = 0; i < data.length; i += hop) {
      let sum = 0;
      const end = Math.min(data.length, i + hop);
      for (let j = i; j < end; j++) sum += data[j] * data[j];
      values.push(Math.sqrt(sum / (end - i)));
    }
    const top = [...values].sort((a, b) => a - b)[Math.floor(values.length * 0.95)] || 1;
    return { step: 10, values: values.map((v) => Math.min(1, v / top)) };
  }
  function enqueue(b64, myTurn, span, ev = null, useful = false) {
    myTurn.pending += 1;
    chain = chain.then(async () => {
      if (turn !== myTurn) return;
      try {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const buffer = await audioCtx().decodeAudioData(bytes.buffer);
        if (turn !== myTurn) return;
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(ctx.destination);
        const at = Math.max(ctx.currentTime + 0.02, playHead);
        playHead = at + buffer.duration;
        playing.add(src);
        if (state !== "speaking") setState("speaking");
        const startIn = Math.max(0, (at - ctx.currentTime) * 1000);
        if (useful && myTurn.mt) meter.audible(myTurn.mt, performance.now() + startIn); // the first useful sentence
        if (span) setTimeout(() => { if (turn === myTurn) span.classList.add("said"); }, startIn);
        // the face changes before the words and moves its mouth with them; a filler ("Mmh, fammi pensare.") has no
        // mouth shapes, only its loudness, so a face that speaks with the audio still moves the lips for it
        if (face) {
          if (ev?.emotion) setTimeout(() => { if (turn === myTurn) faceCall("setExpression", ev.emotion); }, Math.max(0, startIn - 150));
          // the audio leaves the speaker a little later than it starts (output latency, Bluetooth even more)
          const late = ((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000;
          faceCall("speak", ev?.visemes || [], performance.now() + startIn + late, buffer.duration * 1000,
            loudness(buffer));
        }
        src.onended = () => { playing.delete(src); maybeIdle(myTurn); };
        src.start(at);
      } catch (_) { /* a sentence that cannot be decoded is skipped; its text is on screen */ }
    }).finally(() => { myTurn.pending -= 1; maybeIdle(myTurn); });
  }

  // -- one spoken turn ------------------------------------------------------------------------------
  function interrupt() {
    if (turn) {
      turn.ac.abort();
      if (turn.mt) { // talked over or closed: what was measured so far still counts
        if (!turn.mt.outcome) meter.finish(turn.mt, "cancelled");
        reportTurn(turn.mt);
      }
      turn = null;
    }
    stopPlayback();
  }
  /** form: the request body; mt: the turn's measurements (VoiceMeter), if any; json: the body is JSON. */
  async function sendTurn(form, url = "/api/voice/turn", sent = null, mt = null, json = false) {
    // sent: { sid, projectId } as the request left (the chip it carried), for the done event to settle
    const myTurn = { ac: new AbortController(), done: false, pending: 0, sent, mt };
    turn = myTurn;
    setState("sending");
    try {
      const opts = { method: "POST", body: form, signal: myTurn.ac.signal };
      if (json) opts.headers = { "Content-Type": "application/json" };
      const res = await apiFetch(url, opts);
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const row = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (row && turn === myTurn) handle(JSON.parse(row), myTurn);
        }
      }
    } catch (err) {
      if (turn === myTurn) {
        turn = null;
        if (mt) meter.finish(mt, "error");
        setState("idle");
        helpers.showToast(t("Voice turn failed:") + " " + (err.message || err));
      }
      return;
    }
    myTurn.done = true;
    maybeIdle(myTurn);
  }
  function handle(ev, myTurn) {
    const mt = myTurn.mt;
    if (ev.type === "audio_lost") {
      // never silent (#157): part of the audio did not reach the node, the answer may miss words
      helpers.showToast(t("Part of what you said did not reach the node: the answer may miss some words."));
      return;
    }
    if (ev.type === "transcript") {
      if (mt) meter.heard(mt);
      youEl.textContent = ev.text;
      youEl.hidden = false;
      replyEl.textContent = "";
      setState("thinking");
    } else if (ev.type === "filler") {
      enqueue(ev.audio, myTurn, null);
    } else if (ev.type === "sentence") {
      if (mt) meter.sentence(mt);
      const span = document.createElement("span");
      span.textContent = ev.text + " ";
      if (!ev.audio) span.classList.add("said");
      replyEl.appendChild(span);
      replyEl.scrollIntoView({ block: "end" });
      if (ev.audio) enqueue(ev.audio, myTurn, span, ev, true);
    } else if (ev.type === "done") {
      if (mt) {
        if (!mt.id && ev.measure?.turn) mt.id = ev.measure.turn; // a push-to-talk turn: the node named it
        meter.finish(mt, "answered", ev.measure || null);
        // reported once its sentences are scheduled, so the time the first one is heard is known
        chain = chain.then(() => { reportTurn(mt); meter.changed(); });
      }
      if (ev.voice_failed) helpers.showToast(t("The voice is not available: the answer is shown as text."));
      // a character talks in its own chat, not the open one; ev.project_id: the project the chat really is in (#152)
      if (!character) helpers.onTurnDone(ev.compaction, myTurn.sent, { saved: ev.saved, projectId: ev.project_id || null });
    } else if (ev.type === "error") {
      if (mt) {
        if (!mt.id && ev.measure?.turn) mt.id = ev.measure.turn;
        meter.finish(mt, ev.code === "no_speech" ? "no_speech" : "error", ev.measure || null);
        reportTurn(mt);
      }
      turn = null;
      stopPlayback();
      if (ev.code === "no_speech") setState("idle", t("I did not hear anything. Try again."));
      else { setState("idle"); helpers.showToast(t("Voice turn failed:") + " " + (ev.detail || "")); }
    } else if (ev.type === "cancelled") {
      if (mt) meter.finish(mt, "cancelled");
      turn = null;
      setState("idle");
    }
  }

  // -- microphone -----------------------------------------------------------------------------------
  async function micStream() {
    if (stream && stream.active) return stream;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    return stream;
  }
  async function startRecording() {
    if (helpers.guardRunActive()) return;
    interrupt();
    audioCtx(); // unlocked by this tap, so the answer may play later
    let s;
    try {
      s = await micStream();
    } catch (_) {
      helpers.showToast(t("Microphone not available (the page needs HTTPS and permission)"));
      setState("idle");
      return;
    }
    chunks = [];
    recorder = new MediaRecorder(s);
    recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      const ms = performance.now() - recStart;
      const mt = meter.start(false);
      meter.speechEnded(mt); // push-to-talk: the speech ends when the button is released
      const type = recorder.mimeType || "audio/webm";
      const blob = new Blob(chunks, { type });
      recorder = null;
      if (ms < MIN_AUDIO_MS || !blob.size) { setState("idle"); return; }
      const form = new FormData();
      form.append("file", blob, type.includes("mp4") ? "voice.m4a" : type.includes("ogg") ? "voice.ogg" : "voice.webm");
      form.append("lang", (currentLang() || "en").slice(0, 2));
      const sent = turnSent();
      form.append("session_id", sent.sid);
      if (sent.projectId) form.append("project_id", sent.projectId);
      if (character) { form.append("character", character.id); if (face) form.append("face", "1"); }
      mt.endSent = performance.now();
      sendTurn(form, undefined, sent, mt);
    };
    recStart = performance.now();
    recorder.start();
    setState("recording");
  }
  function stopRecording() {
    latched = false;
    if (recorder && recorder.state === "recording") recorder.stop();
  }

  async function press() {
    if (hf.on) { interrupt(); setState("idle", t("Listening… talk whenever you want")); return; } // hands-free: the button only stops the answer
    if (state === "recording") { stopRecording(); return; } // second tap of a tap-to-talk
    pressAt = performance.now();
    latched = false;
    await startRecording();
  }
  function release() {
    if (state !== "recording" || latched) return;
    if (performance.now() - pressAt >= HOLD_MS) stopRecording();
    else latched = true; // a tap: keep listening until the next tap
  }
  talkBtn.addEventListener("pointerdown", (e) => { e.preventDefault(); talkBtn.setPointerCapture?.(e.pointerId); press(); });
  talkBtn.addEventListener("pointerup", release);
  talkBtn.addEventListener("pointercancel", release);
  talkBtn.addEventListener("contextmenu", (e) => e.preventDefault());
  talkBtn.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); press(); } });
  talkBtn.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); release(); } });


  // -- hands-free: the microphone stays open, speech is detected here and streamed to the server -----
  // Energy VAD on 20 ms frames with an adaptive noise floor. Audio goes up in ~200 ms chunks while the person
  // speaks; at a short pause the server already transcribes and starts the answer, which the end releases.
  const VAD = { frameMs: 20, startMs: 80, pauseMs: 260, endMs: 700, preRollMs: 300, minMs: 400, bargeMs: 280 };
  const hf = { on: false, ctx: null, node: null, src: null, floor: 0.004, speaking: false, voicedMs: 0, silentMs: 0,
    utter: null, pre: [], paused: false };
  let hfRate = 16000;

  function hfFloat16k(input, inRate) {
    if (inRate === 16000) return input;
    const ratio = inRate / 16000;
    const out = new Float32Array(Math.floor(input.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const a = Math.floor(i * ratio), b = Math.min(input.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      for (let j = a; j < b; j++) sum += input[j];
      out[i] = sum / Math.max(1, b - a);
    }
    return out;
  }
  function hfPcm(f32) {
    const out = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) out[i] = Math.max(-32768, Math.min(32767, Math.round(f32[i] * 32767)));
    return out;
  }
  function hfSend(path, body, json) {
    const opts = { method: "POST", body };
    if (json) opts.headers = { "Content-Type": "application/json" };
    return apiFetch(path, opts);
  }
  async function hfBeginUtterance(u) {
    u.sent = turnSent();
    const res = await hfSend("/api/voice/live", JSON.stringify({ lang: (currentLang() || "en").slice(0, 2), session_id: u.sent.sid,
      project_id: u.sent.projectId || undefined, character: character ? character.id : undefined, face: face ? "1" : undefined }), true);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()).id;
  }
  function hfStartSpeech() {
    // a barge-in: speech while the answer is being prepared or played (it stops it)
    const bargeIn = state === "speaking" || state === "thinking" || state === "sending";
    hf.speaking = true;
    hf.paused = false;
    interrupt(); // talking over the answer stops it
    const u = { sent: null, mt: meter.start(bargeIn), live: null };
    u.live = new LiveUtterance({ send: (path, body) => hfSend(path, body), begin: () => hfBeginUtterance(u) });
    u.live.chain.then(() => {
      if (!u.live.beginError) return;
      if (hf.utter === u) hf.utter = null; // nothing more goes to an utterance the node never started
      helpers.showToast(t("Voice turn failed:") + " " + (u.live.beginError.message || u.live.beginError));
    });
    hf.utter = u;
    for (const f of hf.pre.splice(0)) u.live.push(f); // the pre-roll: the first syllable is not cut
    setState("recording");
  }
  function hfPause() {
    const u = hf.utter;
    if (!u) return;
    hf.paused = true;
    u.live.pause();
  }
  function hfEnd() {
    const u = hf.utter;
    hf.speaking = false;
    hf.utter = null;
    if (!u) return;
    meter.speechEnded(u.mt, hf.silentMs);
    const tooShort = performance.now() - u.live.started < VAD.minMs + VAD.endMs;
    if (tooShort) setState("idle", t("Listening… talk whenever you want"));
    // the utterance sends its last buffered audio itself before it ends (#157): nothing said is dropped
    u.live.end().then((r) => {
      if (!r.id) return; // it never started on the node: already said
      meter.sent(u.mt, r);
      // retries can hold the end for seconds: if the person has started a new sentence meanwhile, this one is not
      // answered (it would play over them and be saved after the new question)
      if (hf.utter && hf.utter !== u) {
        meter.finish(u.mt, "cancelled");
        return;
      }
      if (tooShort) { // not sent as a turn; a barge-in that was only a noise still counts as a false one
        meter.finish(u.mt, "too_short");
        if (u.mt.bargeIn) reportTurn(u.mt);
        return;
      }
      sendTurn(JSON.stringify({ chunks: r.chunks, lost: r.lost, retried: r.retried }), `/api/voice/live/${r.id}/end`,
        u.sent, u.mt, true);
    });
  }
  function hfFrame(f32) {
    let sum = 0;
    for (let i = 0; i < f32.length; i++) sum += f32[i] * f32[i];
    const rms = Math.sqrt(sum / f32.length);
    const busy = state === "speaking" || state === "thinking" || state === "sending";
    const factor = busy ? 6 : 3; // while the answer plays, only clear speech interrupts (the echo canceller is not perfect)
    const voiced = rms > Math.max(hf.floor * factor, busy ? 0.03 : 0.012);
    if (!hf.speaking && !voiced) hf.floor = hf.floor * 0.98 + rms * 0.02;
    const pcm = hfPcm(f32);
    talkBtn.style.setProperty("--level", String(Math.min(1, rms * 12)));
    if (!hf.speaking) {
      hf.pre.push(pcm);
      if (hf.pre.length > VAD.preRollMs / VAD.frameMs) hf.pre.shift();
      hf.voicedMs = voiced ? hf.voicedMs + VAD.frameMs : 0;
      if (hf.voicedMs >= (busy ? VAD.bargeMs : VAD.startMs)) hfStartSpeech();
      return;
    }
    hf.utter?.live.push(pcm);
    if (voiced) {
      if (hf.paused) hf.paused = false; // went on talking: the server drops what it started at the pause
      hf.silentMs = 0;
    } else {
      hf.silentMs += VAD.frameMs;
      if (!hf.paused && hf.silentMs >= VAD.pauseMs) hfPause();
      if (hf.silentMs >= VAD.endMs) { hfEnd(); return; }
    }
  }
  async function hfStart() {
    if (hf.on) return;
    let s;
    try {
      s = await micStream();
    } catch (_) {
      helpers.showToast(t("Microphone not available (the page needs HTTPS and permission)"));
      $("voiceHandsFree").checked = false;
      return;
    }
    const ctxIn = new (window.AudioContext || window.webkitAudioContext)();
    hfRate = ctxIn.sampleRate;
    const frameLen = Math.round(hfRate * VAD.frameMs / 1000);
    const code = `class F extends AudioWorkletProcessor { constructor(){super(); this.b=new Float32Array(${frameLen}); this.n=0;}
      process(i){ const c=i[0]&&i[0][0]; if(!c) return true; for(let k=0;k<c.length;k++){ this.b[this.n++]=c[k];
      if(this.n===this.b.length){ this.port.postMessage(this.b.slice(0)); this.n=0; } } return true; } }
      registerProcessor('lm-frames', F);`;
    await ctxIn.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: "application/javascript" })));
    const src = ctxIn.createMediaStreamSource(s);
    const node = new AudioWorkletNode(ctxIn, "lm-frames");
    node.port.onmessage = (e) => { if (hf.on) hfFrame(hfFloat16k(e.data, hfRate)); };
    src.connect(node);
    Object.assign(hf, { on: true, ctx: ctxIn, node, src, speaking: false, utter: null, pre: [], voicedMs: 0, silentMs: 0 });
    panel.dataset.handsfree = "1";
    audioCtx();
    setState("idle", t("Listening… talk whenever you want"));
  }
  function hfStop() {
    if (!hf.on) return;
    hf.on = false;
    try { hf.src.disconnect(); hf.node.disconnect(); hf.ctx.close(); } catch (_) {}
    hf.utter = null;
    delete panel.dataset.handsfree;
    talkBtn.style.removeProperty("--level");
    setState("idle");
  }
  $("voiceHandsFree").addEventListener("change", (e) => {
    try { localStorage.setItem("lm_voice_handsfree", e.target.checked ? "1" : "0"); } catch (_) {}
    if (e.target.checked) hfStart(); else hfStop();
  });


  // -- characters: a persona, a voice and (optionally) a face, from ~/.localmesh/characters ---------------
  let characters = [];
  let character = null; // {id, name, face, credits}
  let face = null;      // the character's own module: {setExpression, speak, stop, destroy}
  function faceCall(name, ...args) {
    try { face?.[name]?.(...args); } catch (err) { console.warn("face:", err); }
  }
  /** The chat a turn goes to, and the project chip it carries (#152): a turn that creates the open chat creates it in
   * the project of the project home it was started from (a character's own chat has no project). */
  function turnSent() {
    const sid = turnSession();
    return { sid, projectId: character ? null : (helpers.pendingProject?.(sid) || null) };
  }
  function turnSession() {
    if (!character) return helpers.sessionId();
    const key = `lm_char_session_${character.id}`; // each character keeps its own conversation
    let sid = "";
    try { sid = localStorage.getItem(key) || ""; } catch (_) {}
    if (!sid) {
      sid = `char-${character.id}-` + Math.random().toString(36).slice(2, 10);
      try { localStorage.setItem(key, sid); } catch (_) {}
    }
    return sid;
  }
  // a face with a fixed shape (face_aspect, e.g. a photo) is shown whole at that shape, centred like a video-call
  // tile: filling the screen cropped the photo's top and sides and showed an imitation of its background around it
  let fitObserver = null;
  function fitFace(box, canvas, aspect) {
    const r = box.getBoundingClientRect();
    if (!r.width || !r.height) return;
    let w = r.width;
    let h = w / aspect;
    if (h > r.height) { h = r.height; w = h * aspect; }
    canvas.style.width = `${Math.floor(w)}px`;
    canvas.style.height = `${Math.floor(h)}px`;
    $("voiceCredits").style.right = `${Math.floor((r.width - w) / 2) + 12}px`; // the credit stays on the photo
  }
  // with a face the subtitles float over its lower part (as in a video call), so the face can fill the screen;
  // on a phone turned sideways the face takes the left side and the subtitles go beside it, with the controls
  const sideBySide = window.matchMedia("(orientation: landscape) and (max-height: 600px)");
  function placeSubtitles() {
    const box = $("voiceFace");
    const body = panel.querySelector(".voice-body");
    const over = panel.classList.contains("has-face") && !sideBySide.matches;
    if (over && body.parentElement !== box) box.appendChild(body);
    if (!over && body.parentElement === box) panel.insertBefore(body, panel.querySelector(".voice-foot"));
  }
  sideBySide.addEventListener?.("change", placeSubtitles);
  async function loadFace(c) {
    faceCall("destroy");
    face = null;
    fitObserver?.disconnect();
    fitObserver = null;
    const box = $("voiceFace");
    const body = panel.querySelector(".voice-body");
    const withFace = Boolean(c && c.face);
    box.hidden = !withFace;
    panel.classList.toggle("has-face", withFace);
    placeSubtitles();
    $("voiceCredits").textContent = c?.credits || "";
    if (!withFace) return;
    const old = $("voiceFaceCanvas");
    const canvas = document.createElement("canvas"); // a fresh canvas: the previous face may hold a WebGL context
    canvas.id = "voiceFaceCanvas";
    old.replaceWith(canvas);
    const aspect = Number(c.face_aspect) || 0;
    box.classList.toggle("fit", aspect > 0);
    $("voiceCredits").style.right = "";
    box.style.background = ""; // a face module may have painted the previous character's background here
    if (aspect > 0) {
      fitFace(box, canvas, aspect);
      fitObserver = new ResizeObserver(() => fitFace(box, canvas, aspect));
      fitObserver.observe(box);
    }
    try {
      const mod = await import(c.face);
      const base = new URL(".", new URL(c.face, location.href)).href;
      face = await mod.createFace(canvas, base);
    } catch (err) {
      box.hidden = true;
      panel.classList.remove("has-face");
      panel.insertBefore(body, panel.querySelector(".voice-foot"));
      helpers.showToast(t("The character's face could not be loaded:") + " " + (err.message || err));
    }
  }
  function renderCharacters() {
    const row = $("voiceCharacters");
    row.hidden = characters.length === 0;
    if (!characters.length) return;
    const chip = (id, label) => `<button type="button" class="voice-chip${(character?.id || "") === id ? " active" : ""}" role="radio"
      aria-checked="${(character?.id || "") === id}" data-id="${id}">${label.replace(/[&<>"]/g, "")}</button>`;
    row.innerHTML = chip("", t("Voice only")) + characters.map((c) => chip(c.id, c.name)).join("");
  }
  async function pickCharacter(id) {
    interrupt();
    character = characters.find((c) => c.id === id) || null;
    try { localStorage.setItem("lm_voice_character", character ? character.id : ""); } catch (_) {}
    renderCharacters();
    youEl.hidden = true;
    replyEl.textContent = "";
    await loadFace(character);
  }
  async function loadCharacters() {
    try {
      const res = await apiFetch("/api/characters");
      characters = res.ok ? (await res.json()).characters || [] : [];
    } catch (_) { characters = []; }
    let saved = "";
    try { saved = localStorage.getItem("lm_voice_character") || ""; } catch (_) {}
    character = characters.find((c) => c.id === saved) || null;
    renderCharacters();
    await loadFace(character);
  }
  $("voiceCharacters").addEventListener("click", (e) => {
    const b = e.target.closest(".voice-chip");
    if (b) pickCharacter(b.dataset.id);
  });

  // -- open / close ---------------------------------------------------------------------------------
  let releaseFocus = null;
  function open() {
    if (panel.classList.contains("open")) return;
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      helpers.showToast(t("This browser does not let the page use the microphone. Open LocalMesh over HTTPS in Chrome or Samsung Internet (not inside another app)."));
      return;
    }
    $("voiceTitle").textContent = t("Voice conversation");
    $("voiceCloseBtn").title = t("Close");
    $("voiceCloseBtn").setAttribute("aria-label", t("Close"));
    talkBtn.setAttribute("aria-label", t("Talk"));
    panel.setAttribute("aria-label", t("Voice conversation"));
    $("voiceHint").textContent = t("Hold while you talk, or tap once to start and once more to send.");
    $("voiceHandsFreeLabel").textContent = t("Hands-free: talk without pressing");
    let pref = "0";
    try { pref = localStorage.getItem("lm_voice_handsfree") || "0"; } catch (_) {}
    $("voiceHandsFree").checked = pref === "1";
    youEl.hidden = true;
    replyEl.textContent = "";
    setState("idle");
    renderDebug();
    panel.classList.add("open");
    navigator.wakeLock?.request("screen").then((l) => { wakeLock = l; }).catch(() => {});
    // a dialog: Tab stays inside, and the focus goes back to what opened it
    releaseFocus = trapFocus(panel, { initial: talkBtn });
    if ($("voiceHandsFree").checked) hfStart();
    loadCharacters();
  }
  function close() {
    if (!panel.classList.contains("open")) return;
    if (recorder && recorder.state === "recording") { recorder.onstop = null; recorder.stop(); recorder = null; }
    hfStop();
    interrupt();
    faceCall("destroy");
    face = null;
    if (stream) { stream.getTracks().forEach((tr) => tr.stop()); stream = null; }
    wakeLock?.release?.().catch(() => {});
    wakeLock = null;
    panel.classList.remove("open");
    if (releaseFocus) { releaseFocus(); releaseFocus = null; }
  }
  $("voiceCloseBtn").addEventListener("click", close);
  panel.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); } });
  document.getElementById("voiceModeBtn")?.addEventListener("click", open);
  return { open, close, isOpen: () => panel.classList.contains("open") };
}
