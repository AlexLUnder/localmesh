// Voice mode: talk to the current chat and hear the answer sentence by sentence while it is being written.
// The server does the work (POST /api/voice/turn: transcription, the chat model, the voice); this module records
// the microphone, plays the sentences in order and shows them as subtitles. A turn is an ordinary chat turn.
import { apiFetch } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";

const HOLD_MS = 350; // a press shorter than this is a tap: recording stays on until the next tap
const MIN_AUDIO_MS = 350;

/** helpers: { showToast, sessionId(), guardRunActive(), onTurnDone(compaction) } */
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
      <button id="voiceCloseBtn" class="btn-ghost btn-icon" type="button">${icon("x", 16)}</button>
    </header>
    <div class="voice-body" aria-live="polite">
      <p id="voiceYou" class="voice-you" hidden></p>
      <p id="voiceReply" class="voice-reply"></p>
    </div>
    <footer class="voice-foot">
      <div id="voiceStatus" class="voice-status"></div>
      <button id="voiceTalkBtn" class="voice-talk" type="button">${icon("mic", 30)}</button>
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
    $("voiceStatus").textContent = statusText || t(STATUS[next]);
    talkBtn.innerHTML = icon(next === "recording" ? "stop" : next === "sending" || next === "thinking" ? "loader" : "mic", 30);
    talkBtn.setAttribute("aria-pressed", String(next === "recording"));
  }

  // -- playback: sentences in order, one after the other --------------------------------------------
  function audioCtx() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  }
  function stopPlayback() {
    for (const src of playing) { try { src.onended = null; src.stop(); } catch (_) {} }
    playing = new Set();
    playHead = 0;
    chain = Promise.resolve();
  }
  function maybeIdle(myTurn) {
    if (turn === myTurn && myTurn.done && playing.size === 0 && myTurn.pending === 0) {
      turn = null;
      setState("idle");
    }
  }
  function enqueue(b64, myTurn, span) {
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
        if (span) setTimeout(() => { if (turn === myTurn) span.classList.add("said"); }, Math.max(0, (at - ctx.currentTime) * 1000));
        src.onended = () => { playing.delete(src); maybeIdle(myTurn); };
        src.start(at);
      } catch (_) { /* a sentence that cannot be decoded is skipped; its text is on screen */ }
    }).finally(() => { myTurn.pending -= 1; maybeIdle(myTurn); });
  }

  // -- one spoken turn ------------------------------------------------------------------------------
  function interrupt() {
    if (turn) { turn.ac.abort(); turn = null; }
    stopPlayback();
  }
  async function sendTurn(form) {
    const myTurn = { ac: new AbortController(), done: false, pending: 0 };
    turn = myTurn;
    setState("sending");
    try {
      const res = await apiFetch("/api/voice/turn", { method: "POST", body: form, signal: myTurn.ac.signal });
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
        setState("idle");
        helpers.showToast(t("Voice turn failed:") + " " + (err.message || err));
      }
      return;
    }
    myTurn.done = true;
    maybeIdle(myTurn);
  }
  function handle(ev, myTurn) {
    if (ev.type === "transcript") {
      youEl.textContent = ev.text;
      youEl.hidden = false;
      replyEl.textContent = "";
      setState("thinking");
    } else if (ev.type === "filler") {
      enqueue(ev.audio, myTurn, null);
    } else if (ev.type === "sentence") {
      const span = document.createElement("span");
      span.textContent = ev.text + " ";
      if (!ev.audio) span.classList.add("said");
      replyEl.appendChild(span);
      replyEl.scrollIntoView({ block: "end" });
      if (ev.audio) enqueue(ev.audio, myTurn, span);
    } else if (ev.type === "done") {
      if (ev.voice_failed) helpers.showToast(t("The voice is not available: the answer is shown as text."));
      helpers.onTurnDone(ev.compaction);
    } else if (ev.type === "error") {
      turn = null;
      stopPlayback();
      if (ev.code === "no_speech") setState("idle", t("I did not hear anything. Try again."));
      else { setState("idle"); helpers.showToast(t("Voice turn failed:") + " " + (ev.detail || "")); }
    } else if (ev.type === "cancelled") {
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
      const type = recorder.mimeType || "audio/webm";
      const blob = new Blob(chunks, { type });
      recorder = null;
      if (ms < MIN_AUDIO_MS || !blob.size) { setState("idle"); return; }
      const form = new FormData();
      form.append("file", blob, type.includes("mp4") ? "voice.m4a" : type.includes("ogg") ? "voice.ogg" : "voice.webm");
      form.append("lang", (currentLang() || "en").slice(0, 2));
      form.append("session_id", helpers.sessionId());
      sendTurn(form);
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

  // -- open / close ---------------------------------------------------------------------------------
  function open() {
    if (panel.classList.contains("open")) return;
    $("voiceTitle").textContent = t("Voice conversation");
    $("voiceCloseBtn").title = t("Close");
    $("voiceCloseBtn").setAttribute("aria-label", t("Close"));
    talkBtn.setAttribute("aria-label", t("Talk"));
    panel.setAttribute("aria-label", t("Voice conversation"));
    $("voiceHint").textContent = t("Hold while you talk, or tap once to start and once more to send.");
    youEl.hidden = true;
    replyEl.textContent = "";
    setState("idle");
    panel.classList.add("open");
    navigator.wakeLock?.request("screen").then((l) => { wakeLock = l; }).catch(() => {});
    setTimeout(() => talkBtn.focus(), 0);
  }
  function close() {
    if (!panel.classList.contains("open")) return;
    if (recorder && recorder.state === "recording") { recorder.onstop = null; recorder.stop(); recorder = null; }
    interrupt();
    if (stream) { stream.getTracks().forEach((tr) => tr.stop()); stream = null; }
    wakeLock?.release?.().catch(() => {});
    wakeLock = null;
    panel.classList.remove("open");
  }
  $("voiceCloseBtn").addEventListener("click", close);
  panel.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); } });
  document.getElementById("voiceModeBtn")?.addEventListener("click", open);
  return { open, close, isOpen: () => panel.classList.contains("open") };
}
