// Hands-free voice: one utterance's audio on its way to the node, and the measurements of each turn (#157).
//
// LiveUtterance owns the audio it has not sent yet, so its end always sends the last piece first: the end of a turn
// once cleared the utterance before its last buffer went out, and the last syllables were lost. Every chunk has a
// sequence number: the server puts late chunks in their place and keeps a retried chunk once, so a chunk that
// fails is tried again with a growing wait, and one that is really lost is counted and reported, never silent.
//
// VoiceMeter keeps the timings of each turn from the end of speech (to the transcript, the first token, the first
// sentence and the first one heard), the barge-ins, true and false, and the retried or lost chunks, for the
// ?debug=voice view and for /api/voice/stats. Only numbers: never what was said.

const CHUNK_FRAMES = 10; // ~200 ms of 20 ms frames
const BACKOFF_MS = [250, 600, 1200];

const sleepMs = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export class LiveUtterance {
  // send(path, body): a POST to the node, gives the fetch response; begin(): starts the utterance on the node and
  // gives its id; backoffMs: the waits before each retry (as many retries as waits); onLost(seq, why): a chunk
  // given up on.
  constructor({ send, begin, sleep = sleepMs, backoffMs = BACKOFF_MS, chunkFrames = CHUNK_FRAMES, onLost = null }) {
    Object.assign(this, { send, sleep, backoffMs, chunkFrames, onLost });
    this.id = null;
    this.beginError = null;
    this.frames = [];
    this.seq = 0; // the next chunk's number = how many chunks were sent
    this.acked = 0;
    this.retried = 0;
    this.lost = [];
    this.started = typeof performance !== "undefined" ? performance.now() : Date.now();
    this.chain = Promise.resolve().then(begin).then((id) => { this.id = id; }, (err) => { this.beginError = err; });
  }

  /** One 20 ms frame (Int16Array); a chunk goes out every ~200 ms. */
  push(frame) {
    this.frames.push(frame);
    if (this.frames.length >= this.chunkFrames) this.flush();
  }

  /** Send what is buffered now, as the next chunk. */
  flush() {
    if (!this.frames.length) return;
    const frames = this.frames.splice(0);
    const pcm = new Int16Array(frames.reduce((n, f) => n + f.length, 0));
    let o = 0;
    for (const f of frames) { pcm.set(f, o); o += f.length; }
    const seq = this.seq++;
    this.chain = this.chain.then(() => this.sendChunk(seq, pcm.buffer));
  }

  /** A short pause: what was said so far goes out, and the node may start transcribing it. */
  pause() {
    this.flush();
    this.chain = this.chain.then(() => this.id && this.send(`/api/voice/live/${this.id}/pause`, "")).catch(() => {});
  }

  /** The end of the utterance: the last buffered audio is sent, and every chunk acknowledged or given up, before
   * this resolves. What it gives goes in the end request, so the node knows what to wait for. */
  async end() {
    this.flush();
    await this.chain;
    return { id: this.id, chunks: this.seq, lost: [...this.lost], retried: this.retried, error: this.beginError };
  }

  async sendChunk(seq, body) {
    if (!this.id) return; // the utterance never started: that failure is already said, not each chunk
    for (let attempt = 0; ; attempt++) {
      let res = null;
      let why = "";
      try {
        res = await this.send(`/api/voice/live/${this.id}/audio?seq=${seq}`, body);
        if (res.ok) { this.acked++; return; }
        why = `HTTP ${res.status}`;
      } catch (err) {
        why = String(err?.message || err);
      }
      // a network error or a busy server may pass; a refused chunk (unknown utterance, too long) will not
      const retryable = !res || res.status >= 500 || res.status === 408 || res.status === 429;
      if (!retryable || attempt >= this.backoffMs.length) { this.lose(seq, why); return; }
      this.retried++;
      await this.sleep(this.backoffMs[attempt]);
    }
  }

  lose(seq, why) {
    this.lost.push(seq);
    console.warn(`voice: audio chunk ${seq} lost (${why})`);
    try { this.onLost?.(seq, why); } catch (_) {}
  }
}

function percentile(values, q) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}

/** The measurements of the turns of this visit (kept on the page, the node keeps its own in /api/voice/stats). */
export class VoiceMeter {
  constructor({ now = () => performance.now(), keep = 50 } = {}) {
    this.now = now;
    this.keep = keep;
    this.turns = [];
    this.current = null;
    this.listeners = new Set();
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  changed() { for (const fn of this.listeners) { try { fn(this); } catch (_) {} } }

  /** Speech detected. `bargeIn`: it started while the answer was being prepared or played. */
  start(bargeIn) {
    const turn = { bargeIn: Boolean(bargeIn), speechEnd: null, endSent: null, heard: null, firstSentence: null,
      firstAudible: null, server: null, outcome: null, retried: 0, lost: 0, chunks: 0, id: null, reported: false };
    this.current = turn;
    return turn;
  }

  /** The end of speech: `silentMs` of silence were needed to be sure, so the speech ended that long ago. */
  speechEnded(turn, silentMs = 0) { turn.speechEnd = this.now() - silentMs; }

  /** The utterance went to the node (after its last chunk). */
  sent(turn, { id, chunks, retried, lost }) {
    Object.assign(turn, { id, chunks, retried, lost: lost.length, endSent: this.now() });
  }

  heard(turn) { if (turn.heard === null) turn.heard = this.now(); }
  sentence(turn) { if (turn.firstSentence === null) turn.firstSentence = this.now(); }
  /** The first sentence of the answer (not a "let me think") starts to be heard at `at` (performance time). */
  audible(turn, at) { if (turn.firstAudible === null) turn.firstAudible = at; }

  /** The turn ended: `outcome` answered | no_speech | error | cancelled | too_short; `server`: the done row's numbers. */
  finish(turn, outcome, server = null) {
    if (turn.outcome) return;
    turn.outcome = outcome;
    if (server) turn.server = server;
    if (outcome === "no_speech" || outcome === "too_short") turn.falseBargeIn = turn.bargeIn;
    else turn.falseBargeIn = false;
    if (this.turns[this.turns.length - 1] !== turn) this.turns.push(turn);
    if (this.turns.length > this.keep) this.turns.shift();
    if (this.current === turn) this.current = null;
    this.changed();
  }

  /** The numbers of a turn, from the end of speech. */
  numbers(turn) {
    const from = (t) => (t === null || turn.speechEnd === null ? null : Math.max(0, Math.round(t - turn.speechEnd)));
    const upload = from(turn.endSent);
    const token = turn.server?.first_token_ms;
    return {
      upload_ms: upload,
      heard_ms: from(turn.heard),
      first_token_ms: upload !== null && typeof token === "number" ? upload + token : null,
      first_sentence_ms: from(turn.firstSentence),
      first_audible_ms: from(turn.firstAudible),
    };
  }

  /** What goes to the node's stats for this turn: numbers and flags only. */
  report(turn) {
    const n = this.numbers(turn);
    const out = { turn: turn.id, chunks_retried: turn.retried, chunks_lost: turn.lost, barge_in: turn.bargeIn,
      false_barge_in: Boolean(turn.falseBargeIn) };
    for (const k of ["upload_ms", "heard_ms", "first_audible_ms"]) if (n[k] !== null) out[k] = n[k];
    if (turn.outcome === "too_short") out.outcome = "too_short";
    return out;
  }

  summary() {
    const answered = this.turns.filter((t) => t.outcome === "answered");
    const audible = answered.map((t) => this.numbers(t).first_audible_ms).filter((v) => v !== null);
    return {
      turns: this.turns.length,
      median: percentile(audible, 0.5),
      p95: percentile(audible, 0.95),
      samples: audible.length,
      bargeIns: this.turns.filter((t) => t.bargeIn && !t.falseBargeIn).length,
      falseBargeIns: this.turns.filter((t) => t.falseBargeIn).length,
      retried: this.turns.reduce((n, t) => n + t.retried, 0),
      lost: this.turns.reduce((n, t) => n + t.lost, 0),
    };
  }
}
