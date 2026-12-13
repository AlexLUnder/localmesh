// Printable parts, videos, music and spoken replies started from the chat, split out of app.js; app.js binds the page
// helpers they use.
import { apiFetch, errorMessage, newIdempotencyKey, submitJob } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { icon } from "/assets/icons.js";

let app = {};
/** { media, showToast, sessionId(), chatJobBody(fields), scrollFeedToBottom, setEmptyState } from app.js. */
export function bindMediaJobs(helpers) {
  app = helpers;
}
const feedInner = document.getElementById("feedInner");

// -- Printable parts (/api/cad/jobs): OpenSCAD written by the model, rendered and checked on the server --
function parseStl(buf) {
  const dv = new DataView(buf);
  const tris = [];
  if (buf.byteLength >= 84) {
    const n = dv.getUint32(80, true);
    if (84 + n * 50 === buf.byteLength) {
      for (let i = 0; i < n; i++) {
        const o = 84 + i * 50 + 12;
        const t = [];
        for (let k = 0; k < 9; k++) t.push(dv.getFloat32(o + k * 4, true));
        tris.push(t);
      }
      return tris;
    }
  }
  const text = new TextDecoder().decode(buf);
  const v = [...text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)].map((m) => [+m[1], +m[2], +m[3]]);
  for (let i = 0; i + 2 < v.length; i += 3) tris.push([...v[i], ...v[i + 1], ...v[i + 2]]);
  return tris;
}

/** A dependency-free 3D preview: flat-shaded triangles on a 2D canvas, drag to rotate, works offline. */
function mountPartViewer(canvas, tris) {
  const ctx = canvas.getContext("2d");
  let min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  tris.forEach((t) => { for (let k = 0; k < 9; k++) { const a = k % 3; min[a] = Math.min(min[a], t[k]); max[a] = Math.max(max[a], t[k]); } });
  const c = [0, 1, 2].map((a) => (min[a] + max[a]) / 2);
  const radius = Math.max(1e-6, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2);
  let yaw = -0.7, pitch = 0.55, dragging = null;
  const css = getComputedStyle(document.documentElement);
  const accent = (css.getPropertyValue("--accent") || "#10b981").trim();
  const base = (() => { const m = accent.match(/^#([0-9a-f]{6})$/i); const n = m ? parseInt(m[1], 16) : 0x10b981; return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; })();
  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = (Math.min(w, h) * 0.42) / radius;
    const proj = (x, y, z) => {
      x -= c[0]; y -= c[1]; z -= c[2];
      const x1 = x * cy - y * sy, y1 = x * sy + y * cy;   // turn around the vertical (Z) axis
      const y2 = y1 * cp - z * sp, z2 = y1 * sp + z * cp; // tilt
      return [w / 2 + x1 * scale, h / 2 - z2 * scale, y2];
    };
    const faces = [];
    for (const t of tris) {
      const a = proj(t[0], t[1], t[2]), b = proj(t[3], t[4], t[5]), d = proj(t[6], t[7], t[8]);
      const ux = b[0] - a[0], uy = b[1] - a[1], vx = d[0] - a[0], vy = d[1] - a[1];
      const cross = ux * vy - uy * vx;
      if (cross >= 0) continue; // back face
      // light from the viewer and above: use the 3D normal's facing in view space
      const e1 = [t[3] - t[0], t[4] - t[1], t[5] - t[2]], e2 = [t[6] - t[0], t[7] - t[1], t[8] - t[2]];
      let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      const len = Math.hypot(...n) || 1; n = n.map((x) => x / len);
      const nx1 = n[0] * cy - n[1] * sy, ny1 = n[0] * sy + n[1] * cy;
      const nview = -(ny1 * cp - n[2] * sp), nup = ny1 * sp + n[2] * cp;
      const light = Math.max(0.25, Math.min(1, 0.55 * Math.abs(nview) + 0.35 * Math.max(0, nup) + 0.15 * Math.abs(nx1) + 0.1));
      faces.push([(a[2] + b[2] + d[2]) / 3, a, b, d, light]);
    }
    faces.sort((p, q) => q[0] - p[0]);
    for (const [, a, b, d, l] of faces) {
      const col = `rgb(${Math.round(base[0] * l)},${Math.round(base[1] * l)},${Math.round(base[2] * l)})`;
      ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 0.6;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(d[0], d[1]); ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }
  canvas.addEventListener("pointerdown", (e) => { dragging = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    yaw += (e.clientX - dragging[0]) * 0.01;
    pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - dragging[1]) * 0.01));
    dragging = [e.clientX, e.clientY];
    requestAnimationFrame(draw);
  });
  canvas.addEventListener("pointerup", () => { dragging = null; });
  canvas.addEventListener("pointercancel", () => { dragging = null; });
  new ResizeObserver(() => draw()).observe(canvas);
  draw();
}

async function cadFile(jobId, name) {
  const res = await apiFetch(`/api/cad/jobs/${jobId}/files/${name}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res;
}

/** Stop on a chat media card: "Stop requested…" until the job's own end confirms it; a refusal (or no confirmation
 * in time) is shown with its reason and the button comes back. Never an optimistic "stopped". */
function stopButton(kind, getId, onRequested) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-act-btn cad-stop-btn";
  btn.textContent = t("Stop");
  btn.addEventListener("click", async () => {
    const id = getId();
    if (!id) { app.showToast(t("The job is still starting: try Stop again in a moment.")); return; }
    btn.disabled = true;
    btn.textContent = t("Stop requested…"); // said at once; corrected below if the server refuses
    try {
      const res = await apiFetch(`/api/jobs/${kind}/${encodeURIComponent(id)}/cancel`, { method: "POST" });
      if (res.status === 409) return; // it finished meanwhile: the card shows its result
      if (!res.ok) throw new Error(await errorMessage(res));
      const out = await res.json();
      if (out.stop?.state === "stop_failed") throw new Error(t(out.stop.reason || "Stop failed"));
      if (onRequested) onRequested();
    } catch (err) {
      btn.disabled = false;
      btn.textContent = t("Stop");
      app.showToast(t("Could not stop the job:") + " " + (err.message || err));
    }
  });
  return btn;
}

/** The stop state of a polled job, for the card's ribbon (and the button back when the stop failed). */
function stopNote(job, btn) {
  const st = job?.stop?.state;
  if (st === "stop_failed") {
    btn.disabled = false;
    btn.textContent = t("Stop");
    return ` · ${t("Stop failed:")} ${t(job.stop.reason || "")}`;
  }
  return st === "stop_requested" ? ` · ${t("Stop requested…")}` : "";
}

/** Where a job is made when that is not this node (#151): " · On gpu-node". */
function nodeNote(job) {
  return job?.forwarded?.peer ? ` · ${t("On")} ${job.forwarded.peer}` : "";
}

/** "There, else here" fell back to this node: the card says so (the server's own words). */
function routeNotice(answer, job) {
  if (!job?.localmesh_route_notice) return;
  const note = document.createElement("div");
  note.className = "step-notice";
  note.textContent = t(job.localmesh_route_notice);
  answer.prepend(note);
}

/** A bound of an estimate as the server rounded it: "45 s", "2 min" (whole minutes from 1 min up). */
function estimateBound(s) {
  return s >= 60 && s % 60 === 0 ? { n: s / 60, unit: "min" } : { n: s, unit: "s" };
}

/** "2–3 min", "40–55 s", "50 s – 2 min": the interval of an estimate (D12) in the units it was rounded to (a
 * number never wraps away from its unit on a narrow screen). */
export function estimateRange(e) {
  const lo = estimateBound(e.low_s), hi = estimateBound(e.high_s);
  const nb = "\u00a0", dash = "\u2060–\u2060"; // no break inside "2–3 min"
  if (e.low_s === e.high_s) return `${hi.n}${nb}${hi.unit}`;
  return lo.unit === hi.unit ? `${lo.n}${dash}${hi.n}${nb}${hi.unit}` : `${lo.n}${nb}${lo.unit} – ${hi.n}${nb}${hi.unit}`;
}

/** " · Usually 2–3 min" while a job is queued or running and this node has timed at least 5 comparable jobs (the
 * server sends no estimate otherwise: never a made-up number). Words, not a colour: read by screen readers too. */
function estimateNote(job) {
  const e = job?.estimate;
  if (!e || !Number.isFinite(e.low_s) || !Number.isFinite(e.high_s)) return "";
  return ` · ${t("Usually")} ${estimateRange(e)}`;
}

/** What a job waits for in the GPU queue, from the server's timed phases (#147). */
function queueNote(job, mins) {
  if (String(job.phase_detail || "").startsWith("GPU lent to")) {
    return t(job.phase_detail) + (mins != null ? ` · ${mins} min` : ""); // lent to another app (#197)
  }
  return `${t("Waiting for the GPU")}${job.phase_detail ? ": " + t(job.phase_detail) : ""}` + (mins != null ? ` · ${mins} min` : "");
}

export async function sendCadPrompt(text) {
  app.setEmptyState("none");
  const userEl = document.createElement("div");
  userEl.className = "msg user";
  userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div class="user-text">${icon("layout", 13)} ${escapeHtml(text)}</div>`;
  feedInner.appendChild(userEl);
  const botEl = document.createElement("div");
  botEl.className = "msg";
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div>
    <div class="status-ribbon"><div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text">${escapeHtml(t("Designing the part…"))}</span></div><div class="shimmer-bar"></div></div>
    <div class="answer"></div>`;
  feedInner.appendChild(botEl);
  app.scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const ribbonText = botEl.querySelector(".ribbon-text");
  const answer = botEl.querySelector(".answer");
  try {
    const key = newIdempotencyKey(); // one key for this request: a resend (or a reconnect) never makes a second part
    const body = app.chatJobBody({ prompt: text }); // the same body for a resend after the install
    let res = await submitJob("/api/cad/jobs", body, key);
    if (res.status === 400) {
      const detail = (await res.json()).detail || "";
      if (/not installed/i.test(detail)) {
        ribbonText.textContent = t("Installing OpenSCAD on the server (15 MB, once)…");
        const inst = await apiFetch("/api/cad/install", { method: "POST" });
        if (!inst.ok) throw new Error(await errorMessage(inst));
        res = await submitJob("/api/cad/jobs", body, key);
      } else {
        throw new Error(detail);
      }
    }
    if (!res.ok) throw new Error(await errorMessage(res));
    let job = await res.json();
    const stopBtn = stopButton("part", () => job.id); // a part can take minutes: it can be stopped
    botEl.querySelector(".ribbon-row").appendChild(stopBtn);
    const labels = { think: "Writing the OpenSCAD file", problem: "Fixing what OpenSCAD reported", render: "Checking the size", wait: "Waiting for the GPU" };
    while (job.status === "pending" || job.status === "running") {
      await new Promise((r) => setTimeout(r, 1200));
      const r = await apiFetch(`/api/cad/jobs/${job.id}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      job = await r.json();
      const last = job.events[job.events.length - 1];
      if (last) ribbonText.textContent = t(labels[last.kind] || "Designing the part…") + ` · ${t("round")} ${last.round || ""} · ${Math.round(job.elapsed_s)} s` + estimateNote(job) + stopNote(job, stopBtn);
      else if (job.forwarded) ribbonText.textContent = t("Designing the part…") + ` · ${Math.round(job.elapsed_s)} s` + estimateNote(job) + nodeNote(job) + stopNote(job, stopBtn);
    }
    const partNotice = job.localmesh_route_notice;
    if (job.status === "cancelled") throw new Error(t("Stopped"));
    if (job.status !== "done") throw new Error(job.error || job.status);
    const rep = job.report || {};
    const [x, y, z] = rep.size_mm || [0, 0, 0];
    answer.innerHTML = `<canvas class="part-view" aria-label="${escapeHtml(t("3D preview: drag to rotate"))}"></canvas>
      <div class="part-meta">${x} × ${y} × ${z} mm · ${rep.volume_cm3} cm³ · ≤ ${rep.solid_pla_g} g PLA ·
        ${rep.watertight ? escapeHtml(t("closed solid")) : escapeHtml(t("NOT closed"))} · ${rep.fits_bed ? escapeHtml(t("fits a 220 mm bed")) : escapeHtml(t("larger than a 220 mm bed"))}</div>
      ${job.summary ? `<div class="part-summary">${escapeHtml(job.summary)}</div>` : ""}
      <div class="part-actions">
        <button class="btn-ghost" data-f="part.stl" type="button">${icon("download", 13)} STL</button>
        <button class="btn-ghost" data-f="part.3mf" type="button">${icon("download", 13)} 3MF</button>
        <button class="btn-ghost" data-f="part.scad" type="button">${icon("code", 13)} OpenSCAD</button>
      </div>
      <details class="part-code"><summary>${escapeHtml(t("Show the code"))}</summary><pre><code>${escapeHtml(job.code || "")}</code></pre></details>`;
    answer.querySelectorAll(".part-actions button").forEach((btn) => btn.addEventListener("click", async () => {
      try {
        const blob = await (await cadFile(job.id, btn.dataset.f)).blob();
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = (text.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40).replace(/^-|-$/g, "") || "part") + "." + btn.dataset.f.split(".")[1];
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      } catch (err) { app.showToast(t("Download failed:") + " " + (err.message || err)); }
    }));
    routeNotice(answer, { localmesh_route_notice: partNotice });
    const stl = await (await cadFile(job.id, "part.stl")).arrayBuffer();
    mountPartViewer(answer.querySelector(".part-view"), parseStl(stl));
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Part not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    app.scrollFeedToBottom(true);
  }
}

/** A short clip from the server's video worker (Wan 2.2). Minutes, not seconds: progress is shown live. */
export async function sendVideoPrompt(text, fields = {}) {
  app.setEmptyState("none");
  const userEl = document.createElement("div");
  userEl.className = "msg user";
  userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div class="user-text">${icon("zap", 13)} ${escapeHtml(text)}</div>`;
  feedInner.appendChild(userEl);
  const botEl = document.createElement("div");
  botEl.className = "msg";
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div>
    <div class="status-ribbon"><div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text">${escapeHtml(t("Video queued…"))}</span></div><div class="shimmer-bar"></div></div>
    <div class="answer"></div>`;
  feedInner.appendChild(botEl);
  app.scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const ribbonText = botEl.querySelector(".ribbon-text");
  const answer = botEl.querySelector(".answer");
  const t0 = performance.now();
  let job = null;
  const stopBtn = stopButton("video", () => job?.id, () => { ribbonText.textContent += ` · ${t("Stop requested…")}`; });
  botEl.querySelector(".ribbon-row").appendChild(stopBtn);
  try {
    const res = await submitJob("/v1/videos", app.chatJobBody({ seconds: "5", ...fields, prompt: text }));
    if (!res.ok) { let m = `HTTP ${res.status}`; try { m = (await res.json()).error?.message || m; } catch (_) {} throw new Error(m); }
    job = await res.json();
    const videoNotice = job.localmesh_route_notice;
    while (job.status === "queued" || job.status === "in_progress") {
      await new Promise((r) => setTimeout(r, 3000));
      const r = await apiFetch(`/v1/videos/${job.id}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      job = await r.json();
      const mins = Math.floor((performance.now() - t0) / 60000);
      ribbonText.textContent = job.phase === "queue" ? queueNote(job, mins)
        : job.status === "queued" ? t("Video queued…")
        : job.progress > 0 ? `${t("Rendering the video")} · ${job.progress}% · ${mins} min`
        : `${t("Preparing the GPU and loading the video model (a few minutes)…")} · ${mins} min`;
      ribbonText.textContent += estimateNote(job) + nodeNote(job) + stopNote(job, stopBtn);
    }
    if (job.status === "cancelled") throw new Error(t("Stopped"));
    if (job.status !== "completed") throw new Error(job.error?.message || job.status);
    const blob = await (await apiFetch(`/v1/videos/${job.id}/content`)).blob();
    const url = URL.createObjectURL(blob);
    const secs = Math.round((performance.now() - t0) / 1000);
    answer.innerHTML = `<video class="gen-image" controls playsinline loop src="${url}"></video>
      <div class="gen-image-meta">${escapeHtml(job.size)} · ${job.seconds} s · ${t("ready in")} ${Math.floor(secs / 60)} min ${secs % 60} s · <a href="${url}" download="localmesh-video.mp4">${escapeHtml(t("Download"))}</a></div>`;
    routeNotice(answer, { localmesh_route_notice: videoNotice });
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Video not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    app.scrollFeedToBottom(true);
  }
}

/** What a music job is doing, for its status line. */
export function musicStatus(job, secs) {
  return (job.phase === "queue" ? queueNote(job)
    : job.status === "writing" ? t("Writing the lyrics…")
    : job.status === "queued" ? t("Preparing the GPU and loading the music model…")
    : t("Composing the music…")) + ` · ${secs} s` + estimateNote(job) + nodeNote(job);
}

/** Poll a music job until it ends; `onTick(job)` after each answer. */
export async function pollMusic(job, onTick) {
  while (["queued", "writing", "in_progress"].includes(job.status)) {
    await new Promise((r) => setTimeout(r, 2000));
    const r = await apiFetch(`/api/music/${job.id}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    job = await r.json();
    onTick?.(job);
  }
  return job;
}

/** A playable URL of a finished song (fetched with the token when there is one). */
export async function songUrl(job) {
  const blob = await (await apiFetch(`/api/music/${job.id}/content`)).blob();
  return URL.createObjectURL(blob);
}

/** A song or an instrumental from the server's music worker (ACE-Step): the chat model writes the lyrics, the GPU
 * composes it in about a minute (plus the switch of the GPU). The lyrics come with it. `opts.start` sends another
 * request than the prompt (the lyrics editor, Same settings again, another style); `opts.showUser` false when the
 * request is already in the feed. */
export async function sendMusicPrompt(text, opts = {}) {
  app.setEmptyState("none");
  if (opts.showUser !== false) {
    const userEl = document.createElement("div");
    userEl.className = "msg user";
    userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div class="user-text">${icon("music", 13)} ${escapeHtml(text)}</div>`;
    feedInner.appendChild(userEl);
  }
  const botEl = document.createElement("div");
  botEl.className = "msg";
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div>
    <div class="status-ribbon"><div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text">${escapeHtml(opts.label || t("Writing the lyrics…"))}</span></div><div class="shimmer-bar"></div></div>
    <div class="answer"></div>`;
  feedInner.appendChild(botEl);
  app.scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const ribbonText = botEl.querySelector(".ribbon-text");
  const answer = botEl.querySelector(".answer");
  const t0 = performance.now();
  let job = null;
  const stopBtn = stopButton("music", () => job?.id);
  botEl.querySelector(".ribbon-row").appendChild(stopBtn);
  try {
    const res = await (opts.start ? opts.start() : submitJob("/api/music", app.chatJobBody({ prompt: text })));
    if (!res.ok) throw new Error(await errorMessage(res));
    job = await res.json();
    const musicNotice = job.localmesh_route_notice;
    job = await pollMusic(job, (j) => {
      job = j;
      ribbonText.textContent = musicStatus(j, Math.round((performance.now() - t0) / 1000)) + stopNote(j, stopBtn);
    });
    if (job.status === "cancelled") throw new Error(t("Stopped"));
    if (job.status !== "completed") throw new Error(job.error?.message || job.status);
    const url = await songUrl(job);
    const secs = Math.round((performance.now() - t0) / 1000);
    const ext = (job.file || "song.mp3").split(".").pop();
    const fname = ((job.title || "localmesh-song").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "song") + "." + ext;
    const instrumental = !job.lyrics || job.lyrics === "[Instrumental]";
    answer.innerHTML = `<div class="song-title"></div>
      <audio class="gen-audio" controls src="${url}"></audio>
      <div class="gen-image-meta">${Math.round(job.duration || 0)} s · ${escapeHtml(instrumental ? t("Instrumental") : (job.language || "").toUpperCase())} · ${t("ready in")} ${Math.floor(secs / 60)} min ${secs % 60} s · <a href="${url}" download="${escapeHtml(fname)}">${escapeHtml(t("Download"))}</a></div>
      ${instrumental ? "" : `<details class="song-lyrics"><summary>${escapeHtml(t("Lyrics"))}</summary><pre></pre></details>`}`;
    answer.querySelector(".song-title").textContent = job.title || "";
    if (job.notice) {
      // e.g. the lyrics could not be written: the person asked for a song and gets an instrumental, said plainly
      const note = document.createElement("div");
      note.className = "step-notice";
      note.textContent = t(job.notice);
      answer.prepend(note);
    }
    if (!instrumental) answer.querySelector(".song-lyrics pre").textContent = job.lyrics;
    app.decorateSong?.(answer, job, { context: "chat" });
    routeNotice(answer, { localmesh_route_notice: musicNotice });
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Music not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    app.scrollFeedToBottom(true);
  }
}

let currentAudio = null;
/** Read text aloud with the server's voice (Speaches). Returns false when the server has none. */
export async function speakOnServer(text, btn, idleHtml, playingHtml) {
  if (!app.media.tts) return false;
  if (currentAudio) {
    currentAudio.pause();
    const was = currentAudio;
    currentAudio = null;
    if (was._btn === btn) { btn.innerHTML = idleHtml; return true; }
  }
  btn.innerHTML = playingHtml;
  try {
    const res = await apiFetch("/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // WAV + the language: a local Piper voice answers when there is one (much faster); else the speech server
      body: JSON.stringify({ input: text.slice(0, 4000), response_format: "wav", language: (currentLang() || "en").slice(0, 2) }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const url = URL.createObjectURL(await res.blob());
    const audio = new Audio(url);
    audio._btn = btn;
    currentAudio = audio;
    const done = () => { btn.innerHTML = idleHtml; URL.revokeObjectURL(url); if (currentAudio === audio) currentAudio = null; };
    audio.onended = done;
    audio.onerror = done;
    await audio.play();
  } catch (err) {
    btn.innerHTML = idleHtml;
    app.showToast(t("Could not read aloud:") + " " + (err.message || err));
  }
  return true;
}

