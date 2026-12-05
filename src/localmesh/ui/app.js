import { apiFetch, errorMessage, getToken } from "/assets/api.js";
import { SUPPORTED_LANGS, currentLang, setLang, startI18n, t } from "/assets/i18n.js";
import { createOnboarding } from "/assets/onboarding.js";
import { ARTIFACT_ICONS, CanvasController, copyText, escapeHtml, renderMarkdown } from "/assets/canvas.js";
import { hydrateIcons, icon } from "/assets/icons.js";
import { ONDEVICE_MODELS, OnDeviceEngine } from "/assets/ondevice.js";
import { renderMeshTopology, renderRadialGauge, renderSparkline } from "/assets/visuals.js";
import { initHub } from "/assets/hub.js";

const ROLE_FRIENDLY = {
  router: "Selecting specialists...",
  reasoner: "Analyzing request...",
  coder: "Writing and executing code...",
  writer: "Drafting response...",
  summarizer: "Compacting context...",
  vision: "Inspecting image...",
};

const appShell = document.getElementById("appShell");
const feedInner = document.getElementById("feedInner");
const feedEl = document.getElementById("feed");
const emptyState = document.getElementById("emptyState");
const onboardingBanner = document.getElementById("onboardingBanner");
const onboardingText = document.getElementById("onboardingText");
const onboardingBtn = document.getElementById("onboardingBtn");

const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const profileSelect = document.getElementById("profileSelect");
const presetSelect = document.getElementById("presetSelect");
const useRouterModel = document.getElementById("useRouterModel");
const webSearchToggle = document.getElementById("webSearchToggle");
const onDeviceToggle = document.getElementById("onDeviceToggle");
const imageModeToggle = document.getElementById("imageModeToggle");
const imageModeLabel = document.getElementById("imageModeLabel");
const cadModeToggle = document.getElementById("cadModeToggle");
const videoModeToggle = document.getElementById("videoModeToggle");
const videoModeLabel = document.getElementById("videoModeLabel");
// brokered services on the server (GET /api/media): FLUX images and Speaches voice
const media = { images: false, speech: false };
const onDeviceLabel = document.getElementById("onDeviceLabel");
const onDeviceModelSelect = document.getElementById("onDeviceModelSelect");
const onDeviceLoadBtn = document.getElementById("onDeviceLoadBtn");
const onDeviceStatus = document.getElementById("onDeviceStatus");
const onDeviceProgText = document.getElementById("onDeviceProgText");
const onDeviceMeterWrap = document.getElementById("onDeviceMeterWrap");
const onDeviceMeterFill = document.getElementById("onDeviceMeterFill");
const onDevice = new OnDeviceEngine();
const deepThinkToggle = document.getElementById("deepThinkToggle");
const useKbToggle = document.getElementById("useKbToggle");
const fileInput = document.getElementById("fileInput");
const attachBtn = document.getElementById("attachBtn");
const micBtn = document.getElementById("micBtn");
const toolsMenuBtn = document.getElementById("toolsMenuBtn");
const toolsPopover = document.getElementById("toolsPopover");
const activeModeChips = document.getElementById("activeModeChips");
const scrollBottomBtn = document.getElementById("scrollBottomBtn");
const attachmentsEl = document.getElementById("attachments");
const compactBtn = document.getElementById("compactBtn");
const ctxPctEl = document.getElementById("ctxPct");
const composer = document.getElementById("composer");

const sessionListEl = document.getElementById("sessionList");
const sessionSearchEl = document.getElementById("sessionSearch");
const newChatBtn = document.getElementById("newChatBtn");
const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
const mobileBackdrop = document.getElementById("mobileBackdrop");

const statusPillBtn = document.getElementById("statusPillBtn");
const statusPillTitle = document.getElementById("statusPillTitle");
const statusPillSub = document.getElementById("statusPillSub");

const systemModal = document.getElementById("systemModal");
const modalCloseBtn = document.getElementById("modalCloseBtn");
const tierSelect = document.getElementById("tierSelect");
const contextPresetSelect = document.getElementById("contextPresetSelect");
const contextBudgetInfo = document.getElementById("contextBudgetInfo");
const nerdToggle = document.getElementById("nerdToggle");
const themeToggleBtn = document.getElementById("themeToggleBtn");
const unloadVramBtn = document.getElementById("unloadVramBtn");
const updateEngineBtn = document.getElementById("updateEngineBtn");
const exportChatBtn = document.getElementById("exportChatBtn");
const toastWrap = document.getElementById("toastWrap");
const uxCasualBtn = document.getElementById("uxCasualBtn");
const uxProBtn = document.getElementById("uxProBtn");
const importLocalBtn = document.getElementById("importLocalBtn");
const downloadAllBtn = document.getElementById("downloadAllBtn");
const mNavChat = document.getElementById("mNavChat");
const mNavCanvas = document.getElementById("mNavCanvas");
const mNavMesh = document.getElementById("mNavMesh");
const mNavSystem = document.getElementById("mNavSystem");

let sessionId = "sess-" + Math.random().toString(36).slice(2, 10);
// Session id of the run currently streaming (Stop must cancel THIS run even if the user navigated).
let activeRunSid = null;

function isRunActive() {
  return sendBtn.classList.contains("stop-mode");
}

function guardRunActive() {
  if (!isRunActive()) return false;
  showToast("An answer is still being generated — press Stop or wait for it to finish first.");
  return true;
}
let attachedFiles = [];
let allSessions = [];
let chatTranscript = [];
let budgetGb = 4.0;
let currentRunAbort = null;
let sseSuperseded = false;
let activeAttachSid = null;
let lastSystemData = null;
let tpsHistory = [];
let autoScrollEnabled = true;

function scrollFeedToBottom(force = false) {
  if (!feedEl) return;
  if (force) autoScrollEnabled = true;
  if (!autoScrollEnabled) return;
  requestAnimationFrame(() => {
    feedEl.scrollTop = feedEl.scrollHeight;
    if (scrollBottomBtn) scrollBottomBtn.style.display = "none";
  });
}

if (feedEl) {
  let lastScrollTop = 0;
  feedEl.addEventListener("wheel", (e) => {
    if (e.deltaY < 0) autoScrollEnabled = false;
  }, { passive: true });
  feedEl.addEventListener("scroll", () => {
    const curTop = feedEl.scrollTop;
    const dist = feedEl.scrollHeight - curTop - feedEl.clientHeight;
    if (dist < 75) {
      autoScrollEnabled = true;
    } else if (curTop < lastScrollTop - 8) {
      // Only pause auto-scroll when user actively scrolls upward
      autoScrollEnabled = false;
    }
    lastScrollTop = curTop;
    if (scrollBottomBtn) {
      scrollBottomBtn.style.display = !autoScrollEnabled && dist > 90 ? "inline-flex" : "none";
    }
  }, { passive: true });
}
if (scrollBottomBtn) {
  scrollBottomBtn.addEventListener("click", () => scrollFeedToBottom(true));
}

function setToolsPopoverOpen(open) {
  if (!toolsPopover || !toolsMenuBtn) return;
  toolsPopover.classList.toggle("open", open);
  toolsMenuBtn.classList.toggle("active", open);
  toolsMenuBtn.setAttribute("aria-expanded", open ? "true" : "false");
}
if (toolsMenuBtn && toolsPopover) {
  toolsMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    setToolsPopoverOpen(!toolsPopover.classList.contains("open"));
  });
  document.addEventListener("click", (e) => {
    if (!toolsPopover.classList.contains("open")) return;
    if (!toolsPopover.contains(e.target) && e.target !== toolsMenuBtn && !toolsMenuBtn.contains(e.target)) {
      setToolsPopoverOpen(false);
    }
  });
}

function renderActiveModeChips() {
  if (!activeModeChips) return;
  const defs = [
    { el: webSearchToggle, label: "Web" },
    { el: onDeviceToggle, label: "On-Device" },
    { el: deepThinkToggle, label: "Deep" },
    { el: useKbToggle, label: "KB" },
    { el: imageModeToggle, label: "Image" },
    { el: cadModeToggle, label: "3D print" },
    { el: videoModeToggle, label: "Video" },
  ];
  activeModeChips.innerHTML = "";
  defs.forEach(({ el, label }) => {
    if (!el || !el.checked) return;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "mode-chip";
    chip.innerHTML = `<span>${escapeHtml(label)}</span><span>×</span>`;
    chip.addEventListener("click", () => {
      el.checked = false;
      renderActiveModeChips();
    });
    activeModeChips.appendChild(chip);
  });
}
[webSearchToggle, onDeviceToggle, deepThinkToggle, useKbToggle, imageModeToggle, cadModeToggle, videoModeToggle].forEach((el) => {
  if (el) el.addEventListener("change", renderActiveModeChips);
});
// image / printable part / video are one choice at a time, and only for the next message: a later ordinary question
// must not silently become another image or part job
const ONE_SHOT_MODES = [imageModeToggle, cadModeToggle, videoModeToggle].filter(Boolean);
ONE_SHOT_MODES.forEach((el) => {
  el.addEventListener("change", () => {
    if (!el.checked) return;
    ONE_SHOT_MODES.forEach((o) => { if (o !== el) o.checked = false; });
    renderActiveModeChips();
  });
});
function consumeOneShotMode(el) {
  el.checked = false;
  renderActiveModeChips();
}

async function loadMediaStatus() {
  try {
    const res = await apiFetch("/api/media");
    if (!res.ok) return;
    const data = await res.json();
    media.images = Boolean(data.images);
    media.speech = Boolean(data.speech && data.speech.transcription);
    media.tts = Boolean(data.speech && data.speech.speech);
    if (imageModeLabel) imageModeLabel.style.display = media.images ? "" : "none";
    media.video = Boolean(data.video);
    if (videoModeLabel) videoModeLabel.style.display = media.video ? "" : "none";
    if (micBtn) micBtn.title = t(media.speech ? "Voice dictation (on the server)" : "Voice dictation");
  } catch (_) {}
}
loadMediaStatus();

/** One image from the server's FLUX worker, shown as a chat turn. Waits while the GPU changes hands. */
async function sendImagePrompt(text) {
  setEmptyState("none");
  const userEl = document.createElement("div");
  userEl.className = "msg user";
  userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div class="user-text">${icon("image", 13)} ${escapeHtml(text)}</div>`;
  feedInner.appendChild(userEl);
  const botEl = document.createElement("div");
  botEl.className = "msg";
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div>
    <div class="status-ribbon"><div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text">${escapeHtml(t("Creating the image… (the GPU may first need to switch from the chat model: up to a few minutes)"))}</span></div><div class="shimmer-bar"></div></div>
    <div class="answer"></div>`;
  feedInner.appendChild(botEl);
  scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const answer = botEl.querySelector(".answer");
  const t0 = performance.now();
  try {
    const res = await apiFetch("/v1/images/generations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: text, size: "1280x768", session_id: sessionId }),
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { msg = (await res.json()).error?.message || msg; } catch (_) {}
      throw new Error(msg);
    }
    const data = await res.json();
    const b64 = data.data?.[0]?.b64_json;
    if (!b64) throw new Error("no image in the answer");
    const src = `data:image/png;base64,${b64}`;
    const secs = ((performance.now() - t0) / 1000).toFixed(0);
    answer.innerHTML = `<img class="gen-image" alt="${escapeHtml(text)}" src="${src}" />
      <div class="gen-image-meta">${escapeHtml(data.size || "")} · ${secs} s · <a href="${src}" download="localmesh-image.png">${escapeHtml(t("Download"))}</a></div>`;
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Image not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    scrollFeedToBottom(true);
  }
}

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

async function sendCadPrompt(text) {
  setEmptyState("none");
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
  scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const ribbonText = botEl.querySelector(".ribbon-text");
  const answer = botEl.querySelector(".answer");
  try {
    let res = await apiFetch("/api/cad/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt: text, session_id: sessionId }) });
    if (res.status === 400) {
      const detail = (await res.json()).detail || "";
      if (/not installed/i.test(detail)) {
        ribbonText.textContent = t("Installing OpenSCAD on the server (15 MB, once)…");
        const inst = await apiFetch("/api/cad/install", { method: "POST" });
        if (!inst.ok) throw new Error(await errorMessage(inst));
        res = await apiFetch("/api/cad/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt: text, session_id: sessionId }) });
      } else {
        throw new Error(detail);
      }
    }
    if (!res.ok) throw new Error(await errorMessage(res));
    let job = await res.json();
    const stopBtn = document.createElement("button");  // a part can take minutes: it can be stopped
    stopBtn.type = "button";
    stopBtn.className = "msg-act-btn cad-stop-btn";
    stopBtn.textContent = t("Stop");
    stopBtn.addEventListener("click", async () => {
      stopBtn.disabled = true;
      try { await apiFetch(`/api/cad/jobs/${job.id}/cancel`, { method: "POST" }); } catch (_) {}
    });
    botEl.querySelector(".ribbon-row").appendChild(stopBtn);
    const labels = { think: "Writing the OpenSCAD file", problem: "Fixing what OpenSCAD reported", render: "Checking the size", wait: "Waiting for the GPU" };
    while (job.status === "pending" || job.status === "running") {
      await new Promise((r) => setTimeout(r, 1200));
      const r = await apiFetch(`/api/cad/jobs/${job.id}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      job = await r.json();
      const last = job.events[job.events.length - 1];
      if (last) ribbonText.textContent = t(labels[last.kind] || "Designing the part…") + ` · ${t("round")} ${last.round || ""} · ${Math.round(job.elapsed_s)} s`;
    }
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
      } catch (err) { showToast(t("Download failed:") + " " + (err.message || err)); }
    }));
    const stl = await (await cadFile(job.id, "part.stl")).arrayBuffer();
    mountPartViewer(answer.querySelector(".part-view"), parseStl(stl));
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Part not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    scrollFeedToBottom(true);
  }
}

/** A short clip from the server's video worker (Wan 2.2). Minutes, not seconds: progress is shown live. */
async function sendVideoPrompt(text) {
  setEmptyState("none");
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
  scrollFeedToBottom(true);
  const ribbon = botEl.querySelector(".status-ribbon");
  const ribbonText = botEl.querySelector(".ribbon-text");
  const answer = botEl.querySelector(".answer");
  const t0 = performance.now();
  try {
    const res = await apiFetch("/v1/videos", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt: text, seconds: "5", session_id: sessionId }) });
    if (!res.ok) { let m = `HTTP ${res.status}`; try { m = (await res.json()).error?.message || m; } catch (_) {} throw new Error(m); }
    let job = await res.json();
    while (job.status === "queued" || job.status === "in_progress") {
      await new Promise((r) => setTimeout(r, 3000));
      const r = await apiFetch(`/v1/videos/${job.id}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      job = await r.json();
      const mins = Math.floor((performance.now() - t0) / 60000);
      ribbonText.textContent = job.status === "queued" ? t("Video queued…")
        : job.progress > 0 ? `${t("Rendering the video")} · ${job.progress}% · ${mins} min`
        : `${t("Preparing the GPU and loading the video model (a few minutes)…")} · ${mins} min`;
    }
    if (job.status !== "completed") throw new Error(job.error?.message || job.status);
    const blob = await (await apiFetch(`/v1/videos/${job.id}/content`)).blob();
    const url = URL.createObjectURL(blob);
    const secs = Math.round((performance.now() - t0) / 1000);
    answer.innerHTML = `<video class="gen-image" controls playsinline loop src="${url}"></video>
      <div class="gen-image-meta">${escapeHtml(job.size)} · ${job.seconds} s · ${t("ready in")} ${Math.floor(secs / 60)} min ${secs % 60} s · <a href="${url}" download="localmesh-video.mp4">${escapeHtml(t("Download"))}</a></div>`;
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Video not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    scrollFeedToBottom(true);
  }
}

let currentAudio = null;
/** Read text aloud with the server's voice (Speaches). Returns false when the server has none. */
async function speakOnServer(text, btn, idleHtml, playingHtml) {
  if (!media.tts) return false;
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
      body: JSON.stringify({ input: text.slice(0, 4000), response_format: "mp3" }),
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
    showToast(t("Could not read aloud:") + " " + (err.message || err));
  }
  return true;
}

// OpenAI-compatible peers (Ollama / LM Studio / vLLM) need a real model name and optional API key.
function buildPeerPayload(name, url, engine) {
  const payload = { name, url, engine, tier: 2 };
  if (engine === "openai") {
    const model = (document.getElementById("peerModelInput")?.value || "").trim();
    const apiKey = (document.getElementById("peerApiKeyInput")?.value || "").trim();
    if (model) payload.model_map = { reasoner: model, coder: model, writer: model, summarizer: model };
    if (apiKey) payload.api_key = apiKey;
  }
  return payload;
}

// Empty state <-> conversation: also lets CSS compact the welcome banner once messages exist.
function setEmptyState(display) {
  if (emptyState) emptyState.style.display = display;
  appShell.classList.toggle("has-messages", display === "none");
}

// Welcome / demo banner can be dismissed (remembered per banner text, so new warnings still show).
const onboardingDismissBtn = document.getElementById("onboardingDismissBtn");
function bannerKey() {
  return "lm_banner_dismissed:" + (onboardingText?.textContent || "").slice(0, 80);
}
if (onboardingDismissBtn) {
  onboardingDismissBtn.addEventListener("click", () => {
    onboardingBanner.classList.remove("show");
    try {
      localStorage.setItem(bannerKey(), "1");
    } catch (_) {}
  });
}
function bannerDismissed() {
  try {
    return localStorage.getItem(bannerKey()) === "1";
  } catch (_) {
    return false;
  }
}

// Coerce untrusted (peer-supplied) telemetry values to numbers before interpolating into HTML.
function num(v, fallback = "?") {
  const n = Number(v);
  return Number.isFinite(n) ? String(Math.round(n * 10) / 10) : fallback;
}

function showToast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  toastWrap.appendChild(t);
  setTimeout(() => {
    t.style.opacity = "0";
    t.style.transition = "opacity 0.3s";
  }, 2800);
  setTimeout(() => t.remove(), 3200);
}

const canvas = new CanvasController(
  {
    shell: appShell,
    toggleBtn: document.getElementById("toggleCanvasBtn"),
    closeBtn: document.getElementById("canvasCloseBtn"),
    icon: document.getElementById("canvasIcon"),
    title: document.getElementById("canvasTitle"),
    file: document.getElementById("canvasFile"),
    tabs: document.getElementById("canvasTabs"),
    modePreviewBtn: document.getElementById("modePreviewBtn"),
    modeSourceBtn: document.getElementById("modeSourceBtn"),
    meta: document.getElementById("canvasMeta"),
    copyBtn: document.getElementById("canvasCopyBtn"),
    downloadBtn: document.getElementById("canvasDownloadBtn"),
    popoutBtn: document.getElementById("canvasPopoutBtn"),
    body: document.getElementById("canvasBody"),
  },
  showToast,
  (isOpen) => {
    if (typeof setMobileNavActive === "function") {
      setMobileNavActive(isOpen ? mNavCanvas : mNavChat);
    }
  }
);

// Theme, Experience Mode (Casual | Pro) & Telemetry Persistence
function setUxMode(mode, notify = false) {
  const ux = mode === "pro" ? "pro" : "casual";
  document.body.dataset.ux = ux;
  localStorage.setItem("lm_ux", ux);
  if (uxCasualBtn) uxCasualBtn.classList.toggle("active", ux === "casual");
  if (uxProBtn) uxProBtn.classList.toggle("active", ux === "pro");
  const nerd = ux === "pro";
  nerdToggle.checked = nerd;
  localStorage.setItem("lm_nerd", nerd ? "1" : "0");
  document.body.classList.toggle("nerd-mode", nerd);
  const uxSelect = document.getElementById("uxSelect");
  if (uxSelect) uxSelect.value = ux;
  if (notify) showToast(ux === "pro" ? "Pro Mode: full telemetry & controls" : "Casual Mode: clean workspace");
}

// ---- Preferences (all persisted) ----
function prefGet(key, fallback = null) {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : v;
  } catch (_) {
    return fallback;
  }
}
function prefSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_) {}
}

const systemDark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
function resolvedTheme(pref) {
  if (pref === "light" || pref === "dark") return pref;
  return systemDark && !systemDark.matches ? "light" : "dark";
}
function applyTheme(pref) {
  const theme = resolvedTheme(pref);
  document.documentElement.setAttribute("data-theme", theme);
  // the phone's status bar follows the theme (it was always green)
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", getComputedStyle(document.documentElement).getPropertyValue("--bg").trim() || "#0b111a");
  themeToggleBtn.innerHTML = icon(theme === "light" ? "moon" : "sun", 16);
  const sel = document.getElementById("themeSelect");
  if (sel) sel.value = pref;
}
if (systemDark && systemDark.addEventListener) {
  systemDark.addEventListener("change", () => {
    if (prefGet("lm_theme", "dark") === "system") applyTheme("system");
  });
}

function initPreferences() {
  applyTheme(prefGet("lm_theme", "dark"));

  const savedUx = localStorage.getItem("lm_ux");
  if (savedUx === "pro" || savedUx === "casual") {
    setUxMode(savedUx, false);
  } else {
    const nerd = localStorage.getItem("lm_nerd") === "1";
    setUxMode(nerd ? "pro" : "casual", false);
  }
}
if (uxCasualBtn) uxCasualBtn.addEventListener("click", () => setUxMode("casual", true));
if (uxProBtn) uxProBtn.addEventListener("click", () => setUxMode("pro", true));
themeToggleBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  prefSet("lm_theme", next);
  applyTheme(next);
});

// Settings tab wiring
const themeSelect = document.getElementById("themeSelect");
if (themeSelect) {
  themeSelect.addEventListener("change", () => {
    prefSet("lm_theme", themeSelect.value);
    applyTheme(themeSelect.value);
  });
}
const uxSelectEl = document.getElementById("uxSelect");
if (uxSelectEl) uxSelectEl.addEventListener("change", () => setUxMode(uxSelectEl.value, true));
const langSelect = document.getElementById("langSelect");
if (langSelect) {
  langSelect.value = prefGet("lm_lang", "auto") || "auto";
  langSelect.addEventListener("change", () => setLang(langSelect.value));
}
// Pipeline + router: remembered across sessions
if (presetSelect) {
  presetSelect.value = prefGet("lm_preset", "auto");
  if (!presetSelect.value) presetSelect.value = "auto";
  presetSelect.addEventListener("change", () => prefSet("lm_preset", presetSelect.value));
}
if (useRouterModel) {
  useRouterModel.checked = prefGet("lm_router", "0") === "1";
  useRouterModel.addEventListener("change", () => prefSet("lm_router", useRouterModel.checked ? "1" : "0"));
}
// Per-message tools in the "+" menu are remembered too
[webSearchToggle, deepThinkToggle, useKbToggle].forEach((el) => {
  if (!el) return;
  el.checked = prefGet(`lm_tool_${el.id}`, "0") === "1";
  el.addEventListener("change", () => prefSet(`lm_tool_${el.id}`, el.checked ? "1" : "0"));
});
const openSettingsBtn = document.getElementById("openSettingsBtn");
if (openSettingsBtn) {
  openSettingsBtn.addEventListener("click", () => {
    setToolsPopoverOpen(false);
    openModal("settings");
  });
}
const openMeshTargetBtn = document.getElementById("openMeshTargetBtn");
if (openMeshTargetBtn) openMeshTargetBtn.addEventListener("click", () => switchModalTab("mesh"));
nerdToggle.addEventListener("change", () => {
  const on = nerdToggle.checked;
  prefSet("lm_nerd", on ? "1" : "0");
  document.body.classList.toggle("nerd-mode", on);
  showToast(on ? "Telemetry details ON (tok/s, swap, VRAM, handoff)" : "Telemetry details OFF");
});

// Sidebar & Mobile Drawer
// The sidebar is an overlay drawer on phones/foldables (<= 900px) and, while the canvas is open,
// up to 1199px (Fold 8 / Fold 8 Ultra main screen in landscape); otherwise it collapses in place.
function sidebarIsDrawer() {
  return window.innerWidth <= 900 || (window.innerWidth < 1200 && appShell.classList.contains("canvas-open"));
}
sidebarToggleBtn.addEventListener("click", () => {
  if (sidebarIsDrawer()) appShell.classList.toggle("mobile-drawer-open");
  else appShell.classList.toggle("sidebar-collapsed");
});
mobileBackdrop.addEventListener("click", () => appShell.classList.remove("mobile-drawer-open"));

// System & Models Modal
let modalReturnFocus = null;
function openModal(tabName = "models") {
  if (document.getElementById("hubPanel")?.classList.contains("open")) document.getElementById("hubCloseBtn").click();
  modalReturnFocus = document.activeElement;
  systemModal.classList.add("open");
  switchModalTab(tabName);
  const closeBtn = document.getElementById("modalCloseBtn");
  if (closeBtn) setTimeout(() => closeBtn.focus(), 0);
}
function closeModal() {
  systemModal.classList.remove("open");
  if (modalReturnFocus && typeof modalReturnFocus.focus === "function") modalReturnFocus.focus();
  modalReturnFocus = null;
  if (typeof setMobileNavActive === "function") {
    setMobileNavActive(appShell.classList.contains("canvas-open") ? mNavCanvas : mNavChat);
  }
}
function switchModalTab(tabName) {
  document.querySelectorAll(".modal-tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
    // on narrow screens (Fold cover) the tabs are one scrolling row: keep the chosen one in view
    if (active && b.scrollIntoView) b.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  document.querySelectorAll(".modal-tab-panel").forEach((p) => {
    p.style.display = p.dataset.panel === tabName ? "block" : "none";
  });
  if (tabName === "kb") loadKnowledgeBase();
  if (tabName === "agent") initAgentPanel();
}

// ---- Project agent panel: start a run, follow its steps, review the diff, apply or discard ----
let agentRunId = null;
let agentPoll = null;
function agentStepText(e) {
  if (e.kind === "start") return t("Started");
  if (e.kind === "say") return e.text;
  if (e.kind === "wait") return e.text;
  if (e.kind === "tool") {
    const a = e.args || {};
    const what = a.command || a.path || "";
    return `${e.name}${what ? " · " + what : ""}`;
  }
  if (e.kind === "finish") return t("Finished") + ": " + e.summary;
  return e.reason || e.message || e.kind;
}
function renderAgentRun(run) {
  const steps = document.getElementById("agentSteps");
  const status = document.getElementById("agentStatus");
  const result = document.getElementById("agentResult");
  const running = run.status === "running" || run.status === "pending";
  document.getElementById("agentStartBtn").disabled = running;
  document.getElementById("agentCancelBtn").hidden = !running;
  status.textContent = running
    ? t(`Working... ${run.steps} actions, ${Math.round(run.elapsed_s)} s`)
    : t(`Run ${run.status}`) + (run.error ? ` · ${run.error}` : "");
  steps.innerHTML = "";
  (run.events || []).forEach((e) => {
    const row = document.createElement("details");
    row.className = `agent-step agent-${e.kind}`;
    const body = e.result ? `<pre>${escapeHtml(e.result)}</pre>` : "";
    row.innerHTML = `<summary><span class="agent-t">${e.t}s</span> ${escapeHtml(agentStepText(e))}</summary>${body}`;
    steps.appendChild(row);
  });
  steps.scrollTop = steps.scrollHeight;
  const reviewable = ["done", "failed", "cancelled"].includes(run.status);
  result.hidden = !reviewable && run.status !== "applied";
  if (reviewable) {
    const n = (run.changed || []).length;
    document.getElementById("agentSummary").textContent =
      (run.summary || run.error || "") + " · " + (n ? t(`${n} files changed`) : t("No files changed"));
    document.getElementById("agentDiff").textContent = run.diff || "";
    document.getElementById("agentApplyBtn").disabled = !n;
  } else if (run.status === "applied") {
    document.getElementById("agentSummary").textContent = t("Applied to your folder.");
    document.getElementById("agentDiff").textContent = "";
  }
}
async function pollAgentRun() {
  if (!agentRunId) return;
  try {
    const res = await apiFetch(`/api/agent/runs/${agentRunId}`);
    if (!res.ok) return;
    const run = await res.json();
    renderAgentRun(run);
    if (run.status === "running" || run.status === "pending") agentPoll = setTimeout(pollAgentRun, 1500);
  } catch (_) {
    agentPoll = setTimeout(pollAgentRun, 3000);
  }
}
function initAgentPanel() {
  const form = document.getElementById("agentForm");
  if (!form || form.dataset.wired) return;
  form.dataset.wired = "1";
  const post = (url, body) => apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const folder = document.getElementById("agentFolder").value.trim();
    const task = document.getElementById("agentTask").value.trim();
    if (!folder || !task) return;
    const res = await post("/api/agent/runs", { folder, task });
    const data = await res.json();
    if (!res.ok) return showToast(data.detail || `HTTP ${res.status}`);
    agentRunId = data.id;
    clearTimeout(agentPoll);
    renderAgentRun(data);
    pollAgentRun();
  });
  document.getElementById("agentCancelBtn").addEventListener("click", () => agentRunId && post(`/api/agent/runs/${agentRunId}/cancel`));
  document.getElementById("agentApplyBtn").addEventListener("click", async () => {
    if (!agentRunId || !confirm(t("Copy the changed files into your folder?"))) return;
    const res = await post(`/api/agent/runs/${agentRunId}/apply`);
    const data = await res.json();
    if (!res.ok) return showToast(data.detail || `HTTP ${res.status}`);
    renderAgentRun(data);
    showToast("Changes applied");
  });
  document.getElementById("agentDiscardBtn").addEventListener("click", async () => {
    if (!agentRunId) return;
    const res = await post(`/api/agent/runs/${agentRunId}/discard`);
    if (res.ok) {
      document.getElementById("agentResult").hidden = true;
      document.getElementById("agentSteps").innerHTML = "";
      document.getElementById("agentStatus").textContent = t("Discarded");
      agentRunId = null;
    }
  });
  // reopen the latest run after a reload
  apiFetch("/api/agent/runs").then(async (res) => {
    if (!res.ok) return;
    const runs = (await res.json()).runs || [];
    if (runs.length && !agentRunId && !["discarded"].includes(runs[0].status)) {
      agentRunId = runs[0].id;
      pollAgentRun();
    }
  }).catch(() => {});
}

// ---- Knowledge Base panel ----
async function loadKnowledgeBase() {
  const statusEl = document.getElementById("kbStatus");
  const listEl = document.getElementById("kbSources");
  if (!statusEl || !listEl) return;
  try {
    const res = await apiFetch("/api/kb/status");
    if (!res.ok) throw new Error(await errorMessage(res));
    const d = await res.json();
    statusEl.textContent = d.files
      ? `${d.files} files · ${d.chunks} searchable chunks${d.files > (d.sources || []).length ? ` (showing the ${d.sources.length} most recent)` : ""}`
      : "Empty — index a folder to get started.";
    // search by meaning: on when the embedding model is downloaded; older chunks can get their vectors later
    const sem = document.createElement("div");
    sem.className = "kb-semantic";
    if (!d.semantic) {
      sem.textContent = t("Search by meaning: off (download the Qwen3 Embedding model in System → Models).");
    } else if (d.vectors < d.chunks) {
      sem.innerHTML = `<span>${escapeHtml(t(`Search by meaning: ${d.vectors} of ${d.chunks} chunks ready.`))}</span> <button class="btn-ghost" type="button">${escapeHtml(t("Prepare the rest"))}</button>`;
      sem.querySelector("button").addEventListener("click", async (ev) => {
        ev.target.disabled = true;
        const r = await apiFetch("/api/kb/embed", { method: "POST" });
        if (!r.ok) showToast(await errorMessage(r));
        loadKnowledgeBase();
      });
    } else if (d.chunks) {
      sem.textContent = t("Search by meaning: on.");
    }
    statusEl.appendChild(sem);
    listEl.innerHTML = (d.sources || [])
      .map(
        (src) => `<div class="mesh-row" style="padding:5px 8px;"><span style="font-size:0.75rem;overflow-wrap:anywhere;">${escapeHtml(src.source)}</span><span style="font-size:0.7rem;color:var(--muted);white-space:nowrap;">${num(src.chunk_count, "0")} chunks</span></div>`
      )
      .join("");
  } catch (err) {
    statusEl.textContent = `Knowledge Base unavailable: ${err.message || err}`;
  }
}

const kbIndexForm = document.getElementById("kbIndexForm");
if (kbIndexForm) {
  kbIndexForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("kbPathInput");
    const btn = document.getElementById("kbIndexBtn");
    const path = input.value.trim();
    if (!path) return;
    btn.disabled = true;
    btn.textContent = "Indexing…";
    try {
      const res = await apiFetch("/api/kb/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      if (!res.ok) {
        showToast(`Indexing failed: ${await errorMessage(res)}`);
      } else {
        const d = await res.json();
        showToast(`Indexed ${d.files_indexed} files (${d.chunks_indexed} chunks)${d.truncated ? " — limit reached, pick a smaller folder for the rest" : ""}`);
        input.value = "";
        if (useKbToggle && !useKbToggle.checked) {
          useKbToggle.checked = true;
          useKbToggle.dispatchEvent(new Event("change"));
        }
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "Index folder";
      loadKnowledgeBase();
    }
  });
}

const kbClearBtn = document.getElementById("kbClearBtn");
if (kbClearBtn) {
  kbClearBtn.addEventListener("click", async () => {
    if (!window.confirm(t("Remove every indexed document from the Knowledge Base? Your files are not touched."))) return;
    const res = await apiFetch("/api/kb/clear", { method: "POST" });
    showToast(res.ok ? "Knowledge Base cleared" : `Could not clear: ${await errorMessage(res)}`);
    loadKnowledgeBase();
  });
}
statusPillBtn.addEventListener("click", () => openModal("models"));
modalCloseBtn.addEventListener("click", closeModal);
systemModal.addEventListener("click", (e) => {
  if (e.target === systemModal) closeModal();
});
document.querySelectorAll(".modal-tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchModalTab(btn.dataset.tab));
});

// Custom models: add any public GGUF from Hugging Face, then download / remove it here.
let customRepoSource = "";
function renderCustomList(data) {
  const list = document.getElementById("customList");
  if (!list) return;
  list.innerHTML = "";
  (data.models || []).forEach((m) => {
    const row = document.createElement("div");
    row.className = "custom-item";
    row.dataset.role = m.role;
    const measured = m.bench ? ` · ${m.bench.tasks_passed}/${m.bench.tasks_total} code tasks · ${Math.round(m.bench.write_tok_s)} tok/s` : "";
    const fit = m.fits ? "" : " · does not fit the memory free now";
    row.innerHTML = `
      <div class="custom-item-name"><strong>${escapeHtml(m.name)}</strong> <span class="spec-role-wrap">${escapeHtml(m.role)}</span>
        <div class="custom-item-meta">${escapeHtml(m.hf_repo)} · ${m.params_b}B · ${escapeHtml(m.quantization)} · ~${m.est_memory_gb} GB${escapeHtml(t(fit))}${escapeHtml(measured)}</div>
        <div class="dl-bar-wrap"><div class="spec-meta"><span class="dl-pct">0%</span><span class="dl-mb">Starting...</span></div><div class="meter"><div class="meter-fill dl-fill"></div></div></div>
      </div>
      <span style="display:inline-flex;gap:6px;align-items:center;">
        ${m.downloaded ? `<span class="badge-ok">● Ready</span>` : `<button class="btn-pull custom-dl" type="button">${icon("download", 13)} Download</button>`}
        <button class="btn-ghost custom-rm" type="button" title="Remove from the list (the file stays on disk)">${icon("trash", 12)}</button>
      </span>`;
    const dl = row.querySelector(".custom-dl");
    if (dl) dl.addEventListener("click", () => pullModelInUI(m.model_id, dl, row));
    row.querySelector(".custom-rm").addEventListener("click", async () => {
      const res = await apiFetch(`/api/models/custom/${encodeURIComponent(m.model_id)}`, { method: "DELETE" });
      if (res.ok) renderCustomList(await res.json());
      else showToast("Could not remove the model");
    });
    list.appendChild(row);
  });
}
async function loadCustomModels() {
  try {
    const res = await apiFetch("/api/models/custom");
    if (res.ok) renderCustomList(await res.json());
  } catch (_) {}
}
function initCustomModels() {
  const findBtn = document.getElementById("customFindBtn");
  if (!findBtn) return;
  if (findBtn.dataset.wired) {
    loadCustomModels(); // system data changed (download finished, GPU re-detected): refresh the list
    return;
  }
  findBtn.dataset.wired = "1";
  const input = document.getElementById("customSource");
  const files = document.getElementById("customFiles");
  const roles = document.getElementById("customRoles");
  const post = (url, body) => apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  findBtn.addEventListener("click", async () => {
    const source = input.value.trim();
    if (!source) return;
    findBtn.disabled = true;
    files.textContent = t("Looking at the repository...");
    roles.hidden = true;
    try {
      const res = await post("/api/models/custom/inspect", { source });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      customRepoSource = data.repo;
      files.innerHTML = "";
      if (!data.files.length) {
        files.textContent = t("This repository has no GGUF model files.");
        return;
      }
      data.files.forEach((f) => {
        const label = document.createElement("label");
        if (!f.fits) label.className = "nofit";
        const parts = f.parts > 1 ? `, ${f.parts} parts` : "";
        const note = f.fits ? "" : " · " + t("does not fit the memory free now");
        label.innerHTML = `<input type="radio" name="customFile" value="${escapeHtml(f.path)}"${f.selected ? " checked" : ""}> <span>${escapeHtml(f.path)} (${f.size_gb} GB${parts}, ~${f.est_memory_gb} GB)${escapeHtml(note)}</span>`;
        files.appendChild(label);
      });
      roles.hidden = false;
      if (!data.files.some((f) => f.fits)) {
        const warn = document.createElement("div");
        warn.className = "custom-item-meta";
        warn.textContent = t("None of these files fits the memory free now: a model you add would run slowly or not load.");
        files.prepend(warn);
      }
    } catch (err) {
      files.textContent = t("Could not read the repository: " + (err.message || err));
    } finally {
      findBtn.disabled = false;
    }
  });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") findBtn.click();
  });
  document.getElementById("customAddBtn").addEventListener("click", async () => {
    const picked = files.querySelector('input[name="customFile"]:checked');
    const chosen = [...roles.querySelectorAll('input[type="checkbox"]:checked')].map((c) => c.value);
    if (!picked || !chosen.length) {
      showToast("Choose a file and at least one role");
      return;
    }
    try {
      const res = await post("/api/models/custom", { source: customRepoSource, path: picked.value, roles: chosen });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderCustomList(data);
      files.innerHTML = "";
      roles.hidden = true;
      showToast(data.added.length ? "Model added: download it from the list below" : "That model is already in the list");
    } catch (err) {
      showToast("Could not add the model: " + (err.message || err));
    }
  });
  loadCustomModels();
}

// Device tokens: one revocable access link per device (owner only; hidden when the server has no token).
function renderDeviceList(data) {
  const card = document.getElementById("deviceCard");
  const list = document.getElementById("deviceList");
  if (!card || !list) return;
  card.hidden = !data.enabled;
  list.innerHTML = "";
  (data.devices || []).forEach((d) => {
    const row = document.createElement("div");
    row.className = "custom-item";
    const used = d.last_used ? t("last used") + " " + new Date(d.last_used).toLocaleString() : t("never used");
    row.innerHTML = `
      <div class="custom-item-name"><strong>${escapeHtml(d.name)}</strong>
        <div class="custom-item-meta">${escapeHtml(used)}</div></div>
      <button class="btn-ghost device-rm" type="button">${icon("trash", 12)} <span>Revoke</span></button>`;
    row.querySelector(".device-rm").addEventListener("click", async () => {
      if (!confirm(t("Revoke this device? Its link stops working at once."))) return;
      const res = await apiFetch(`/api/devices/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      if (res.ok) renderDeviceList({ enabled: true, ...(await res.json()) });
      else showToast("Could not revoke the device");
    });
    list.appendChild(row);
  });
}
// -- Speed and health dashboard (/api/metrics/dashboard) -------------------------------------
function speedChart(points, hours) {
  // one model, one series: median tok/s per time slice; gaps where nothing ran; errors as ticks below
  const W = 300, H = 64, padB = 10;
  const vals = points.map((p) => p.tps).filter((v) => v != null);
  if (!vals.length) return `<div class="metrics-empty">${escapeHtml(t("No speed measured in this period"))}</div>`;
  const max = Math.max(...vals) * 1.15 || 1;
  const step = W / points.length;
  const x = (i) => i * step + step / 2;
  const y = (v) => (H - padB) - (v / max) * (H - padB - 4);
  let path = "", pen = false;
  points.forEach((p, i) => {
    if (p.tps == null) { pen = false; return; }
    path += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(p.tps).toFixed(1)}`;
    pen = true;
  });
  const dots = points.map((p, i) => (p.tps == null ? "" : `<circle cx="${x(i).toFixed(1)}" cy="${y(p.tps).toFixed(1)}" r="2.5" class="mx-dot"/>`)).join("");
  const errs = points.map((p, i) => (p.errors ? `<rect x="${(x(i) - 2).toFixed(1)}" y="${H - 6}" width="4" height="6" rx="1" class="mx-err"/>` : "")).join("");
  const fmt = (iso) => {
    const d = new Date(iso);
    return hours > 48 ? d.toLocaleDateString([], { day: "numeric", month: "short" }) + " " + d.toLocaleTimeString([], { hour: "2-digit" })
      : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };
  const hits = points.map((p, i) => {
    const tip = `${fmt(p.t)} · ${p.n} ${t("runs")}${p.tps != null ? ` · ${p.tps} tok/s` : ""}${p.errors ? ` · ${p.errors} ${t("errors")}` : ""}`;
    return `<rect x="${(i * step).toFixed(1)}" y="0" width="${step.toFixed(1)}" height="${H}" class="mx-hit"><title>${escapeHtml(tip)}</title></rect>`;
  }).join("");
  return `<svg class="mx-chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${escapeHtml(t("Speed over time"))}">
    <line x1="0" y1="${H - padB}" x2="${W}" y2="${H - padB}" class="mx-axis"/>
    <path d="${path}" class="mx-line"/>${dots}${errs}${hits}</svg>
    <div class="mx-scale"><span>${escapeHtml(fmt(points[0].t))}</span><span>${t("peak")} ${Math.max(...vals)} tok/s</span><span>${t("now")}</span></div>`;
}

async function loadMetricsDashboard() {
  const body = document.getElementById("metricsBody");
  const alerts = document.getElementById("metricsAlerts");
  const range = document.getElementById("metricsRange");
  if (!body) return;
  const hours = Number(range?.value || 24);
  try {
    const res = await apiFetch(`/api/metrics/dashboard?hours=${hours}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    alerts.innerHTML = (d.alerts || []).map((a) => `<div class="step-notice">⚠ <strong>${escapeHtml(a.model_id)}</strong> ${escapeHtml(t("is slower since the engine changed"))}:
      ${a.tps_before} → ${a.tps_after} tok/s (−${a.drop_pct}%), ${escapeHtml(a.engine_before)} → ${escapeHtml(a.engine_after)}</div>`).join("");
    if (!d.available || !d.models.length) {
      body.innerHTML = `<div class="metrics-empty">${escapeHtml(t("Nothing recorded in this period yet."))}</div>`;
      return;
    }
    const series = new Map((d.series || []).map((s) => [`${s.model_id}|${s.source}`, s.points]));
    const rows = d.models.filter((m) => !["notice", "neighbor"].includes(m.source)).map((m) => {
      const pts = series.get(`${m.model_id}|${m.source}`) || [];
      const isMedia = m.tokens_per_second_median === 0 && !pts.some((p) => p.tps != null);
      return `<div class="mx-row">
        <div class="mx-title"><strong>${escapeHtml(m.model_id)}</strong> <span class="custom-item-meta">${escapeHtml(m.source)}${m.engine ? " · " + escapeHtml(m.engine) : ""}</span></div>
        <div class="mx-stats">
          <span><b>${m.generations}</b> ${t("runs")}</span>
          ${m.errors ? `<span class="mx-bad"><b>${m.errors}</b> ${t("errors")}</span>` : ""}
          ${isMedia ? "" : `<span><b>${m.tokens_per_second_median}</b> tok/s</span><span><b>${Math.round(m.ttft_ms_median)}</b> ms ${t("first token")}</span>`}
          ${m.wait_ms_median ? `<span><b>${Math.round(m.wait_ms_median / 1000)}</b> s ${t("waiting")}</span>` : ""}
        </div>
        ${isMedia || !pts.length ? "" : speedChart(pts, hours)}
      </div>`;
    }).join("");
    const problems = (d.problems || []).slice(-8).reverse().map((p) =>
      `<li><span class="custom-item-meta">${escapeHtml(new Date(p.ts).toLocaleString())}</span> ${escapeHtml(p.model_id)}: ${escapeHtml(p.error || p.notice)}</li>`).join("");
    body.innerHTML = rows + (problems ? `<div class="mx-problems"><strong>${t("Latest errors and notices")}</strong><ul>${problems}</ul></div>` : "");
  } catch (err) {
    body.innerHTML = `<div class="metrics-empty">${escapeHtml(t("Could not load the metrics:"))} ${escapeHtml(err.message || String(err))}</div>`;
  }
}
function initMetricsDashboard() {
  const card = document.getElementById("metricsCard");
  if (!card || card.dataset.wired) return card && card.open && loadMetricsDashboard();
  card.dataset.wired = "1";
  card.addEventListener("toggle", () => { if (card.open) loadMetricsDashboard(); });
  document.getElementById("metricsRange")?.addEventListener("change", loadMetricsDashboard);
}

async function loadDevices() {
  const card = document.getElementById("deviceCard");
  try {
    const res = await apiFetch("/api/devices");
    if (!res.ok) {
      if (card) card.hidden = true; // a device token cannot manage devices
      return;
    }
    renderDeviceList(await res.json());
  } catch (_) {}
}
function initDevices() {
  const btn = document.getElementById("deviceAddBtn");
  if (!btn) return;
  if (btn.dataset.wired) return loadDevices();
  btn.dataset.wired = "1";
  const input = document.getElementById("deviceName");
  const out = document.getElementById("deviceNew");
  btn.addEventListener("click", async () => {
    const name = input.value.trim();
    if (!name) return input.focus();
    btn.disabled = true;
    try {
      const res = await apiFetch("/api/devices", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      input.value = "";
      out.hidden = false;
      out.innerHTML = `<div class="custom-item-meta">${escapeHtml(t("Open this link on the device. It is shown only now."))}</div>
        <div class="device-link"><code>${escapeHtml(data.link)}</code><button class="btn-ghost" type="button">${icon("copy", 12)} <span>Copy</span></button></div>`;
      out.querySelector("button").addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(data.link); showToast("Link copied"); } catch (_) { showToast("Select the link and copy it"); }
      });
      // a QR code of the link: point the phone's camera at it instead of copying the link across devices
      loadQrLib().then((qrcode) => {
        const q = qrcode(0, "M");
        q.addData(data.link);
        q.make();
        const box = document.createElement("div");
        box.className = "device-qr";
        box.innerHTML = q.createSvgTag({ cellSize: 5, margin: 2, scalable: true });
        const cap = document.createElement("div");
        cap.className = "custom-item-meta";
        cap.textContent = t("Or scan it with the device's camera.");
        out.append(cap, box);
      }).catch(() => {});
      renderDeviceList({ enabled: true, devices: data.devices });
    } catch (err) {
      showToast("Could not create the link: " + (err.message || err));
    } finally {
      btn.disabled = false;
    }
  });
  input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") btn.click(); });
  loadDevices();
}

let _qrLib = null;
function loadQrLib() {  // vendored qrcode-generator 1.4.4 (MIT), loaded only when a link is created
  if (!_qrLib) {
    _qrLib = new Promise((resolve, reject) => {
      if (window.qrcode) return resolve(window.qrcode);
      const sc = document.createElement("script");
      sc.src = "/assets/qrcode.js";
      sc.onload = () => (window.qrcode ? resolve(window.qrcode) : reject(new Error("no qrcode")));
      sc.onerror = reject;
      document.head.appendChild(sc);
    });
  }
  return _qrLib;
}

// Model benchmark: start a measurement of the usable models and show its progress; numbers land in the list.
let benchPollTimer = null;
function renderBenchJob(job) {
  const btn = document.getElementById("benchRunBtn");
  const status = document.getElementById("benchStatus");
  if (!btn || !status) return;
  btn.disabled = !!job.running;
  const stop = document.getElementById("benchStopBtn");
  if (stop) stop.hidden = !job.running;
  if (job.running) status.textContent = t(`Measuring model ${Math.min(job.done + 1, job.total)} of ${job.total}: ${job.progress}`);
  else if (job.error) status.textContent = t("Measurement failed: " + job.error);
  else if (job.total && job.done >= job.total) status.textContent = t("Measurement finished");
}
async function pollBench() {
  try {
    const res = await apiFetch("/api/bench");
    if (!res.ok) return;
    const data = await res.json();
    renderBenchJob(data.job);
    if (data.job.running) {
      benchPollTimer = setTimeout(pollBench, 3000);
    } else if (benchPollTimer !== null) {
      benchPollTimer = null;
      const sys = await apiFetch("/api/system");
      if (sys.ok) applySystemData(await sys.json());
    }
  } catch (_) {}
}
function initBenchButton() {
  const btn = document.getElementById("benchRunBtn");
  if (!btn || btn.dataset.wired) return;
  btn.dataset.wired = "1";
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      const res = await apiFetch("/api/bench/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderBenchJob(data.job);
      benchPollTimer = setTimeout(pollBench, 2000);
    } catch (err) {
      showToast("Could not start the measurement: " + (err.message || err));
      btn.disabled = false;
    }
  });
  const stop = document.getElementById("benchStopBtn");
  if (stop) stop.addEventListener("click", async () => {
    stop.disabled = true;
    try { await apiFetch("/api/bench/cancel", { method: "POST" }); } catch (_) {}
    stop.disabled = false;
    pollBench();
  });
  pollBench(); // a measurement started earlier (or from another device) keeps showing its progress
}

// Who holds the GPU now (the LLM service LocalMesh uses, or a neighbour such as the image worker).
function renderGpuStatus(info) {
  const box = document.getElementById("gpuStatusNote");
  if (!box) return;
  if (!info) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const mins = info.since_s ? Math.floor(info.since_s / 60) : 0;
  let head;
  if (info.holder_kind === "llm") head = `GPU in use by ${info.holder} (ready for chat)`;
  else if (info.holder_kind === "neighbor") head = mins ? `GPU in use by ${info.holder} for ${mins} min: chat waits for it` : `GPU in use by ${info.holder}: chat waits for it`;
  else if (info.holder_kind === "other") head = "GPU in use by another job: chat waits for it";
  else head = "GPU free: the model service is not running";
  const STATE = { idle: "idle", preparing: "taking the GPU", active: "using the GPU", restoring: "giving the GPU back", unknown: "not reachable" };
  const subs = (info.neighbors || []).map((n) => `${n.name}: ${STATE[n.reachable ? n.state : "unknown"] || n.state}`);
  box.innerHTML =
    `<div><strong>${escapeHtml(t(head))}</strong></div>` +
    subs.map((line) => `<div class="gpu-status-sub">${escapeHtml(t(line))}</div>`).join("");
  box.hidden = false;
}

function renderGpuBusy(info) {
  const box = document.getElementById("gpuBusyNote");
  if (!box) return;
  if (!info) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const names = (info.processes || []).map((p) => p.name).filter(Boolean);
  const who = names.length ? ` (${escapeHtml([...new Set(names)].join(", "))})` : "";
  box.innerHTML = `
    <div><strong>GPU busy with other apps</strong></div>
    <div class="gpu-busy-text">Other apps were using ${info.used_by_others_gb} GB of ${info.total_gb} GB${who} when LocalMesh measured the GPU, so it is using smaller models (budget ${info.budget_gb} GB). Free the GPU, then detect it again.</div>
    <button type="button" class="btn-ghost" id="gpuRedetectBtn">Detect GPU again</button>`;
  box.hidden = false;
  box.querySelector("#gpuRedetectBtn").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const res = await apiFetch("/api/tier", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tier: null }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applySystemData(data);
      showToast(data.gpu_busy ? "The GPU is still busy" : `GPU free: budget ${data.hardware.safe_memory_budget_gb} GB`);
    } catch (err) {
      showToast("Could not detect the GPU again: " + err);
      btn.disabled = false;
    }
  });
}

function applySystemData(data) {
  lastSystemData = data;
  const hw = data.hardware;
  budgetGb = hw.safe_memory_budget_gb;
  tierSelect.value = String(hw.tier);
  if (data.context_preset) contextPresetSelect.value = data.context_preset;
  if (data.context_budget) {
    const cb = data.context_budget;
    contextBudgetInfo.textContent = `Handoff: ${cb.handoff_token_budget} tok · History: ${cb.max_history_chars} chars (${cb.max_turns} turns) · Files: ${cb.max_doc_chars} chars · Output: ${cb.max_output_tokens} tok`;
  }

  const gpuShort = hw.gpus.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : `CPU (${hw.ram_total_gb} GB)`;
  const readyCount = data.specialists.filter((s) => s.downloaded).length;
  statusPillTitle.textContent = `${gpuShort} · Tier ${hw.tier}`;
  statusPillSub.textContent = `${readyCount}/${data.specialists.length} models ready · ${budgetGb} GB${data.gpu_busy ? " · GPU busy" : ""}`;

  // Onboarding check for new users in real mode
  if (data.mode === "real" && (!data.engine_installed || readyCount === 0)) {
    onboardingText.textContent = !data.engine_installed
      ? "First run: open 'System & Models' or run `localmesh pull` to download the engine and models."
      : "No models downloaded for this Tier yet: click here for 1-click specialist setup.";
    onboardingBanner.classList.toggle("show", !bannerDismissed());
  } else if (data.mode !== "real") {
    // Simulated backend: make it impossible to mistake canned demo answers for real model output.
    onboardingText.textContent =
      "Demo mode: answers are simulated. Restart with `localmesh serve --real` (or `localmesh app`) to use your local models.";
    onboardingBanner.classList.toggle("show", !bannerDismissed());
  } else {
    onboardingBanner.classList.remove("show");
  }

  document.getElementById("hwGrid").innerHTML = `
    <div class="hw-stat"><div class="hw-stat-k">CPU</div><div class="hw-stat-v">${hw.cpu_cores_physical}C / ${hw.cpu_cores_logical}T</div></div>
    <div class="hw-stat"><div class="hw-stat-k">RAM</div><div class="hw-stat-v">${hw.ram_total_gb} GB</div></div>
    <div class="hw-stat"><div class="hw-stat-k">Mode</div><div class="hw-stat-v">${data.mode === "real" ? "Real (GGUF)" : "Simulated"}</div></div>
    <div class="hw-stat"><div class="hw-stat-k">Budget</div><div class="hw-stat-v">${budgetGb} GB</div></div>
  `;

  renderGpuStatus(data.gpu_status);
  renderGpuBusy(data.gpu_busy);
  initBenchButton();
  initCustomModels();
  initDevices();
  initMetricsDashboard();

  const list = document.getElementById("specialistList");
  list.innerHTML = "";
  const fileRoles = {};
  data.specialists.forEach((s) => {
    if (!s.filename) return;
    fileRoles[s.filename] = fileRoles[s.filename] || [];
    fileRoles[s.filename].push(s.role);
  });

  data.specialists.forEach((s) => {
    const item = document.createElement("div");
    item.className = "spec-item";
    item.dataset.role = s.role;
    const sharedWith = (fileRoles[s.filename] || []).filter((r) => r !== s.role);
    const sharedBadge = sharedWith.length
      ? `<div style="font-size:0.68rem;color:var(--accent-2);margin-top:2px;">Shared GGUF with ${escapeHtml(sharedWith.join(", "))}${s.has_mmproj ? " + Vision projector" : ""}</div>`
      : "";
    const action = s.served_by
      ? `<span class="badge-ok">● Ready</span>`
      : s.downloaded
      ? `<span style="display:inline-flex;align-items:center;gap:6px;"><span class="badge-ok">● Ready</span><button class="btn-ghost btn-del-model" type="button" style="padding:2px 6px;" title="Delete GGUF to free disk space" data-filename="${escapeHtml(s.filename || "")}" data-model-name="${escapeHtml(s.name)}">${icon("trash", 12)}</button></span>`
      : `<button class="btn-pull" type="button" data-model-id="${s.model_id}" data-filename="${escapeHtml(s.filename || "")}" data-has-mmproj="${s.has_mmproj ? "1" : "0"}">${icon("download", 13)} Download</button>`;
    const outdatedBadge =
      s.downloaded && s.version_status === "outdated"
        ? `<div class="spec-outdated">Older upload than the tested version: delete it and download again.</div>`
        : "";
    item.innerHTML = `
      <div class="spec-top"><span class="spec-role-wrap">${s.role}</span>${action}</div>
      <div class="spec-name">${escapeHtml(s.name)}</div>
      <div class="spec-meta"><span>${s.params_b}B · ${s.quantization}</span><span>~${s.est_memory_gb} GB</span></div>
      ${sharedBadge}
      ${outdatedBadge}
      ${s.served_by ? `<div class="spec-external">Served by the external llama-server at ${escapeHtml(s.served_by)}</div>` : ""}
      ${s.in_use_reason ? `<div class="spec-bench">In use now: ${escapeHtml(s.in_use_name)} (${escapeHtml(s.in_use_reason)})</div>` : ""}
      ${s.bench ? `<div class="spec-bench">Measured here: ${s.bench.tasks_passed}/${s.bench.tasks_total} code tasks · ${Math.round(s.bench.write_tok_s)} tok/s</div>` : ""}
      <div class="dl-bar-wrap">
        <div class="spec-meta"><span class="dl-pct">0%</span><span class="dl-mb">Starting...</span></div>
        <div class="meter"><div class="meter-fill dl-fill"></div></div>
      </div>
    `;
    list.appendChild(item);
    const btn = item.querySelector(".btn-pull");
    if (btn) btn.addEventListener("click", () => pullModelInUI(s.model_id, btn, item));
    const delBtn = item.querySelector(".btn-del-model");
    if (delBtn && delBtn.dataset.filename) {
      delBtn.addEventListener("click", () => deleteDiskFile(delBtn.dataset.filename, delBtn.dataset.modelName));
    }
  });

  if (downloadAllBtn) {
    const uniqueMissing = new Set(data.specialists.filter((s) => !s.downloaded).map((s) => s.filename || s.model_id));
    const count = uniqueMissing.size;
    downloadAllBtn.style.display = count > 0 ? "inline-flex" : "none";
    downloadAllBtn.innerHTML = count > 0 ? `${icon("download", 14)} Setup All (${count})` : `${icon("check", 14)} All Ready`;
  }
}

if (importLocalBtn) {
  importLocalBtn.addEventListener("click", async () => {
    importLocalBtn.disabled = true;
    importLocalBtn.textContent = "Scanning...";
    try {
      const res = await apiFetch("/api/models/import-local", { method: "POST" });
      const data = await res.json();
      const rep = data.report || {};
      if (data.system) applySystemData(data.system);
      await loadDiskModels();
      if (rep.linked_count > 0) {
        showToast(`Linked ${rep.linked_count} local model(s) (${rep.saved_gb} GB saved, 0 copy!)`);
      } else {
        showToast("No new matching models found in Ollama / LM Studio / HF cache.");
      }
    } catch (err) {
      showToast("Import error: " + err);
    } finally {
      importLocalBtn.disabled = false;
      importLocalBtn.innerHTML = `${icon("search", 14)} Import Local`;
    }
  });
}

if (downloadAllBtn) {
  downloadAllBtn.addEventListener("click", async () => {
    const missingSpecs = (lastSystemData?.specialists || []).filter((s) => !s.downloaded);
    if (!missingSpecs.length) {
      showToast("All specialists for this tier are already ready");
      return;
    }
    // Prefer models with mmproj first so a single download satisfies shared Coder/Reasoner/Vision cards at once
    const sorted = [...missingSpecs].sort((a, b) => Number(Boolean(b.has_mmproj)) - Number(Boolean(a.has_mmproj)));
    const seenFiles = new Set();
    const queue = [];
    for (const s of sorted) {
      const key = s.filename || s.model_id;
      if (seenFiles.has(key)) continue;
      seenFiles.add(key);
      queue.push(s);
    }

    downloadAllBtn.disabled = true;
    let idx = 0;
    let failures = 0;
    for (const s of queue) {
      idx += 1;
      downloadAllBtn.textContent = `Downloading ${idx}/${queue.length}...`;
      const liveBtn = document.querySelector(`#specialistList .btn-pull[data-model-id="${CSS.escape(s.model_id)}"]`);
      const liveCard = liveBtn ? liveBtn.closest(".spec-item") : null;
      if (liveBtn && liveCard) {
        const ok = await pullModelInUI(s.model_id, liveBtn, liveCard);
        if (!ok) failures += 1;
      }
    }
    downloadAllBtn.disabled = false;
    downloadAllBtn.textContent = "Download All";
    await loadSystemInfo();
    showToast(failures ? `${failures} download(s) failed or were cancelled — click Retry to resume` : "All specialists ready!");
  });
}

const onboarding = createOnboarding({
  getSystemData: () => lastSystemData,
  reloadSystem: () => loadSystemInfo(),
  onSendExample: (text) => sendPrompt(text),
  toast: (msg) => showToast(msg),
});
// Real mode: the banner opens the guided setup; demo mode: the model list (downloads are real files).
onboardingBtn.addEventListener("click", () => {
  if (lastSystemData && lastSystemData.mode === "real") onboarding.open();
  else openModal("models");
});

async function pullModelInUI(modelId, btn, cardEl) {
  const filename = btn.dataset.filename || "";
  const siblingBtns = filename
    ? Array.from(document.querySelectorAll(`#specialistList .btn-pull[data-filename="${CSS.escape(filename)}"]`)).filter((b) => b !== btn)
    : [];
  btn.disabled = true;
  btn.textContent = "Downloading...";
  siblingBtns.forEach((b) => {
    b.disabled = true;
    b.textContent = "Shared download...";
  });
  const barWrap = cardEl.querySelector(".dl-bar-wrap");
  const pctEl = cardEl.querySelector(".dl-pct");
  const mbEl = cardEl.querySelector(".dl-mb");
  const fillEl = cardEl.querySelector(".dl-fill");
  barWrap.classList.add("show");
  showToast(`Download started: ${modelId}`);

  // Cancel button (download resumes from where it stopped on the next click)
  let cancelBtn = cardEl.querySelector(".dl-cancel-btn");
  if (!cancelBtn) {
    cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn-ghost dl-cancel-btn";
    cancelBtn.style.cssText = "padding:2px 8px;font-size:0.72rem;margin-top:4px;";
    cancelBtn.textContent = "Cancel";
    barWrap.appendChild(cancelBtn);
  }
  cancelBtn.style.display = "";
  cancelBtn.onclick = async () => {
    cancelBtn.disabled = true;
    await apiFetch(`/api/models/downloads/${encodeURIComponent(modelId)}/cancel`, { method: "POST" });
  };
  const resetButtons = (label) => {
    btn.disabled = false;
    btn.textContent = label;
    cancelBtn.style.display = "none";
    cancelBtn.disabled = false;
    siblingBtns.forEach((b) => {
      b.disabled = false;
      b.innerHTML = `${icon("download", 13)} Download`;
    });
  };
  let succeeded = false;

  try {
    const resp = await apiFetch("/api/models/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    });
    if (!resp.ok || !resp.body) {
      showToast(`Download error: ${await errorMessage(resp)}`);
      resetButtons("Retry");
      return false;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";
      for (const raw of events) {
        const lines = raw.split("\n");
        let ev = "message", dataStr = "";
        for (const l of lines) {
          if (l.startsWith("event:")) ev = l.slice(6).trim();
          if (l.startsWith("data:")) dataStr += l.slice(5).trim();
        }
        if (!dataStr) continue;
        const p = JSON.parse(dataStr);
        if (ev === "progress") {
          pctEl.textContent = `${p.percent}%`;
          const speed = p.speed_mbps ? ` · ${p.speed_mbps} MB/s` : "";
          const eta = p.eta_s != null ? ` · ${formatEta(p.eta_s)} left` : "";
          mbEl.textContent = `${p.mb_done} / ${p.mb_total} MB${speed}${eta}`;
          fillEl.style.width = `${p.percent}%`;
        } else if (ev === "done") {
          succeeded = true;
          cancelBtn.style.display = "none";
          showToast(`Model ready: ${modelId} (${p.size_mb} MB)`);
          await loadSystemInfo();
        } else if (ev === "error") {
          showToast(p.cancelled ? `Download paused: ${modelId} (click Resume to continue)` : `Download error: ${p.message}`);
          resetButtons(p.cancelled ? "Resume" : "Retry");
        }
      }
    }
  } catch (err) {
    // The download keeps running on the server: re-attach shows its progress again.
    showToast(`Connection lost: ${err}. The download continues on the server.`);
    resetButtons("Show progress");
  }
  return succeeded;
}

// Throttled live Markdown rendering: re-render at most every ~90 ms instead of rebuilding the
// whole answer as raw text on every token (quadratic, flickery, and showed unformatted Markdown).
function createStreamRenderer(targetEl) {
  let pending = null;
  let timer = null;
  let lastRender = 0;
  const flush = () => {
    timer = null;
    if (pending == null) return;
    const text = pending;
    pending = null;
    lastRender = performance.now();
    const frag = renderMarkdown(text, showToast);
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    targetEl.replaceChildren(frag, cursor);
  };
  return {
    schedule(text) {
      pending = text;
      if (timer) return;
      const wait = Math.max(0, 90 - (performance.now() - lastRender));
      timer = setTimeout(() => requestAnimationFrame(flush), wait);
    },
    reset() {
      pending = null;
      if (timer) clearTimeout(timer);
      timer = null;
      targetEl.replaceChildren();
    },
    cancel() {
      pending = null;
      if (timer) clearTimeout(timer);
      timer = null;
    },
  };
}

function formatEta(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

// After a reload (or on another device), re-attach to downloads still running on the server.
async function resumeRunningDownloads() {
  try {
    const res = await apiFetch("/api/models/downloads");
    if (!res.ok) return;
    const { downloads = [] } = await res.json();
    for (const d of downloads.filter((x) => x.status === "running")) {
      const liveBtn = document.querySelector(`#specialistList .btn-pull[data-model-id="${CSS.escape(d.model_id)}"]`);
      const liveCard = liveBtn ? liveBtn.closest(".spec-item") : null;
      if (liveBtn && liveCard && !liveBtn.disabled) pullModelInUI(d.model_id, liveBtn, liveCard);
    }
  } catch (_) {}
}

async function loadSystemInfo() {
  try {
    const res = await apiFetch("/api/system");
    applySystemData(await res.json());
  } catch (_) {}
  loadDiskModels();
}

async function deleteDiskFile(filename, label = null, skipConfirm = false) {
  if (!skipConfirm && !window.confirm(t(`Delete ${label || filename} from disk to free space?`))) return false;
  try {
    const res = await apiFetch(`/api/models/disk/${encodeURIComponent(filename)}`, { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showToast(err.detail || `Could not delete ${filename}`);
      return false;
    }
    const d = await res.json();
    showToast(`Deleted ${filename} (${d.freed_gb} GB freed)`);
    await loadSystemInfo();
    await loadDiagnostics();
    return true;
  } catch (err) {
    showToast(`Delete error: ${err}`);
    return false;
  }
}

async function loadDiskModels() {
  const listEl = document.getElementById("diskFilesList");
  const totalEl = document.getElementById("diskTotalBadge");
  const cleanBtn = document.getElementById("cleanUnusedBtn");
  if (!listEl || !totalEl) return;
  try {
    const res = await apiFetch("/api/models/disk");
    const data = await res.json();
    const files = data.files || [];
    totalEl.textContent = `${data.total_gb ?? 0} GB used · ${files.length} files`;

    const unused = files.filter((f) => !f.in_catalog);
    if (cleanBtn) {
      cleanBtn.style.display = unused.length ? "inline-flex" : "none";
      const unusedGb = unused.reduce((acc, f) => acc + (f.size_gb || 0), 0).toFixed(2);
      cleanBtn.innerHTML = `${icon("trash", 13)} Clean Unused (${unusedGb} GB)`;
      cleanBtn.onclick = async () => {
        if (!window.confirm(t(`Delete ${unused.length} unused/legacy GGUF files (${unusedGb} GB)?`))) return;
        for (const f of unused) {
          await deleteDiskFile(f.filename, f.filename, true);
        }
      };
    }

    if (!files.length) {
      listEl.innerHTML = `<div style="font-size:0.76rem;color:var(--muted);">No GGUF models downloaded on disk yet.</div>`;
      return;
    }

    listEl.innerHTML = files
      .map((f) => {
        const badge = f.in_catalog
          ? `<span style="font-size:0.68rem;color:var(--ok);margin-left:6px;">Active</span>`
          : `<span style="font-size:0.68rem;color:var(--warn);margin-left:6px;">Unused / Legacy</span>`;
        const sizeLabel = f.size_gb >= 0.1 ? `${f.size_gb} GB` : `${f.size_mb} MB`;
        return `
          <div class="mesh-row">
            <div style="min-width:0;overflow:hidden;">
              <div style="font-size:0.78rem;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}${badge}</div>
              <div style="font-size:0.7rem;color:var(--muted);">${sizeLabel}${f.model_ids && f.model_ids.length ? " · " + escapeHtml(f.model_ids.join(", ")) : ""}</div>
            </div>
            <button class="btn-ghost disk-del-btn" type="button" style="color:var(--err);padding:4px 8px;" data-filename="${escapeHtml(f.filename)}">${icon("trash", 13)} Delete</button>
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll(".disk-del-btn").forEach((btn) => {
      btn.addEventListener("click", () => deleteDiskFile(btn.dataset.filename));
    });
  } catch (_) {}
}

function renderThroughputSpark() {
  const sparkEl = document.getElementById("diagSpark");
  if (sparkEl) sparkEl.innerHTML = renderSparkline(tpsHistory);
}

async function loadDiagnostics() {
  if (!appUpdateState) checkAppUpdateStatus(false);
  const box = document.getElementById("diagLive");
  const gaugesEl = document.getElementById("diagGauges");
  try {
    const res = await apiFetch("/api/diagnostics");
    const d = await res.json();
    const n = d.node;
    const ramPct = n.ram_total_gb ? (n.ram_used_gb / n.ram_total_gb) * 100 : 0;

    if (gaugesEl) {
      const gauges = [
        renderRadialGauge({
          label: "CPU Load",
          pct: n.cpu_pct,
          valueText: `${n.cpu_pct}%`,
          subText: `${n.disk_free_gb} GB free disk`,
          color: "var(--accent-2)",
        }),
        renderRadialGauge({
          label: "System RAM",
          pct: ramPct,
          valueText: `${n.ram_used_gb}/${n.ram_total_gb} GB`,
          subText: "Unified / Host",
          color: "var(--accent)",
        }),
      ];
      if (n.gpus && n.gpus.length) {
        const g = n.gpus[0];
        const vramPct = g.vram_total_gb ? (g.vram_used_gb / g.vram_total_gb) * 100 : 0;
        gauges.push(
          renderRadialGauge({
            label: "GPU VRAM",
            pct: vramPct,
            valueText: `${g.vram_used_gb}/${g.vram_total_gb} GB`,
            subText: g.temp_c != null ? `${g.temp_c}°C` : "Active GPU",
            color: vramPct > 88 ? "var(--warn)" : "var(--accent)",
          })
        );
        if (g.util_pct != null) {
          gauges.push(
            renderRadialGauge({
              label: "GPU Compute",
              pct: g.util_pct,
              valueText: `${g.util_pct}%`,
              subText: g.temp_c != null ? `Temp ${g.temp_c}°C` : "",
              color: "#38bdf8",
            })
          );
        }
      }
      gaugesEl.innerHTML = gauges.join("");
    }
    renderThroughputSpark();

    let html = "";
    if (d.loaded_models && d.loaded_models.length) {
      html += `<div style="font-size:0.78rem;color:var(--muted);margin-top:6px;">Loaded in local VRAM: <strong>${escapeHtml(d.loaded_models.join(", "))}</strong></div>`;
    } else {
      html += `<div style="font-size:0.78rem;color:var(--muted);margin-top:6px;">No models currently pinned in local VRAM (lazy-loads on first prompt).</div>`;
    }
    box.innerHTML = html;

    const meshDiagEl = document.getElementById("meshDiagSection");
    if (meshDiagEl && Array.isArray(d.mesh_nodes) && d.mesh_nodes.length) {
      const sum = d.mesh_summary || {};
      const summaryHtml = `
        <div style="padding:10px 12px;border-radius:10px;background:var(--surface-2);border:1px solid var(--border);margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
            <strong style="font-size:0.82rem;">Entire Mesh Hardware Telemetry</strong>
            <span style="font-size:0.72rem;color:var(--accent);font-weight:700;">${num(sum.online_nodes, "1")}/${num(sum.total_nodes, "1")} online · Target: ${escapeHtml(sum.preferred_node || "auto")}</span>
          </div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.75rem;color:var(--muted);">
            <span>Combined VRAM: <strong>${num(sum.used_vram_gb, "0")} / ${num(sum.total_vram_gb, "0")} GB</strong></span>
            <span>Combined RAM: <strong>${num(sum.total_ram_gb, "0")} GB</strong></span>
          </div>
        </div>
      `;
      const cardsHtml = d.mesh_nodes
        .map((node) => {
          const gpuStr =
            node.gpus && node.gpus.length
              ? node.gpus
                  .map(
                    (g) =>
                      `${escapeHtml(g.name)} (${num(g.vram_used_gb)}/${num(g.vram_total_gb)} GB${g.temp_c != null ? ` · ${num(g.temp_c)}°C` : ""}${g.util_pct != null ? ` · ${num(g.util_pct)}%` : ""})`
                  )
                  .join(", ")
              : "CPU / Unified Memory";
          const ramStr =
            node.ram_total_gb != null ? `${num(node.ram_used_gb)}/${num(node.ram_total_gb)} GB RAM` : "RAM n/a";
          const cpuStr = node.cpu_pct != null ? `CPU ${num(node.cpu_pct)}%` : "";
          const modelsStr =
            node.loaded_models && node.loaded_models.length
              ? `Loaded: ${escapeHtml(node.loaded_models.join(", "))}`
              : "Idle (0 loaded)";
          return `
            <div class="mesh-row" style="align-items:flex-start;margin-bottom:6px;">
              <div style="min-width:0;flex:1;">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                  <strong>${escapeHtml(node.name)}</strong>
                  <span style="font-size:0.68rem;color:var(--muted);">${node.is_local ? "[local]" : `[${escapeHtml(node.url)}]`}</span>
                </div>
                <div style="font-size:0.73rem;color:var(--text);margin-top:2px;">${gpuStr}</div>
                <div style="font-size:0.71rem;color:var(--muted);margin-top:2px;">${[cpuStr, ramStr, modelsStr].filter(Boolean).join(" · ")}</div>
              </div>
              <span style="color:${node.online ? "var(--ok)" : "var(--err)"};font-weight:700;font-size:0.74rem;white-space:nowrap;">
                ${node.online ? (node.is_local ? "● Local" : `● ${num(node.latency_ms)} ms`) : "○ Offline"}
              </span>
            </div>
          `;
        })
        .join("");
      meshDiagEl.innerHTML = summaryHtml + cardsHtml;
    }
  } catch (_) {}
}

const activeTargetPill = document.getElementById("activeTargetPill");
if (activeTargetPill) {
  activeTargetPill.addEventListener("click", () => openModal("mesh"));
}

function updateActiveTargetPill(meshData = null) {
  if (!activeTargetPill) return;
  const hw = lastSystemData?.hardware;
  const localGpu = hw?.gpus?.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : hw ? `CPU · T${hw.tier}` : "Local";
  const localCoder = (lastSystemData?.specialists || []).find((s) => s.role === "coder");
  const localModel = localCoder ? localCoder.name : "";
  const pref = meshData?.preferred_node || "auto";
  const onlinePeers = (meshData?.peers || []).filter((p) => p.online);

  if (pref !== "auto" && pref !== "local") {
    const forced = onlinePeers.find((p) => p.name.toLowerCase() === pref.toLowerCase());
    if (forced) {
      activeTargetPill.innerHTML = `<span style="color:var(--ok);">●</span> <span>Mesh → ${escapeHtml(forced.name)} (${escapeHtml(forced.tier_label || "Remote")})</span>`;
      activeTargetPill.style.borderColor = "var(--accent)";
      return;
    }
    activeTargetPill.innerHTML = `<span style="color:var(--warn);">●</span> <span>${escapeHtml(pref)} offline → Local (${escapeHtml(localGpu)})</span>`;
    activeTargetPill.style.borderColor = "";
    return;
  }

  if (pref === "auto" && onlinePeers.length) {
    const localTier = hw?.tier ?? 0;
    const better = onlinePeers.find(
      (p) =>
        (p.tier_level ?? 0) > localTier ||
        ((p.tier_level ?? 0) === localTier && ((p.vram_free_gb || 0) >= 8 || (p.loaded_roles || []).length > 0))
    );
    if (better) {
      activeTargetPill.innerHTML = `<span style="color:var(--ok);">●</span> <span>Mesh Auto → ${escapeHtml(better.name)}</span>`;
      activeTargetPill.style.borderColor = "var(--accent)";
      return;
    }
  }

  activeTargetPill.innerHTML = `<span style="color:var(--accent);">●</span> <span>Local · ${escapeHtml(localGpu)}${localModel ? ` · ${escapeHtml(localModel)}` : ""}</span>`;
  activeTargetPill.style.borderColor = "";
}

async function loadMeshInfo() {
  const box = document.getElementById("meshList");
  const topoEl = document.getElementById("meshTopology");
  try {
    const res = await apiFetch("/api/mesh");
    const data = await res.json();
    updateActiveTargetPill(data);
    if (topoEl) {
      const hw = lastSystemData?.hardware;
      const localLabel = hw?.gpus?.length
        ? hw.gpus[0].name.replace("NVIDIA GeForce ", "")
        : hw
          ? `CPU · Tier ${hw.tier}`
          : "Local Node";
      topoEl.innerHTML = renderMeshTopology(localLabel, data.peers || []);
    }
    const advisorEl = document.getElementById("meshAdvisorCard");
    if (advisorEl && data.advice) {
      const a = data.advice;
      const curTier = lastSystemData?.hardware?.tier;
      const showApplyTier = typeof curTier === "number" && a.recommended_tier !== curTier;
      const modelsHtml = (a.recommended_models || []).length
        ? `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">${a.recommended_models
            .map((m) => `<span style="font-size:0.7rem;padding:2px 7px;border-radius:999px;background:var(--surface-2);border:1px solid var(--border);color:var(--text);">${escapeHtml(m)}</span>`)
            .join("")}</div>`
        : "";
      const cmdHtml = a.suggested_command
        ? `<div style="margin-top:7px;padding:6px 8px;border-radius:8px;background:var(--surface-1);border:1px solid var(--border);font-family:monospace;font-size:0.72rem;word-break:break-all;">${escapeHtml(a.suggested_command)}</div>`
        : "";
      const applyBtnHtml = showApplyTier
        ? `<button id="applyRecommendedTierBtn" class="btn-pull" type="button" style="padding:4px 10px;font-size:0.74rem;">Apply Tier ${a.recommended_tier}</button>`
        : "";
      advisorEl.style.display = "block";
      advisorEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;padding:2px 7px;border-radius:999px;background:rgba(16,185,129,0.2);color:var(--accent);">${escapeHtml(a.mode_label)}</span>
            <span style="font-size:0.72rem;color:var(--muted);">Mesh memory: <strong>~${num(a.combined_memory_gb)} GB</strong></span>
          </div>
          ${applyBtnHtml}
        </div>
        <div style="font-weight:700;color:var(--text);margin-bottom:3px;">${escapeHtml(a.headline)}</div>
        <div style="font-size:0.75rem;color:var(--muted);line-height:1.45;">${escapeHtml(a.rationale)}</div>
        ${modelsHtml}
        ${cmdHtml}
      `;
      const applyBtn = document.getElementById("applyRecommendedTierBtn");
      if (applyBtn) {
        applyBtn.addEventListener("click", async () => {
          const r = await apiFetch("/api/tier", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ tier: a.recommended_tier }),
          });
          if (r.ok) {
            const sysData = await r.json();
            applySystemData(sysData);
            showToast(`Switched to ${sysData.hardware.tier_label}`);
            loadMeshInfo();
          }
        });
      }
    }
    loadRpcStatus();
    const targetSel = document.getElementById("meshTargetSelect");
    if (targetSel) {
      const curPref = data.preferred_node || "auto";
      const opts = [
        `<option value="auto">Auto (Best in Mesh)</option>`,
        `<option value="local">This Device Only (Local)</option>`,
        ...(data.peers || []).map(
          (p) =>
            `<option value="${escapeHtml(p.name)}">Force: ${escapeHtml(p.name)} (${p.online ? `${p.latency_ms} ms` : "offline"})</option>`
        ),
      ];
      targetSel.innerHTML = opts.join("");
      targetSel.value = curPref;
    }
    if (!data.enabled || !data.peers.length) {
      box.innerHTML = `<div style="font-size:0.8rem;color:var(--muted);">Single-node mode active.<br/>Click <strong>Scan LAN / Tailscale</strong> or add a Tailscale / Ollama / PAIR peer URL below.</div>`;
      return;
    }
    box.innerHTML = data.peers
      .map((p) => {
        const warm = p.loaded_roles && p.loaded_roles.length ? ` · warm: ${escapeHtml(p.loaded_roles.join(", "))}` : "";
        const jobs = p.online ? ` · jobs: ${num(p.active_jobs, "0")}` : "";
        return `
      <div class="mesh-row">
        <div>
          <strong>${escapeHtml(p.name)}</strong> <span style="font-size:0.7rem;color:var(--accent);">[${escapeHtml(p.engine || "localmesh")}]</span>
          <div style="font-size:0.72rem;color:var(--muted);">${escapeHtml(p.url)}${warm}${jobs}</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <span style="color:${p.online ? "var(--ok)" : "var(--err)"};font-weight:700;font-size:0.78rem;">
            ${p.online ? `● ${num(p.latency_ms)} ms` : "○ Offline"}
          </span>
          <button class="btn-ghost btn-remove-peer" type="button" data-peer-name="${escapeHtml(p.name)}" title="Remove peer" style="padding:2px 7px;font-size:0.74rem;">×</button>
        </div>
      </div>`;
      })
      .join("");
    box.querySelectorAll(".btn-remove-peer").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pname = btn.dataset.peerName;
        if (!pname) return;
        const r = await apiFetch(`/api/mesh/peers/${encodeURIComponent(pname)}`, { method: "DELETE" });
        if (r.ok) {
          showToast(`Removed peer: ${pname}`);
          loadMeshInfo();
        }
      });
    });
  } catch (_) {}
}

const scanLanBtn = document.getElementById("scanLanBtn");
const pairPinBtn = document.getElementById("pairPinBtn");
const pairPinBox = document.getElementById("pairPinBox");
const lanDiscoveredList = document.getElementById("lanDiscoveredList");
const addPeerForm = document.getElementById("addPeerForm");
const peerUrlInput = document.getElementById("peerUrlInput");
const peerEngineSelect = document.getElementById("peerEngineSelect");

if (scanLanBtn) {
  scanLanBtn.addEventListener("click", async () => {
    scanLanBtn.disabled = true;
    scanLanBtn.textContent = "Scanning...";
    try {
      const res = await apiFetch("/api/mesh/discover");
      const data = await res.json();
      const items = data.discovered || [];
      if (!items.length) {
        lanDiscoveredList.innerHTML = `<div style="font-size:0.76rem;color:var(--muted);">No LAN peers found. Make sure the remote node runs with <code>--host 0.0.0.0</code>.</div>`;
      } else {
        lanDiscoveredList.innerHTML = items
          .map(
            (d) => `
          <div class="mesh-row">
            <div><strong>${escapeHtml(d.name)}</strong><div style="font-size:0.72rem;color:var(--muted);">${escapeHtml(d.url)} · ${escapeHtml(d.tier_label || "Tier " + d.tier)}</div></div>
            <button class="btn-pull lan-connect-btn" type="button" data-name="${escapeHtml(d.name)}" data-url="${escapeHtml(d.url)}" data-tier="${num(d.tier, "")}">Connect</button>
          </div>`
          )
          .join("");
        lanDiscoveredList.querySelectorAll(".lan-connect-btn").forEach((btn) => {
          btn.addEventListener("click", async () => {
            await apiFetch("/api/mesh/peers", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                name: btn.dataset.name,
                url: btn.dataset.url,
                tier: Number(btn.dataset.tier || 2),
                engine: "localmesh",
              }),
            });
            showToast(`Connected peer: ${btn.dataset.name}`);
            loadMeshInfo();
          });
        });
      }
    } catch (err) {
      showToast("LAN scan error: " + err);
    } finally {
      scanLanBtn.disabled = false;
      scanLanBtn.innerHTML = `${icon("search", 14)} Scan LAN`;
    }
  });
}

if (pairPinBtn) {
  pairPinBtn.addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/mesh/pair/start", { method: "POST" });
      const d = await res.json();
      pairPinBox.style.display = "block";
      pairPinBox.innerHTML = `Pairing PIN for <strong>${escapeHtml(d.node_name)}</strong>: <code style="font-size:1.05rem;font-weight:800;color:var(--accent);">${escapeHtml(d.pin)}</code> (valid 2 min, 5 attempts).<br/><span style="color:var(--muted);font-size:0.74rem;">On the other device: Mesh → enter this node's URL + PIN → Add Peer.</span>`;
    } catch (err) {
      showToast("Pairing error: " + err);
    }
  });
}

const peerModelInput = document.getElementById("peerModelInput");
const peerApiKeyInput = document.getElementById("peerApiKeyInput");
const peerPinInputEl = document.getElementById("peerPinInput");
function syncPeerEngineFields() {
  const isOpenAI = peerEngineSelect && peerEngineSelect.value === "openai";
  if (peerModelInput) peerModelInput.style.display = isOpenAI ? "" : "none";
  if (peerApiKeyInput) peerApiKeyInput.style.display = isOpenAI ? "" : "none";
  if (peerPinInputEl) peerPinInputEl.style.display = isOpenAI ? "none" : "";
}
if (peerEngineSelect) {
  peerEngineSelect.addEventListener("change", syncPeerEngineFields);
  syncPeerEngineFields();
}

if (addPeerForm) {
  addPeerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = peerUrlInput.value.trim();
    if (!url) return;
    const engine = peerEngineSelect.value;
    const pinEl = document.getElementById("peerPinInput");
    const pin = pinEl ? pinEl.value.trim() : "";
    const name = url.replace(/^https?:\/\//, "").split(":")[0] || "mesh-peer";
    let res;
    if (pin && engine === "localmesh") {
      res = await apiFetch("/api/mesh/pair/join", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, pin, tier: 2 }),
      });
    } else {
      res = await apiFetch("/api/mesh/peers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPeerPayload(name, url, engine)),
      });
    }
    if (res.ok) {
      const data = await res.json().catch(() => ({}));
      peerUrlInput.value = "";
      if (pinEl) pinEl.value = "";
      if (peerModelInput) peerModelInput.value = "";
      if (peerApiKeyInput) peerApiKeyInput.value = "";
      const shown = data?.peer?.name || name;
      showToast(pin ? `Paired with ${shown}` : `Added peer: ${shown}`);
      loadMeshInfo();
    } else {
      showToast("Could not add peer: " + (await errorMessage(res)));
    }
  });
}

const meshTargetSelect = document.getElementById("meshTargetSelect");
if (meshTargetSelect) {
  meshTargetSelect.addEventListener("change", async () => {
    const pref = meshTargetSelect.value || "auto";
    try {
      const res = await apiFetch("/api/mesh/preference", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preferred_node: pref }),
      });
      if (res.ok) {
        const lbl = pref === "auto" ? "Auto (Best in Mesh)" : pref === "local" ? "This Device Only" : `Force: ${pref}`;
        showToast(`Execution target saved: ${lbl}`);
        loadMeshInfo();
      }
    } catch (err) {
      showToast("Could not save target preference: " + err);
    }
  });
}

const rpcWorkersInput = document.getElementById("rpcWorkersInput");
const saveRpcWorkersBtn = document.getElementById("saveRpcWorkersBtn");
const rpcStatusBadge = document.getElementById("rpcStatusBadge");

async function loadRpcStatus() {
  if (!rpcWorkersInput || !rpcStatusBadge) return;
  try {
    const res = await apiFetch("/api/mesh/rpc");
    if (!res.ok) return;
    const d = await res.json();
    const workers = d.workers || [];
    rpcWorkersInput.value = workers.join(", ");
    if (workers.length) {
      rpcStatusBadge.textContent = d.supported ? `${workers.length} worker(s) active` : `${workers.length} set (engine lacks --rpc)`;
      rpcStatusBadge.style.color = d.supported ? "var(--accent)" : "var(--warn)";
    } else {
      rpcStatusBadge.textContent = d.supported ? "Ready (Off)" : "Off (build llama.cpp with GGML_RPC=ON)";
      rpcStatusBadge.style.color = "var(--muted)";
    }
  } catch (_) {}
}

if (saveRpcWorkersBtn && rpcWorkersInput) {
  saveRpcWorkersBtn.addEventListener("click", async () => {
    const workers = rpcWorkersInput.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await apiFetch("/api/mesh/rpc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workers }),
      });
      if (res.ok) {
        await loadMeshInfo();
        showToast(workers.length ? `LAN RPC pool updated (${workers.length} worker)` : "LAN RPC pool disabled");
      } else {
        showToast("Could not update RPC workers");
      }
    } catch (err) {
      showToast("RPC update error: " + err);
    }
  });
}

tierSelect.addEventListener("change", async () => {
  const val = tierSelect.value;
  const tier = val === "auto" ? null : Number(val);
  const res = await apiFetch("/api/tier", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tier }),
  });
  const data = await res.json();
  applySystemData(data);
  showToast(`Active profile: ${data.hardware.tier_label}`);
});

contextPresetSelect.addEventListener("change", async () => {
  const preset = contextPresetSelect.value;
  const res = await apiFetch("/api/context", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset }),
  });
  const data = await res.json();
  applySystemData(data);
  showToast(`Context window updated: ${preset}`);
});

unloadVramBtn.addEventListener("click", async () => {
  await apiFetch("/api/pool/unload", { method: "POST" });
  await loadDiagnostics();
  showToast("VRAM / RAM cleared");
});

const updateAppBtn = document.getElementById("updateAppBtn");
let appUpdateState = null;

async function checkAppUpdateStatus(notifyIfUpToDate = false) {
  if (!updateAppBtn) return null;
  try {
    const res = await apiFetch("/api/app/update");
    if (!res.ok) return null;
    const d = await res.json();
    appUpdateState = d;
    if (d.update_available) {
      updateAppBtn.innerHTML = `${icon("download", 14)} Update App (${escapeHtml(d.latest_commit || "new")})`;
      updateAppBtn.style.borderColor = "var(--accent)";
      updateAppBtn.style.color = "var(--accent)";
    } else {
      updateAppBtn.innerHTML = `${icon("check", 14)} Up to date (${escapeHtml(d.installed_commit || "ok")})`;
      updateAppBtn.style.borderColor = "";
      updateAppBtn.style.color = "";
      if (notifyIfUpToDate) showToast(d.message || "LocalMesh is up to date");
    }
    return d;
  } catch (_) {
    return null;
  }
}

if (updateAppBtn) {
  updateAppBtn.addEventListener("click", async () => {
    updateAppBtn.disabled = true;
    try {
      const status = appUpdateState?.update_available ? appUpdateState : await checkAppUpdateStatus(true);
      if (!status || !status.update_available) return;
      updateAppBtn.textContent = "Updating app...";
      showToast("Pulling latest LocalMesh update...");
      const res = await apiFetch("/api/app/update", { method: "POST" });
      const d = await res.json();
      if (res.ok) {
        showToast(d.message || "LocalMesh updated! Restart the server to apply.");
        appUpdateState = { ...status, update_available: false, installed_commit: d.current_commit || status.latest_commit };
        updateAppBtn.innerHTML = `${icon("check", 14)} Restart to apply (${escapeHtml(d.current_commit || "new")})`;
      } else {
        showToast(d.detail || "App update failed");
      }
    } catch (err) {
      showToast("App update error: " + err);
    } finally {
      updateAppBtn.disabled = false;
    }
  });
}

if (updateEngineBtn) {
  updateEngineBtn.addEventListener("click", async () => {
    updateEngineBtn.disabled = true;
    updateEngineBtn.textContent = "Updating...";
    showToast("Downloading latest llama.cpp engine...");
    try {
      const res = await apiFetch("/api/engine/update", { method: "POST" });
      const d = await res.json();
      if (res.ok) {
        showToast(`Engine updated (${d.release_tag || "latest"})`);
        await loadSystemInfo();
      } else {
        showToast(d.detail || "Engine update failed");
      }
    } catch (err) {
      showToast("Engine update error: " + err);
    } finally {
      updateEngineBtn.disabled = false;
      updateEngineBtn.innerHTML = `${icon("download", 14)} Update Engine`;
    }
  });
}

function renderConnectSnippets() {
  const box = document.getElementById("connectCards");
  if (!box) return;
  const base = window.location.origin;
  const key = getToken() || "localmesh";
  const items = [
    {
      title: "Claude Code (Anthropic Messages API)",
      sub: "Local backend for Claude Code: tools, streaming and full history go to your local coder model. Agents send ~20K-token prompts — set Context to Extended (64K) first.",
      code: `export ANTHROPIC_BASE_URL="${base}"\nexport ANTHROPIC_AUTH_TOKEN="${key}"\nexport ANTHROPIC_MODEL="localmesh-coder"\nexport ANTHROPIC_SMALL_FAST_MODEL="localmesh-coder"\nclaude`,
    },
    {
      title: "Cline / Continue / Cursor (OpenAI API)",
      sub: "Use localmesh-coder for agents (tools + full history). localmesh-auto runs the multi-specialist pipeline for single questions.",
      code: `{\n  "provider": "openai",\n  "apiBase": "${base}/v1",\n  "apiKey": "${key}",\n  "model": "localmesh-coder"\n}`,
    },
    {
      title: "MCP Server (Claude Desktop / Agent Tools)",
      sub: "Expose LocalMesh specialists and local Knowledge Base as MCP tools",
      code: `{\n  "mcpServers": {\n    "localmesh": {\n      "command": "localmesh",\n      "args": ["mcp"]\n    }\n  }\n}`,
    },
    {
      title: "Mobile App (True HTTPS PWA via Tailscale Serve)",
      sub: "Android Chrome & iOS Safari require HTTPS for Install App (PWA). Run once on your PC, then open the https://...ts.net URL on your phone:",
      code: `tailscale serve --bg 8000`,
    },
  ];
  box.innerHTML = items
    .map(
      (it, idx) => `
      <div class="spec-item" style="gap:6px;">
        <div class="spec-top">
          <strong style="font-size:0.82rem;">${escapeHtml(it.title)}</strong>
          <button class="btn-ghost connect-copy-btn" type="button" data-idx="${idx}" style="padding:3px 8px;">${icon("copy", 12)} Copy</button>
        </div>
        <div style="font-size:0.72rem;color:var(--muted);">${escapeHtml(it.sub)}</div>
        <pre style="margin:2px 0 0;padding:8px 10px;border-radius:8px;background:var(--bg);border:1px solid var(--border);font-size:0.73rem;overflow-x:auto;color:var(--text);"><code>${escapeHtml(it.code)}</code></pre>
      </div>`
    )
    .join("");
  box.querySelectorAll(".connect-copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = items[Number(btn.dataset.idx)]?.code || "";
      copyText(code).then((ok) => showToast(ok ? "Configuration copied to clipboard" : "Copy failed: clipboard unavailable"));
    });
  });
}
renderConnectSnippets();

// Sessions
function renderSessions(filter = "") {
  const q = filter.trim().toLowerCase();
  const list = q ? allSessions.filter((s) => s.title.toLowerCase().includes(q)) : allSessions;
  if (!list.length) {
    sessionListEl.innerHTML = `<div style="padding:10px;font-size:0.76rem;color:var(--muted);">No conversations yet.</div>`;
    return;
  }
  sessionListEl.innerHTML = "";
  list.forEach((s) => {
    const row = document.createElement("div");
    row.className = "session-item" + (s.session_id === sessionId ? " active" : "");
    row.innerHTML = `
      <span class="session-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
      <span class="session-count">${s.message_count}</span>
      <button class="session-del" type="button" title="Delete chat">${icon("trash", 13)}</button>
    `;
    row.setAttribute("role", "button");
    row.tabIndex = 0;
    row.addEventListener("click", () => restoreSession(s.session_id));
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        restoreSession(s.session_id);
      }
    });
    row.querySelector(".session-del").setAttribute("aria-label", `Delete chat: ${s.title}`);
    row.querySelector(".session-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      if (s.session_id === sessionId && guardRunActive()) return;
      if (!window.confirm(t(`Delete the chat "${s.title}"? This cannot be undone.`))) return;
      await apiFetch(`/api/sessions/${encodeURIComponent(s.session_id)}`, { method: "DELETE" });
      if (s.session_id === sessionId) startNewChat(false);
      await loadSessions();
      showToast("Chat deleted");
    });
    sessionListEl.appendChild(row);
  });
}

sessionSearchEl.addEventListener("input", () => renderSessions(sessionSearchEl.value));

async function loadSessions() {
  try {
    const res = await apiFetch("/api/sessions");
    const data = await res.json();
    allSessions = data.sessions || [];
    renderSessions(sessionSearchEl.value);
  } catch (_) {}
}

async function restoreSession(sid) {
  if (sid !== sessionId && guardRunActive()) return;
  const res = await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`);
  if (!res.ok) return;
  const data = await res.json();
  sessionId = data.session_id;
  profileSelect.value = data.profile || "general";
  attachedFiles = data.attached_files || [];
  renderAttachments();
  canvas.clear();

  feedInner.querySelectorAll(".msg").forEach((m) => m.remove());
  chatTranscript = (data.messages || []).map((m) => ({ role: m.role, content: m.content }));
  setEmptyState(data.messages.length ? "none" : "block");

  // restored turns get the same message cards (and actions) as live ones
  let lastPrompt = "";
  data.messages.forEach((m) => {
    if (m.role === "user") {
      lastPrompt = m.content;
      feedInner.appendChild(createUserMessage(m.content));
      return;
    }
    const card = createBotMessageCard(lastPrompt);
    card.botEl.querySelector(".status-ribbon")?.remove();
    card.timeline.remove();
    card.telemetryEl.remove();
    card.answerEl.style.color = "";
    card.answerEl.appendChild(renderMarkdown(m.content, showToast));
    card.setFinal(m.content);
    if (m.artifacts && m.artifacts.length) {
      canvas.register(m.artifacts, false);
      appendArtifactCards(card.answerEl, m.artifacts);
    }
    feedInner.appendChild(card.botEl);
  });
  appShell.classList.remove("mobile-drawer-open");
  renderSessions(sessionSearchEl.value);
  rememberSession(sid);
  await restoreLibraryItems(sid);
}

// -- the last chat comes back after a reload; images, videos and parts of a chat come back from the library --
const LAST_SESSION_KEY = "lm_last_session";
function rememberSession(sid) {
  try { localStorage.setItem(LAST_SESSION_KEY, sid || ""); } catch (_) {}
}
function lastSession() {
  try { return localStorage.getItem(LAST_SESSION_KEY) || ""; } catch (_) { return ""; }
}

async function restoreLibraryItems(sid) {
  let items = [];
  try {
    const res = await apiFetch(`/api/library?session_id=${encodeURIComponent(sid)}&limit=100`);
    if (res.ok) items = (await res.json()).items || [];
  } catch (_) { return; }
  items.reverse().forEach((item) => feedInner.appendChild(renderLibraryItem(item)));
  if (items.length) scrollFeedToBottom(true);
}

function renderLibraryItem(item) {
  const el = document.createElement("div");
  el.className = "msg";
  const label = { image: t("Image"), video: t("Video"), part: t("Printable part") }[item.kind] || item.kind;
  el.innerHTML = `<div class="msg-label"><span>LocalMesh · ${escapeHtml(label)}</span></div><div class="answer"><div class="lib-prompt"></div><div class="lib-media"></div></div>`;
  el.querySelector(".lib-prompt").textContent = item.prompt || "";
  const box = el.querySelector(".lib-media");
  const fileUrl = (name) => `/api/library/${encodeURIComponent(item.id)}/files/${encodeURIComponent(name)}`;
  const load = async (name) => URL.createObjectURL(await (await apiFetch(fileUrl(name))).blob());
  if (item.kind === "image" && item.files.includes("image.png")) {
    const img = document.createElement("img");
    img.className = "gen-image";
    img.alt = item.prompt || "";
    load("image.png").then((u) => (img.src = u)).catch(() => {});
    box.appendChild(img);
  } else if (item.kind === "video" && item.files.includes("video.mp4")) {
    const v = document.createElement("video");
    v.controls = true;
    v.playsInline = true;
    v.className = "gen-video";
    load("video.mp4").then((u) => (v.src = u)).catch(() => {});
    box.appendChild(v);
  } else {
    for (const name of item.files) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "msg-act-btn";
      b.textContent = `${t("Download")} ${name}`;
      b.addEventListener("click", async () => {
        const a = document.createElement("a");
        a.href = await load(name);
        a.download = name;
        a.click();
      });
      box.appendChild(b);
    }
  }
  return el;
}

function createUserMessage(text) {
  const userEl = document.createElement("div");
  userEl.className = "msg user";
  userEl.innerHTML = `<div class="msg-label"><span>You</span><span class="msg-actions"><button class="msg-act-btn edit-msg-btn" type="button" title="Edit and resend" aria-label="Edit and resend">${icon("edit", 12)}<span class="lbl"> Edit</span></button></span></div><div class="user-text">${escapeHtml(text)}</div>`;
  userEl.querySelector(".edit-msg-btn").addEventListener("click", () => {
    promptInput.value = text;
    promptInput.focus();
  });
  return userEl;
}

async function startNewChat(notify = true) {
  if (notify && guardRunActive()) return;
  sessionId = "sess-" + Math.random().toString(36).slice(2, 10);
  attachedFiles = [];
  chatTranscript = [];
  renderAttachments();
  canvas.clear();
  ctxPctEl.textContent = "0%";
  feedInner.querySelectorAll(".msg").forEach((m) => m.remove());
  setEmptyState("block");
  appShell.classList.remove("mobile-drawer-open");
  renderSessions(sessionSearchEl.value);
  rememberSession("");
  if (notify) showToast("Started new chat");
}
newChatBtn.addEventListener("click", () => startNewChat(true));

// Attachments
function renderAttachments() {
  attachmentsEl.innerHTML = "";
  attachedFiles.forEach((f) => {
    const chip = document.createElement("span");
    chip.className = "att-chip";
    chip.innerHTML = `${icon("file", 13)} <span>${escapeHtml(f.name)} (${(f.size / 1024).toFixed(1)} KB)</span>`;
    attachmentsEl.appendChild(chip);
  });
}

async function resizeImageToBase64(file, maxDim = 1024) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      let { width, height } = img;
      if (width > maxDim || height > maxDim) {
        const scale = maxDim / Math.max(width, height);
        width = Math.max(1, Math.round(width * scale));
        height = Math.max(1, Math.round(height * scale));
      }
      const c = document.createElement("canvas");
      c.width = width;
      c.height = height;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0, width, height);
      const dataUrl = c.toDataURL("image/jpeg", 0.86);
      const b64 = dataUrl.split(",")[1] || "";
      const safeName = file.name.replace(/\.(png|webp|gif|jpeg|jpg)$/i, ".jpg");
      resolve({ b64, filename: safeName.endsWith(".jpg") ? safeName : `${safeName}.jpg` });
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

async function uploadFileObj(file) {
  if (!file) return;
  const lower = file.name.toLowerCase();
  const isImage =
    lower.endsWith(".png") ||
    lower.endsWith(".jpg") ||
    lower.endsWith(".jpeg") ||
    lower.endsWith(".webp") ||
    lower.endsWith(".gif");
  const isBinary = lower.endsWith(".pdf") || lower.endsWith(".xlsx") || isImage;
  try {
    let res;
    let uploadName = file.name;
    if (isImage) {
      // Resize Retina / high-res images to max 1024px so Vision models stay fast and within ctx_size
      const resized = await resizeImageToBase64(file, 1024);
      uploadName = resized.filename;
      res = await apiFetch("/api/upload/binary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, filename: uploadName, content_base64: resized.b64 }),
      });
    } else if (isBinary) {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binStr = "";
      for (let i = 0; i < bytes.length; i++) binStr += String.fromCharCode(bytes[i]);
      res = await apiFetch("/api/upload/binary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, filename: uploadName, content_base64: btoa(binStr) }),
      });
    } else {
      res = await apiFetch("/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, filename: uploadName, content: await file.text() }),
      });
    }
    if (!res.ok) {
      const err = await res.json();
      showToast(err.detail || "File upload error.");
      return;
    }
    const upData = await res.json();
    attachedFiles = attachedFiles.filter((f) => f.name !== uploadName);
    attachedFiles.push({ name: uploadName, size: file.size });
    renderAttachments();
    if (upData.ui_artifact) canvas.register([upData.ui_artifact], true);
    showToast(`Attached locally: ${uploadName}`);
  } catch (err) {
    showToast("Error reading file: " + err);
  }
}

attachBtn.addEventListener("click", () => {
  setToolsPopoverOpen(false);
  fileInput.click();
});
fileInput.addEventListener("change", async () => {
  await uploadFileObj(fileInput.files[0]);
  fileInput.value = "";
});
composer.addEventListener("dragover", (e) => {
  e.preventDefault();
  composer.classList.add("dragover");
});
composer.addEventListener("dragleave", () => composer.classList.remove("dragover"));
composer.addEventListener("drop", async (e) => {
  e.preventDefault();
  composer.classList.remove("dragover");
  if (e.dataTransfer.files.length) await uploadFileObj(e.dataTransfer.files[0]);
});

compactBtn.addEventListener("click", async () => {
  setToolsPopoverOpen(false);
  const res = await apiFetch("/api/session/compact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  const d = await res.json();
  showToast(`Context compacted (${d.compacted_turns} turns summarized)`);
});

function appendArtifactCards(container, artifacts) {
  const wrap = document.createElement("div");
  wrap.className = "artifact-cards";
  artifacts.forEach((art) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "artifact-card-btn";
    btn.innerHTML = `${ARTIFACT_ICONS[art.kind] || icon("file", 14)} <span>${escapeHtml(art.title)}</span> <span class="sub">${escapeHtml(art.filename)} →</span>`;
    btn.addEventListener("click", () => {
      canvas.viewMode = "preview";
      canvas.open(art.id);
    });
    wrap.appendChild(btn);
  });
  container.appendChild(wrap);
}

function setRunningButton(running) {
  if (running) {
    sendBtn.innerHTML = `${icon("stop", 14)} Stop`;
    sendBtn.classList.add("stop-mode");
    sendBtn.type = "button";
  } else {
    sendBtn.innerHTML = icon("send", 16);
    sendBtn.classList.remove("stop-mode");
    sendBtn.type = "submit";
  }
}

let wakeLockSentinel = null;
async function acquireWakeLock() {
  try {
    if ("wakeLock" in navigator && !wakeLockSentinel) {
      wakeLockSentinel = await navigator.wakeLock.request("screen");
      wakeLockSentinel.addEventListener("release", () => {
        wakeLockSentinel = null;
      });
    }
  } catch (_) {}
}
async function releaseWakeLock() {
  try {
    if (wakeLockSentinel) {
      await wakeLockSentinel.release();
      wakeLockSentinel = null;
    }
  } catch (_) {}
}

function createBotMessageCard(promptText) {
  const botEl = document.createElement("div");
  botEl.className = "msg";
  botEl.innerHTML = `
    <div class="msg-label">
      <span>LocalMesh</span>
      <span class="msg-actions">
        <button class="msg-act-btn regen-msg-btn" type="button" title="Regenerate response" aria-label="Regenerate response">${icon("refresh", 12)}<span class="lbl"> Regenerate</span></button>
        <button class="msg-act-btn speak-msg-btn" type="button" title="Read response aloud" aria-label="Read response aloud">${icon("volume", 12)}<span class="lbl"> Speak</span></button>
        <button class="msg-act-btn copy-msg-btn" type="button" title="Copy response" aria-label="Copy response">${icon("copy", 12)}<span class="lbl"> Copy</span></button>
      </span>
    </div>
    <div class="status-ribbon">
      <div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text">Starting local AI team...</span></div>
      <div class="shimmer-bar"></div>
    </div>
    <div class="timeline nerd-flex"></div>
    <div class="answer" style="color:var(--muted);"></div>
    <div class="telemetry"></div>
  `;
  let finalAnswerText = "";
  botEl.querySelector(".regen-msg-btn").addEventListener("click", async () => {
    if (sendBtn.classList.contains("stop-mode") || !promptText) return;
    const isLast = !botEl.nextElementSibling || !botEl.nextElementSibling.classList.contains("msg");
    if (!isLast) {
      // Older answers: re-ask the same question as a new turn (history after it is kept).
      sendPrompt(promptText);
      return;
    }
    // Last answer: replace it instead of appending a duplicate turn.
    try {
      const res = await apiFetch("/api/session/rewind", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
      if (!res.ok) {
        showToast(await errorMessage(res));
        return;
      }
    } catch (_) {}
    const userEl = botEl.previousElementSibling;
    if (userEl && userEl.classList.contains("user")) userEl.remove();
    botEl.remove();
    // keep the client-side transcript (used for export) in sync
    if (chatTranscript.length && chatTranscript[chatTranscript.length - 1].role === "assistant") chatTranscript.pop();
    if (chatTranscript.length && chatTranscript[chatTranscript.length - 1].role === "user") chatTranscript.pop();
    sendPrompt(promptText);
  });
  botEl.querySelector(".copy-msg-btn").addEventListener("click", () => {
    if (finalAnswerText) {
      copyText(finalAnswerText).then((ok) => showToast(ok ? "Response copied" : "Copy failed: clipboard unavailable"));
    }
  });
  const speakBtn = botEl.querySelector(".speak-msg-btn");
  if (speakBtn) {
    speakBtn.addEventListener("click", async () => {
      if (finalAnswerText && media.tts) {
        const clean = finalAnswerText.replace(/```[\s\S]*?```/g, " ").replace(/[#*_`>|]/g, " ");
        await speakOnServer(clean, speakBtn, `${icon("volume", 12)}<span class="lbl"> Speak</span>`, `${icon("mute", 12)}<span class="lbl"> Mute</span>`);
        return;
      }
      if (!("speechSynthesis" in window)) {
        showToast("Speech synthesis not supported in this browser");
        return;
      }
      if (window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        speakBtn.innerHTML = `${icon("volume", 12)}<span class="lbl"> Speak</span>`;
        return;
      }
      if (!finalAnswerText) return;
      const clean = finalAnswerText.replace(/```[\s\S]*?```/g, " code block ").replace(/[#*_`>|]/g, " ");
      const utt = new SpeechSynthesisUtterance(clean.slice(0, 2000));
      utt.onend = () => (speakBtn.innerHTML = `${icon("volume", 12)}<span class="lbl"> Speak</span>`);
      utt.onerror = () => (speakBtn.innerHTML = `${icon("volume", 12)}<span class="lbl"> Speak</span>`);
      speakBtn.innerHTML = `${icon("mute", 12)}<span class="lbl"> Mute</span>`;
      window.speechSynthesis.speak(utt);
    });
  }
  return {
    botEl,
    ribbonRow: botEl.querySelector(".ribbon-row"),
    ribbonText: botEl.querySelector(".ribbon-text"),
    shimmerBar: botEl.querySelector(".shimmer-bar"),
    timeline: botEl.querySelector(".timeline"),
    answerEl: botEl.querySelector(".answer"),
    telemetryEl: botEl.querySelector(".telemetry"),
    setFinal: (txt) => { finalAnswerText = txt; },
  };
}

async function attachToLiveRun(sid, existingEls = null) {
  if (activeAttachSid === sid) return true;
  activeAttachSid = sid;
  setRunningButton(true);
  let els = existingEls;
  let lastPartialLen = -1;

  const waitVisible = () =>
    document.visibilityState === "visible"
      ? Promise.resolve()
      : new Promise((resolve) => {
          const onVis = () => {
            if (document.visibilityState === "visible") {
              document.removeEventListener("visibilitychange", onVis);
              resolve();
            }
          };
          document.addEventListener("visibilitychange", onVis);
        });

  try {
    for (let attempt = 0; attempt < 240; attempt++) {
      await waitVisible();
      if (localStorage.getItem("lm_active_run_sid") !== sid && !existingEls) return false;
      try {
        const res = await apiFetch(`/api/run/status/${encodeURIComponent(sid)}`);
        if (res.ok) {
          const d = await res.json();
          if (d.status === "running") {
            if (!els) {
              sessionId = sid;
              await restoreSession(sid).catch(() => {});
              setEmptyState("none");
              if (d.prompt && (!chatTranscript.length || chatTranscript[chatTranscript.length - 1].content !== d.prompt)) {
                const userEl = document.createElement("div");
                userEl.className = "msg user";
                userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div>${escapeHtml(d.prompt)}</div>`;
                feedInner.appendChild(userEl);
                chatTranscript.push({ role: "user", content: d.prompt });
              }
              els = createBotMessageCard(d.prompt || "");
              feedInner.appendChild(els.botEl);
            }
            const label = d.role ? `Running · ${d.role} (${d.model_id || "..."})` : "Running on server...";
            els.ribbonRow.innerHTML = `<span class="spinner"></span><span class="ribbon-text">${escapeHtml(label)}</span>`;
            const partial = d.partial_text || "";
            if (partial && partial.length !== lastPartialLen) {
              lastPartialLen = partial.length;
              els.answerEl.style.color = "var(--text)";
              els.answerEl.innerHTML = escapeHtml(partial).replace(/\n/g, "<br/>") + `<span class="cursor"></span>`;
              scrollFeedToBottom();
            }
          } else if (d.status === "done") {
            localStorage.removeItem("lm_active_run_sid");
            if (!els) {
              sessionId = sid;
              await restoreSession(sid);
              showToast("Background response completed!");
              return true;
            }
            els.shimmerBar.style.display = "none";
            els.ribbonRow.classList.add("done");
            els.ribbonRow.innerHTML = `<span>✓</span><span>Completed (reconnected)</span>`;
            const ans = d.final_answer || "";
            els.setFinal(ans);
            els.answerEl.style.color = "var(--text)";
            els.answerEl.innerHTML = "";
            els.answerEl.appendChild(renderMarkdown(ans, showToast));
            chatTranscript.push({ role: "assistant", content: ans });
            if (d.ui_artifacts && d.ui_artifacts.length) {
              canvas.register(d.ui_artifacts, true);
              appendArtifactCards(els.answerEl, d.ui_artifacts);
            } else if (canvas.loading) {
              canvas.loading = false;
              canvas.render();
            }
            loadSessions();
            loadDiagnostics();
            scrollFeedToBottom();
            showToast("Response completed!");
            return true;
          } else if (d.status === "cancelled" || d.status === "error") {
            localStorage.removeItem("lm_active_run_sid");
            if (els) {
              els.shimmerBar.style.display = "none";
              if (d.status === "cancelled") {
                els.ribbonRow.innerHTML = `${icon("stop", 13)}<span>Cancelled by user</span>`;
              } else {
                els.answerEl.innerHTML = `<div class="err-box">Error: ${escapeHtml(d.error || "Run failed")}</div>`;
              }
            }
            return true;
          } else if (d.status === "idle") {
            localStorage.removeItem("lm_active_run_sid");
            const sRes = await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`);
            if (sRes.ok) {
              const sData = await sRes.json();
              const assistants = (sData.messages || []).filter((m) => m.role === "assistant");
              if (assistants.length) {
                if (!els) {
                  sessionId = sid;
                  await restoreSession(sid);
                  showToast("Restored completed chat");
                  return true;
                }
                const last = assistants[assistants.length - 1];
                els.shimmerBar.style.display = "none";
                els.ribbonRow.classList.add("done");
                els.ribbonRow.innerHTML = `<span>✓</span><span>Recovered from server</span>`;
                els.setFinal(last.content || "");
                els.answerEl.style.color = "var(--text)";
                els.answerEl.innerHTML = "";
                els.answerEl.appendChild(renderMarkdown(last.content || "", showToast));
                chatTranscript.push({ role: "assistant", content: last.content || "" });
                if (last.artifacts && last.artifacts.length) {
                  canvas.register(last.artifacts, true);
                  appendArtifactCards(els.answerEl, last.artifacts);
                }
                loadSessions();
                loadDiagnostics();
                scrollFeedToBottom();
                return true;
              }
            }
            return false;
          }
        }
      } catch (_) {}
      await new Promise((r) => setTimeout(r, 900));
    }
  } finally {
    if (activeAttachSid === sid) activeAttachSid = null;
    if (!currentRunAbort) setRunningButton(false);
  }
  return false;
}

async function resumePendingRunIfAny() {
  const pendingSid = localStorage.getItem("lm_active_run_sid");
  if (!pendingSid || currentRunAbort || activeAttachSid) return;
  try {
    const res = await apiFetch(`/api/run/status/${encodeURIComponent(pendingSid)}`);
    if (!res.ok) return;
    const d = await res.json();
    if (d.status === "running" || d.status === "done") {
      await attachToLiveRun(pendingSid, null);
    } else if (d.status === "idle") {
      // Check if saved in SQLite right before eviction
      const sRes = await apiFetch(`/api/sessions/${encodeURIComponent(pendingSid)}`);
      localStorage.removeItem("lm_active_run_sid");
      if (sRes.ok) {
        const sData = await sRes.json();
        if ((sData.messages || []).some((m) => m.role === "assistant")) {
          sessionId = pendingSid;
          await restoreSession(pendingSid);
        }
      }
    } else {
      localStorage.removeItem("lm_active_run_sid");
    }
  } catch (_) {}
}

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState !== "visible") return;
  if (currentRunAbort) {
    // If browser froze the SSE stream in background while server already finished/progressed, hand off cleanly
    try {
      const res = await apiFetch(`/api/run/status/${encodeURIComponent(sessionId)}`);
      if (res.ok) {
        const d = await res.json();
        if (d.status === "done" || d.status === "error" || d.status === "cancelled") {
          sseSuperseded = true;
          currentRunAbort.abort();
        }
      }
    } catch (_) {}
  } else {
    resumePendingRunIfAny();
  }
});

async function stopCurrentRun() {
  sseSuperseded = false;
  localStorage.removeItem("lm_active_run_sid");
  if (currentRunAbort) currentRunAbort.abort();
  try {
    await apiFetch("/api/run/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: activeRunSid || sessionId }),
    });
  } catch (_) {}
  showToast("Generation stopped");
}

canvas.onFixRequest = (prompt) => {
  sendPrompt(t(prompt)); // in the UI language, so the model answers in it too
};

async function sendPrompt(text) {
  if (!text.trim()) return;
  if (imageModeToggle && imageModeToggle.checked && media.images) {
    consumeOneShotMode(imageModeToggle);
    return sendImagePrompt(text.trim());
  }
  if (cadModeToggle && cadModeToggle.checked) {
    consumeOneShotMode(cadModeToggle);
    return sendCadPrompt(text.trim());
  }
  if (videoModeToggle && videoModeToggle.checked && media.video) {
    consumeOneShotMode(videoModeToggle);
    return sendVideoPrompt(text.trim());
  }
  setEmptyState("none");

  const userEl = createUserMessage(text);
  feedInner.appendChild(userEl);
  rememberSession(sessionId);
  chatTranscript.push({ role: "user", content: text });

  const botEls = createBotMessageCard(text);
  const { botEl, ribbonRow, ribbonText, shimmerBar, timeline, answerEl, telemetryEl } = botEls;
  let finalAnswerText = "";
  feedInner.appendChild(botEl);
  scrollFeedToBottom(true);

  const wantsVisual = /grafico|grafici|plot|chart|graph|draw|disegna|istogramma|histogram|mini-app|html|game|gioco|playable|giocabile|dashboard|widget|interactive|interattiv/i.test(text);
  // on a phone the canvas covers the chat: opening it before the answer exists hid the streaming text and Stop,
  // so there it opens when an artifact arrives
  if (wantsVisual && window.innerWidth > 900) canvas.showLoading("Preparing Canvas...");

  sseSuperseded = false;
  activeRunSid = sessionId;
  currentRunAbort = new AbortController();
  setRunningButton(true);
  acquireWakeLock();
  localStorage.setItem("lm_active_run_sid", sessionId);

  const useOnDeviceNow = Boolean((onDeviceToggle && onDeviceToggle.checked) || (!navigator.onLine && onDevice.isReady()));
  if (useOnDeviceNow) {
    try {
      if (!onDevice.isReady()) {
        ribbonText.textContent = "Loading WebGPU model on this device...";
        const ok = await loadOnDeviceModel();
        if (!ok) {
          shimmerBar.style.display = "none";
          answerEl.innerHTML = `<div class="err-box">Could not load WebGPU model on this device.</div>`;
          return;
        }
      }
      ribbonText.textContent = "Running 100% On-Device (WebGPU)...";
      const chip = document.createElement("span");
      chip.className = "step-chip running";
      chip.textContent = `on-device (${onDevice.loadedModelId})`;
      timeline.appendChild(chip);

      const historyMsgs = [
        { role: "system", content: "You are LocalMesh running 100% on-device via WebGPU. Be concise, accurate, and reply in the user's language." },
        ...chatTranscript.slice(-8).map((m) => ({ role: m.role, content: m.content })),
      ];
      let localText = "";
      const res = await onDevice.generateStream(historyMsgs, {
        onToken: (tok) => {
          localText += tok;
          answerEl.style.color = "var(--text)";
          answerEl.innerHTML = escapeHtml(localText).replace(/\n/g, "<br/>") + `<span class="cursor"></span>`;
          scrollFeedToBottom();
        },
      });
      shimmerBar.style.display = "none";
      ribbonRow.classList.add("done");
      ribbonRow.innerHTML = `<span>✓</span><span>On-Device WebGPU · ${(res.total_time_ms / 1000).toFixed(1)}s (${res.tokens_per_second} tok/s)</span>`;
      chip.className = "step-chip done";
      chip.textContent = `✓ on-device · ${res.tokens_per_second} tok/s`;
      tpsHistory.push(res.tokens_per_second);
      if (tpsHistory.length > 24) tpsHistory.shift();
      renderThroughputSpark();

      finalAnswerText = res.content;
      botEls.setFinal(finalAnswerText);
      chatTranscript.push({ role: "assistant", content: finalAnswerText });
      answerEl.innerHTML = "";
      answerEl.appendChild(renderMarkdown(finalAnswerText, showToast));

      // Extract HTML mini-app for live Canvas even when running 100% on-device!
      const htmlMatch = finalAnswerText.match(/```html\s*([\s\S]*?)```/i);
      if (htmlMatch && htmlMatch[1]) {
        const art = { id: "ondevice-html-" + Date.now(), kind: "html", title: "On-Device HTML App", filename: "app.html", language: "html", content: htmlMatch[1].trim() };
        canvas.register([art], true);
        appendArtifactCards(answerEl, [art]);
      } else if (canvas.loading) {
        canvas.loading = false;
        canvas.render();
      }
    } catch (err) {
      shimmerBar.style.display = "none";
      answerEl.innerHTML = `<div class="err-box">On-Device error: ${escapeHtml(String(err))}</div>`;
    } finally {
      localStorage.removeItem("lm_active_run_sid");
      releaseWakeLock();
      currentRunAbort = null;
      setRunningButton(false);
    }
    return;
  }

  const preset = presetSelect.value;
  const body = {
    prompt: text,
    session_id: sessionId,
    profile: profileSelect.value,
    roles: preset === "auto" ? null : preset.split(","),
    use_router_model: useRouterModel.checked,
    web_search: Boolean(webSearchToggle && webSearchToggle.checked),
    use_kb: Boolean(useKbToggle && useKbToggle.checked),
    think_mode: deepThinkToggle && deepThinkToggle.checked ? "deep" : "fast",
  };

  const chips = {};
  let streamedText = "";
  const streamRenderer = createStreamRenderer(answerEl);
  let activeChip = null;
  let activeStepLabel = "";
  let liveTokCount = 0;
  let liveWindowStart = 0;

  try {
    const response = await apiFetch("/api/run/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: currentRunAbort.signal,
    });
    if (!response.ok || !response.body) {
      const msg = await errorMessage(response);
      localStorage.removeItem("lm_active_run_sid");
      shimmerBar.style.display = "none";
      ribbonRow.innerHTML = `${icon("stop", 13)}<span>Request failed</span>`;
      answerEl.innerHTML = `<div class="err-box">Error: ${escapeHtml(msg)}</div>`;
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const rawEvent of events) {
        const lines = rawEvent.split("\n");
        let eventType = "message", dataStr = "";
        for (const line of lines) {
          if (line.startsWith("event:")) eventType = line.slice(6).trim();
          if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (eventType === "step_start") {
          const stepLabel = String(payload.model_id || "");
          ribbonText.textContent = stepLabel.includes("waiting for the GPU")
            ? t("Waiting for the GPU: another job is using it, the answer starts as soon as it is free...")
            : stepLabel.includes("· queued (")
              ? t("Waiting in line: the model is answering another request...")
            : stepLabel.endsWith("· testing the app")
              ? t("Testing the app in a browser...")
              : stepLabel.endsWith("· fixing the app")
                ? t("The app crashed in the test: fixing it...")
                : ROLE_FRIENDLY[payload.role] || `Step ${payload.index}/${payload.total}...`;
          if (chips[payload.index]) {
            // same step restarted elsewhere (mesh peer failed -> local model): relabel, don't add a chip
            activeStepLabel = `${payload.role} (${payload.model_id})`;
            chips[payload.index].textContent = activeStepLabel;
            activeChip = chips[payload.index];
            continue;
          }
          if (payload.index > 1) {
            const arrow = document.createElement("span");
            arrow.className = "relay-arrow";
            arrow.textContent = "━━▶";
            timeline.appendChild(arrow);
          }
          const chip = document.createElement("span");
          chip.className = "step-chip running";
          activeStepLabel = `${payload.role} (${payload.model_id})`;
          chip.textContent = activeStepLabel;
          timeline.appendChild(chip);
          chips[payload.index] = chip;
          activeChip = chip;
          liveTokCount = 0;
          liveWindowStart = performance.now();
          // Each specialist's live text replaces the previous one (only the final answer is kept)
          if (streamedText) {
            streamedText = "";
            streamRenderer.reset();
          }
        } else if (eventType === "token") {
          streamedText += payload.text;
          answerEl.style.color = "var(--text)";
          streamRenderer.schedule(streamedText);
          liveTokCount += 1;
          const now = performance.now();
          if (!liveWindowStart) liveWindowStart = now;
          const dtSec = (now - liveWindowStart) / 1000;
          if (dtSec >= 0.35 && liveTokCount >= 2) {
            const instTps = Math.round((liveTokCount / dtSec) * 10) / 10;
            tpsHistory.push(instTps);
            if (tpsHistory.length > 24) tpsHistory.shift();
            renderThroughputSpark();
            if (activeChip) activeChip.textContent = `${activeStepLabel} · ${instTps.toFixed(1)} tok/s`;
            liveTokCount = 0;
            liveWindowStart = now;
          }
        } else if (eventType === "step_done") {
          const chip = chips[payload.index];
          if (chip) {
            chip.className = "step-chip done";
            chip.textContent = `✓ ${payload.role} · ${payload.tokens_per_second} tok/s · swap ${(payload.swap_time_ms / 1000).toFixed(2)}s`;
            chip.title = payload.model_id || "";
          }
          if (payload.notice) {
            const note = document.createElement("div");
            note.className = "step-notice";
            note.setAttribute("role", "status");
            note.textContent = `⚠ ${payload.notice}`;
            timeline.after(note);
          }
          if (payload.tuning_notes && payload.tuning_notes.length) {
            const warn = document.createElement("span");
            warn.className = "step-chip nerd-only";
            warn.style.borderColor = "var(--warn)";
            warn.style.color = "var(--warn)";
            warn.title = payload.tuning_notes.join(" | ");
            warn.textContent = `⚠ ${payload.tuning_notes[0].slice(0, 48)}`;
            timeline.appendChild(warn);
          }
          const tps = Number(payload.tokens_per_second);
          if (Number.isFinite(tps) && tps > 0) {
            tpsHistory.push(tps);
            if (tpsHistory.length > 24) tpsHistory.shift();
            renderThroughputSpark();
          }
        } else if (eventType === "done") {
          streamRenderer.cancel();
          localStorage.removeItem("lm_active_run_sid");
          shimmerBar.style.display = "none";
          const totalSec = ((payload.total_generation_time_ms + payload.total_swap_time_ms) / 1000).toFixed(1);
          ribbonRow.classList.add("done");
          ribbonRow.innerHTML = `<span>✓</span><span>Completed in ${totalSec}s</span>`;

          answerEl.style.color = "var(--text)";
          answerEl.innerHTML = "";
          finalAnswerText = payload.final_answer || "";
          botEls.setFinal(finalAnswerText);
          chatTranscript.push({ role: "assistant", content: finalAnswerText });
          answerEl.appendChild(renderMarkdown(finalAnswerText, showToast));

          if (payload.ui_artifacts && payload.ui_artifacts.length) {
            canvas.register(payload.ui_artifacts, true);
            appendArtifactCards(answerEl, payload.ui_artifacts);
          } else if (canvas.loading) {
            canvas.loading = false;
            canvas.render();
          }

          telemetryEl.innerHTML = `
            <span class="nerd-only">Swap: <strong>${payload.swap_count}</strong> (${(payload.total_swap_time_ms / 1000).toFixed(2)}s)</span>
            <span class="nerd-only">Gen: <strong>${(payload.total_generation_time_ms / 1000).toFixed(2)}s</strong></span>
            <span class="nerd-only">VRAM: <strong>${payload.peak_memory_gb.toFixed(2)} / ${payload.memory_budget_gb.toFixed(2)} GB</strong></span>
          `;

          if (payload.compaction) {
            ctxPctEl.textContent = `${payload.compaction.context_pct || 0}%`;
            if (payload.compaction.compacted_turns > 0) {
              const cp = document.createElement("span");
              cp.className = "compact-pill";
              cp.innerHTML = `${icon("minimize", 12)} compacted context: ${payload.compaction.compacted_turns} turns`;
              cp.addEventListener("click", () => alert(payload.compaction.compacted_summary || ""));
              telemetryEl.appendChild(cp);
            }
          }

          if (payload.compressed_context) {
            const details = document.createElement("details");
            details.className = "handoff nerd-only";
            details.innerHTML = `
              <summary>Context Handoff between specialists</summary>
              <pre>${escapeHtml(payload.compressed_context)}</pre>
            `;
            botEl.appendChild(details);
          }

          loadSessions();
          loadDiagnostics();
        } else if (eventType === "cancelled") {
          streamRenderer.cancel();
          // Keep what was generated so far, without the blinking cursor
          if (streamedText) answerEl.replaceChildren(renderMarkdown(streamedText, showToast));
          localStorage.removeItem("lm_active_run_sid");
          shimmerBar.style.display = "none";
          ribbonRow.innerHTML = `${icon("stop", 13)}<span>Cancelled by user</span>`;
        } else if (eventType === "error") {
          streamRenderer.cancel();
          localStorage.removeItem("lm_active_run_sid");
          shimmerBar.style.display = "none";
          answerEl.innerHTML = `<div class="err-box">Error: ${escapeHtml(payload.message)}</div>`;
        }
        scrollFeedToBottom();
      }
    }
  } catch (err) {
    streamRenderer.cancel();
    if (err.name === "AbortError" && !sseSuperseded) {
      if (streamedText) answerEl.replaceChildren(renderMarkdown(streamedText, showToast));
      localStorage.removeItem("lm_active_run_sid");
      shimmerBar.style.display = "none";
      ribbonRow.innerHTML = `${icon("stop", 13)}<span>Stopped</span>`;
    } else {
      // Mobile sleep / network switch / app-switch drops SSE stream while server finishes & saves
      currentRunAbort = null;
      const recovered = await attachToLiveRun(sessionId, botEls);
      if (!recovered) {
        localStorage.removeItem("lm_active_run_sid");
        shimmerBar.style.display = "none";
        answerEl.innerHTML = `<div class="err-box">Connection interrupted: ${escapeHtml(String(err))}. Reopen the chat from History to check if it finished.</div>`;
      }
    }
  } finally {
    releaseWakeLock();
    currentRunAbort = null;
    if (!activeAttachSid) setRunningButton(false);
  }
}

sendBtn.addEventListener("click", () => {
  if (sendBtn.classList.contains("stop-mode")) stopCurrentRun();
});
composer.addEventListener("submit", (e) => {
  e.preventDefault();
  if (sendBtn.classList.contains("stop-mode")) return;
  const val = promptInput.value;
  promptInput.value = "";
  promptInput.style.height = "auto";
  sendPrompt(val);
});
promptInput.addEventListener("input", () => {
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 140) + "px";
});
// Esc closes the topmost overlay (modal, then mobile drawer)
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (systemModal.classList.contains("open")) {
    closeModal();
  } else if (appShell.classList.contains("mobile-drawer-open")) {
    appShell.classList.remove("mobile-drawer-open");
  }
});

promptInput.addEventListener("keydown", (e) => {
  // Don't submit while an IME composition (accents, CJK) is in progress
  if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.classList.contains("stop-mode")) composer.requestSubmit();
  }
});
promptInput.addEventListener("paste", async (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type && item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) {
        const ext = item.type.split("/")[1] || "png";
        const named = new File([f], `screenshot_${Date.now()}.${ext}`, { type: item.type });
        await uploadFileObj(named);
      }
    }
  }
});
if (exportChatBtn) {
  exportChatBtn.addEventListener("click", () => {
    if (!chatTranscript.length) {
      showToast("No messages to export yet");
      return;
    }
    const md = chatTranscript
      .map((m) => (m.role === "user" ? `## You\n\n${m.content}` : `## LocalMesh\n\n${m.content}`))
      .join("\n\n---\n\n");
    const blob = new Blob([`# LocalMesh Conversation Export\n\n${md}\n`], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `localmesh_${sessionId}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Conversation exported as Markdown");
  });
}
document.querySelectorAll(".example-btn").forEach((btn) => {
  // example prompts are sent in the UI language so the answer comes back in it too
  btn.addEventListener("click", () => sendPrompt(t(btn.dataset.prompt)));
});

// Dictation on the server (Whisper in Speaches): the audio never leaves the user's machines, unlike the
// browser's own speech recognition, which on Chrome sends it to Google.
let recorder = null;
async function toggleServerDictation() {
  if (recorder && recorder.state === "recording") {
    recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (_) {
    showToast(t("Microphone not available (the page needs HTTPS and permission)"));
    return;
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  recorder.onstart = () => {
    micBtn.classList.add("mic-active");
    micBtn.innerHTML = icon("stop", 15);
  };
  recorder.onstop = async () => {
    stream.getTracks().forEach((tr) => tr.stop());
    micBtn.classList.remove("mic-active");
    micBtn.innerHTML = icon("loader", 15);
    try {
      const type = recorder.mimeType || "audio/webm";
      const blob = new Blob(chunks, { type });
      const form = new FormData();
      form.append("file", blob, type.includes("mp4") ? "voice.m4a" : type.includes("ogg") ? "voice.ogg" : "voice.webm");
      form.append("language", (currentLang() || "en").slice(0, 2));
      const res = await apiFetch("/v1/audio/transcriptions", { method: "POST", body: form });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const text = ((await res.json()).text || "").trim();
      if (text) {
        promptInput.value = (promptInput.value ? promptInput.value + " " : "") + text;
        promptInput.dispatchEvent(new Event("input"));
        promptInput.focus();
      }
    } catch (err) {
      showToast(t("Dictation failed:") + " " + (err.message || err));
    } finally {
      micBtn.innerHTML = icon("mic", 16);
    }
  };
  recorder.start();
}

if (micBtn) {
  let recognition = null;
  let listening = false;
  micBtn.addEventListener("click", () => {
    if (media.speech && navigator.mediaDevices && window.MediaRecorder) {
      toggleServerDictation();
      return;
    }
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      showToast("Voice dictation is not supported in this browser");
      return;
    }
    if (listening && recognition) {
      recognition.stop();
      return;
    }
    recognition = new SR();
    recognition.interimResults = false;
    recognition.continuous = false;
    recognition.lang = navigator.language || "en-US";
    recognition.onstart = () => {
      listening = true;
      micBtn.classList.add("mic-active");
      micBtn.innerHTML = icon("stop", 15);
    };
    recognition.onresult = (ev) => {
      const transcript = ev.results?.[0]?.[0]?.transcript || "";
      if (transcript) {
        promptInput.value = (promptInput.value ? promptInput.value + " " : "") + transcript;
        promptInput.focus();
      }
    };
    recognition.onerror = () => showToast("Voice dictation interrupted");
    recognition.onend = () => {
      listening = false;
      micBtn.classList.remove("mic-active");
      micBtn.innerHTML = icon("mic", 16);
    };
    recognition.start();
  });
}

// Mobile Bottom Navigation Bar (PWA)
function setMobileNavActive(activeBtn) {
  [mNavChat, mNavCanvas, mNavMesh, mNavSystem].forEach((b) => {
    if (b) b.classList.toggle("active", b === activeBtn);
  });
}
if (mNavChat) {
  mNavChat.addEventListener("click", () => {
    if (document.getElementById("hubPanel").classList.contains("open")) document.getElementById("hubCloseBtn").click();
    closeModal();
    appShell.classList.remove("canvas-open", "mobile-drawer-open");
    setMobileNavActive(mNavChat);
  });
}
if (mNavCanvas) {
  mNavCanvas.addEventListener("click", () => {
    closeModal();
    appShell.classList.remove("mobile-drawer-open");
    appShell.classList.toggle("canvas-open");
    setMobileNavActive(appShell.classList.contains("canvas-open") ? mNavCanvas : mNavChat);
  });
}
if (mNavMesh) {
  mNavMesh.addEventListener("click", () => {
    appShell.classList.remove("mobile-drawer-open");
    openModal("mesh");
    loadMeshInfo();
    setMobileNavActive(mNavMesh);
  });
}
if (mNavSystem) {
  mNavSystem.addEventListener("click", () => {
    appShell.classList.remove("mobile-drawer-open");
    openModal("models");
    setMobileNavActive(mNavSystem);
  });
}

// Android back button / browser back: closes the open panel (settings, canvas, chat list) instead of leaving the app.
// Any overlay that opens adds one history entry; closing it from the UI removes that entry again.
(() => {
  const isMobile = () => window.innerWidth <= 900;
  const hubPanel = document.getElementById("hubPanel");
  const anyOverlay = () => systemModal.classList.contains("open") || hubPanel.classList.contains("open")
    || appShell.classList.contains("mobile-drawer-open")
    || (isMobile() && appShell.classList.contains("canvas-open"));
  let ignorePop = false;
  let wasOpen = false;
  const sync = () => {
    const open = anyOverlay();
    if (open && !wasOpen && !(history.state && history.state.lmOverlay)) history.pushState({ lmOverlay: true }, "");
    if (!open && wasOpen && history.state && history.state.lmOverlay) { ignorePop = true; history.back(); }
    wasOpen = open;
  };
  const mo = new MutationObserver(sync);
  mo.observe(systemModal, { attributes: true, attributeFilter: ["class"] });
  mo.observe(appShell, { attributes: true, attributeFilter: ["class"] });
  mo.observe(hubPanel, { attributes: true, attributeFilter: ["class"] });
  window.addEventListener("popstate", () => {
    if (ignorePop) { ignorePop = false; return; }
    wasOpen = false;
    if (hubPanel.classList.contains("open")) document.getElementById("hubCloseBtn").click();
    else if (systemModal.classList.contains("open")) closeModal();
    else if (isMobile() && appShell.classList.contains("canvas-open")) { appShell.classList.remove("canvas-open"); setMobileNavActive(mNavChat); }
    else if (appShell.classList.contains("mobile-drawer-open")) appShell.classList.remove("mobile-drawer-open");
    if (anyOverlay()) { history.pushState({ lmOverlay: true }, ""); wasOpen = true; }
  });
})();

// Activity (jobs) and Library (everything made), in a panel over the chat
const hub = initHub({
  openChat: (sid) => restoreSession(sid),
  showToast,
  onOpenChange: (open) => {
    if (open) { closeModal(); appShell.classList.remove("mobile-drawer-open"); setMobileNavActive(null); }
    if (!open) setMobileNavActive(mNavChat);
  },
});

// Register PWA Service Worker (installable on iOS & Android via Tailscale / LAN)
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
  // an installed app kept running the old code after an update: say so, with a one-tap reload
  let hadController = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!hadController) { hadController = true; return; }
    if (document.getElementById("updateBanner")) return;
    const bar = document.createElement("div");
    bar.id = "updateBanner";
    bar.className = "update-banner";
    bar.setAttribute("role", "status");
    bar.innerHTML = `<span>${escapeHtml(t("A new version of LocalMesh is ready."))}</span>`;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-pull";
    btn.textContent = t("Reload");
    btn.addEventListener("click", () => location.reload());
    bar.appendChild(btn);
    document.body.appendChild(bar);
  });
}

// On-Device WebGPU Engine Setup (Offline Mobile / Browser Mode)
function initOnDeviceUI() {
  if (onDeviceModelSelect) {
    onDeviceModelSelect.innerHTML = ONDEVICE_MODELS.map(
      (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`
    ).join("");
  }
  if (!OnDeviceEngine.isSupported()) {
    if (onDeviceLabel) onDeviceLabel.style.display = "none";
    if (onDeviceStatus) onDeviceStatus.textContent = "WebGPU not supported in this browser";
    if (onDeviceLoadBtn) onDeviceLoadBtn.disabled = true;
    return;
  }
  if (onDeviceLoadBtn) {
    onDeviceLoadBtn.addEventListener("click", () => loadOnDeviceModel());
  }
}

async function loadOnDeviceModel() {
  const modelId = (onDeviceModelSelect && onDeviceModelSelect.value) || ONDEVICE_MODELS[0].id;
  if (onDeviceLoadBtn) {
    onDeviceLoadBtn.disabled = true;
    onDeviceLoadBtn.textContent = "Loading...";
  }
  if (onDeviceMeterWrap) onDeviceMeterWrap.style.display = "block";
  if (onDeviceStatus) onDeviceStatus.textContent = "Downloading to device cache...";
  try {
    await onDevice.load(modelId, ({ pct, text }) => {
      if (onDeviceMeterFill) onDeviceMeterFill.style.width = `${pct}%`;
      if (onDeviceProgText) onDeviceProgText.textContent = text;
    });
    if (onDeviceStatus) {
      onDeviceStatus.textContent = "● Ready On-Device (Cached)";
      onDeviceStatus.style.color = "var(--ok)";
    }
    if (onDeviceProgText) onDeviceProgText.textContent = `Loaded ${modelId} in browser WebGPU cache (works offline).`;
    showToast(`On-Device WebGPU ready: ${modelId}`);
    return true;
  } catch (err) {
    if (onDeviceStatus) {
      onDeviceStatus.textContent = "Load failed";
      onDeviceStatus.style.color = "var(--err)";
    }
    if (onDeviceProgText) onDeviceProgText.textContent = String(err.message || err);
    showToast("On-Device load error: " + (err.message || err));
    return false;
  } finally {
    if (onDeviceLoadBtn) {
      onDeviceLoadBtn.disabled = false;
      onDeviceLoadBtn.innerHTML = `${icon("download", 13)} Load to Device`;
    }
  }
}

window.addEventListener("localmesh:open-mermaid", (e) => {
  const { code } = e.detail || {};
  if (!code) return;
  canvas.register(
    [
      {
        id: "art-mmd-" + Math.random().toString(36).slice(2, 8),
        kind: "mermaid",
        title: "Interactive Diagram (Mermaid)",
        filename: "diagram.mmd",
        language: "mermaid",
        content: code,
      },
    ],
    true
  );
});

window.addEventListener("localmesh:run-blender", async (e) => {
  const { code, button } = e.detail || {};
  if (!code) return;
  if (button) {
    button.disabled = true;
    button.textContent = "Rendering in Blender...";
  }
  canvas.showLoading("Running script in Blender (3D GLB)...");
  try {
    const res = await apiFetch("/api/tools/blender/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, filename: "blender_scene.glb" }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast("Blender error: " + (data.detail || res.statusText));
      canvas.close();
      return;
    }
    if (data.artifacts && data.artifacts.length) {
      canvas.register(data.artifacts, true);
      showToast(`Blender 3D ready (${(data.elapsed_ms / 1000).toFixed(1)}s · ${(data.glb_size_bytes / 1024).toFixed(1)} KB)`);
    } else {
      showToast("Blender finished without 3D output");
      canvas.close();
    }
  } catch (err) {
    showToast("Blender request error: " + err);
    canvas.close();
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = "▶ Run in Blender (3D)";
    }
  }
});

// ?debug=viewport — live CSS-pixel size, device pixel ratio, orientation and fold segments, to tune
// layouts on real hardware (e.g. Galaxy Z Fold 8 cover vs main screen, One UI screen zoom).
(function viewportDebugOverlay() {
  let enabled = false;
  try {
    enabled = new URLSearchParams(window.location.search).get("debug") === "viewport";
  } catch (_) {}
  if (!enabled) return;
  const box = document.createElement("div");
  box.style.cssText =
    "position:fixed;top:calc(env(safe-area-inset-top,0px) + 4px);left:50%;transform:translateX(-50%);z-index:9999;" +
    "background:rgba(0,0,0,.82);color:#6ee7b7;font:600 12px/1.35 ui-monospace,monospace;padding:6px 10px;" +
    "border-radius:8px;border:1px solid #10b981;pointer-events:none;text-align:center;white-space:pre";
  document.body.appendChild(box);
  const render = () => {
    const vv = window.visualViewport;
    const seg = ["horizontal-viewport-segments: 2", "vertical-viewport-segments: 2"].filter((q) => window.matchMedia(`(${q})`).matches);
    box.textContent =
      `${window.innerWidth} x ${window.innerHeight} CSS px · dpr ${window.devicePixelRatio}\n` +
      `screen ${screen.width} x ${screen.height} · ${screen.orientation ? screen.orientation.type : ""}` +
      (vv ? `\nvisual ${Math.round(vv.width)} x ${Math.round(vv.height)}` : "") +
      (seg.length ? `\n${seg.join(", ")}` : "");
  };
  render();
  window.addEventListener("resize", render);
  window.visualViewport && window.visualViewport.addEventListener("resize", render);
})();

initOnDeviceUI();
hydrateIcons();
startI18n();
initPreferences();
renderActiveModeChips();
loadSystemInfo().then(() => {
  loadMeshInfo();
  resumeRunningDownloads();
  onboarding.maybeAutoOpen(lastSystemData);
});
loadSessions().then(async () => {
  // a reload (or a reopened phone app) comes back to the chat it was on, unless a run is being resumed
  const pending = (() => { try { return localStorage.getItem("lm_active_run_sid"); } catch (_) { return null; } })();
  const last = lastSession();
  if (!pending && last) {
    try { await restoreSession(last); } catch (_) {}
  }
  resumePendingRunIfAny();
});
loadDiagnostics();
// Poll telemetry only while the tab is visible (each poll also probes every mesh peer).
setInterval(() => {
  if (document.visibilityState === "visible") loadDiagnostics();
}, 10000);
