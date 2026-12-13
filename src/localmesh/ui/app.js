import { apiFetch, errorMessage, getToken, submitJob } from "/assets/api.js";
import { SUPPORTED_LANGS, currentLang, setLang, startI18n, t } from "/assets/i18n.js";
import { createOnboarding } from "/assets/onboarding.js";
import { ARTIFACT_ICONS, CanvasController, copyText, escapeHtml, renderMarkdown } from "/assets/canvas.js";
import { hydrateIcons, icon } from "/assets/icons.js";
import { ONDEVICE_MODELS, OnDeviceEngine } from "/assets/ondevice.js";
import { renderMeshTopology, renderRadialGauge, renderSparkline } from "/assets/visuals.js";
import { initHub } from "/assets/hub.js";
import { createUrlPool, lazyImage, libFileUrl, needsAuth, onDemandMedia, resetLazy } from "/assets/library-media.js";
import {
  bindSettingsPanels, initAgentPanel, setAgentProject, initBenchButton, initCustomModels, initDevices, initMetricsDashboard,
  initPrivacySettings, loadKnowledgeBase, peerCatalogueHtml, renderSelfCaps, forwardControlsHtml, bindForwardControls,
} from "/assets/settings-panels.js";
import { createRouteLine } from "/assets/route-line.js";
import { bindMediaJobs, musicStatus, pollMusic, sendCadPrompt, sendMusicPrompt, sendVideoPrompt, songUrl, speakOnServer } from "/assets/media-jobs.js";
import { bindMusicStudio, decorateSong, openLyricsEditor } from "/assets/music-studio.js";
import { bindDictation } from "/assets/dictation.js";
import { initPalette } from "/assets/palette.js";
import { initSessionList } from "/assets/sessions.js";
import { initVoice } from "/assets/voice.js";
import { state } from "/assets/state.js";
import { bindMenu, createDrafts } from "/assets/composer.js";
import { announce, focusables, initSplit, isDesktop, onLayoutChange, trapFocus, watchAnnounce, watchKeyboard } from "/assets/layout.js";
import { createModes, initHome } from "/assets/home.js";
import { initProjects, openDialog } from "/assets/projects.js";
import { openExportDialog } from "/assets/export-dialog.js";
import { loadMemoryPanel, showMemoryProposal } from "/assets/memory.js";
import { initCitations } from "/assets/citations.js";
import { openRestoreDialog } from "/assets/restore-dialog.js";
import { createGpuLend, lentWaitText } from "/assets/gpu-lend.js";
import { openClipSheet, sameSettingsBody, startClip } from "/assets/clip-sheet.js";

// the composer's route line (#150), created once the composer's controls exist (end of this module)
let routeLineApi = null;

// object URLs of the restored chat's media: revoked when another chat opens (releaseChatMedia)
const chatMediaPool = createUrlPool();
function releaseChatMedia() {
  chatMediaPool.release();
  resetLazy(null);
}

// the settings panels (settings-panels.js) use these helpers of the page; function declarations are hoisted
bindSettingsPanels({ showToast, num, applySystemData, pullModelInUI });
initPrivacySettings();

const ROLE_FRIENDLY = {
  router: "Selecting specialists...",
  reasoner: "Analyzing request...",
  coder: "Writing and executing code...",
  writer: "Drafting response...",
  summarizer: "Compacting context...",
  vision: "Inspecting image...",
};

const appShell = document.getElementById("appShell");
let home_ = null; // the Home screen (home.js), set up at the end of this module
let projects = null; // projects.js (#152), set up beside the chat list
const feedInner = document.getElementById("feedInner");
const feedEl = document.getElementById("feed");
const emptyState = document.getElementById("emptyState");
const onboardingBanner = document.getElementById("onboardingBanner");
const onboardingText = document.getElementById("onboardingText");
const onboardingBtn = document.getElementById("onboardingBtn");
const onboardingTitle = document.getElementById("onboardingTitle");
const onboardingHelp = document.getElementById("onboardingHelp");

const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
// the work mode (Auto / Data Analyst / Developer / Writer): the chip in the composer shows and changes it (#141). The
// select stays the source of truth (sent with every message, set when a chat opens), kept hidden in the composer.
const profileSelect = (() => {
  let sel = document.getElementById("profileSelect");
  if (!sel) {
    sel = document.createElement("select");
    sel.id = "profileSelect";
    [["general", "Auto"], ["analyst", "Data Analyst (Charts)"], ["developer", "Developer"], ["writer", "Writer"]].forEach(([v, l]) => {
      sel.add(new Option(l, v));
    });
  }
  sel.hidden = true;
  sel.tabIndex = -1;
  document.querySelector("#composer .composer-state")?.appendChild(sel);
  return sel;
})();
const presetSelect = document.getElementById("presetSelect");
const useRouterModel = document.getElementById("useRouterModel");
const webSearchToggle = document.getElementById("webSearchToggle");
const onDeviceToggle = document.getElementById("onDeviceToggle");
const imageModeToggle = document.getElementById("imageModeToggle");
const cadModeToggle = document.getElementById("cadModeToggle");
const videoModeToggle = document.getElementById("videoModeToggle");
const musicModeToggle = document.getElementById("musicModeToggle");
// brokered services on the server (GET /api/media): FLUX images and Speaches voice
const media = { images: false, speech: false };
// demo answers always work; real mode needs at least one downloaded chat model (the 3D part is written by it)
const chatReady = () => !state.lastSystemData || state.lastSystemData.mode !== "real" || (state.readyModels || 0) > 0;
/**
 * Home and the composer's + menu offer the same Create list (home.js createModes): a tile whose mode is not
 * available is hidden and its mode switched off, not left on with the tile gone.
 */
function applyCreateModes() {
  const ok = new Set(createModes(media, { chatReady: chatReady() }).map((m) => m.toggle));
  document.querySelectorAll('#toolsGroupCreateWrap [data-toggle]').forEach((tile) => {
    const on = ok.has(tile.dataset.toggle);
    tile.style.display = on ? "" : "none";
    const input = document.getElementById(tile.dataset.toggle);
    if (!on && input && input.checked) input.checked = false;
  });
  if (typeof renderActiveModeChips === "function") renderActiveModeChips();
  if (typeof syncToolsMenu === "function") syncToolsMenu();
  window.dispatchEvent(new Event("lm:media-changed")); // the Home's Create and Talk follow what the node can do
}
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
// Context meter above the composer: how much of the conversation memory is used and how much is left
const ctxMeterEl = document.getElementById("ctxMeter");
const ctxMeterState = { used: 0, max: 0 };
const fmtTokens = (chars) => {
  const tok = Math.round(chars / 4); // ~4 characters per token
  const lang = document.documentElement.lang || undefined; // 1,6K in Italian, 1.6K in English
  return tok >= 1000 ? `${(tok / 1000).toLocaleString(lang, { maximumFractionDigits: tok >= 10000 ? 0 : 1 })}K` : String(tok);
};
function renderContextMeter() {
  if (!ctxMeterEl) return;
  const { used, max } = ctxMeterState;
  const pct = max ? Math.min(100, Math.round((used / max) * 100)) : 0;
  ctxMeterEl.hidden = !used || !max;
  ctxMeterEl.setAttribute("aria-valuenow", String(pct));
  ctxMeterEl.dataset.level = pct >= 90 ? "full" : pct >= 70 ? "high" : "ok";
  document.getElementById("ctxMeterFill").style.width = `${pct}%`;
  document.getElementById("ctxMeterText").textContent = `${pct}%`;
  ctxMeterEl.title = `Context: ${fmtTokens(used)} / ${fmtTokens(max)} tokens · ${pct}%`;
  ctxPctEl.textContent = `${pct}%`;
  syncCompactMenuItem();
}
// "Compact context" in the + menu's Tools: in Pro, or whenever the conversation memory is past half
function syncCompactMenuItem() {
  const item = document.getElementById("compactMenuBtn");
  if (!item) return;
  const { used, max } = ctxMeterState;
  const pct = max ? Math.min(100, Math.round((used / max) * 100)) : 0;
  item.hidden = !(document.body.dataset.ux === "pro" || pct >= 50);
  document.getElementById("compactMenuPct").textContent = max && used ? `${pct}%` : "";
}
function updateContextMeter(info) {
  ctxMeterState.used = Number(info?.used_chars) || 0;
  ctxMeterState.max = Number(info?.max_chars) || ctxMeterState.max;
  renderContextMeter();
}
function bumpContextMeter(chars) {
  // while a message is on its way: count it now, the server's figure replaces it when the answer is done
  if (!ctxMeterState.max) return;
  ctxMeterState.used += chars;
  renderContextMeter();
}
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
const toastWrap = document.getElementById("toastWrap");
const importLocalBtn = document.getElementById("importLocalBtn");
const downloadAllBtn = document.getElementById("downloadAllBtn");
const mNavChat = document.getElementById("mNavChat");
const mNavCanvas = document.getElementById("mNavCanvas");
const mNavMesh = document.getElementById("mNavMesh");
const mNavSystem = document.getElementById("mNavSystem");

// media-jobs.js and dictation.js read the live session id and media flags through these
bindMediaJobs({ media, showToast, sessionId: () => state.sessionId, chatJobBody, scrollFeedToBottom, setEmptyState, decorateSong });
// the music studio (#156): the lyrics editor and the song actions follow their songs in this chat, like a music turn
bindMusicStudio({
  showToast, chatJobBody, scrollFeedToBottom, setEmptyState, pollMusic, songUrl, musicStatus,
  composeSong: (start, label) => mediaTurn(() => sendMusicPrompt("", { start, label, showUser: false }), ""),
});
bindDictation({ media, showToast });
// Session id of the run currently streaming (Stop must cancel THIS run even if the user navigated).

function isRunActive() {
  return sendBtn.classList.contains("stop-mode");
}

function guardRunActive() {
  if (!isRunActive()) return false;
  showToast("An answer is still being generated — press Stop or wait for it to finish first.");
  return true;
}

function scrollFeedToBottom(force = false) {
  if (!feedEl) return;
  if (force) state.autoScrollEnabled = true;
  if (!state.autoScrollEnabled) return;
  requestAnimationFrame(() => {
    feedEl.scrollTop = feedEl.scrollHeight;
    if (scrollBottomBtn) scrollBottomBtn.style.display = "none";
  });
}

if (feedEl) {
  let lastScrollTop = 0;
  feedEl.addEventListener("wheel", (e) => {
    if (e.deltaY < 0) state.autoScrollEnabled = false;
  }, { passive: true });
  feedEl.addEventListener("scroll", () => {
    const curTop = feedEl.scrollTop;
    const dist = feedEl.scrollHeight - curTop - feedEl.clientHeight;
    if (dist < 75) {
      state.autoScrollEnabled = true;
    } else if (curTop < lastScrollTop - 8) {
      // Only pause auto-scroll when user actively scrolls upward
      state.autoScrollEnabled = false;
    }
    lastScrollTop = curTop;
    if (scrollBottomBtn) {
      scrollBottomBtn.style.display = !state.autoScrollEnabled && dist > 90 ? "inline-flex" : "none";
    }
  }, { passive: true });
}
if (scrollBottomBtn) {
  scrollBottomBtn.addEventListener("click", () => scrollFeedToBottom(true));
}

// ---- The + menu (#141): Attach / Search / Create / Tools ----
// Each menu item flips its hidden checkbox (the state the rest of the page reads) and fires "change", so the chips,
// the remembered preferences and the one-Create-mode rule all follow from the same event.
const toolsMenu = toolsMenuBtn && toolsPopover ? bindMenu(toolsMenuBtn, toolsPopover, {
  onOpen: () => { workModeMenu?.close(); syncToolsMenu(); },
}) : null;
function setToolsPopoverOpen(open) {
  if (!toolsMenu) return;
  if (open) toolsMenu.open(false);
  else toolsMenu.close(false);
}
const TOOL_TOGGLES = [webSearchToggle, useKbToggle, imageModeToggle, videoModeToggle, musicModeToggle, cadModeToggle, deepThinkToggle, onDeviceToggle].filter(Boolean);
function syncToolsMenu() {
  syncCompactMenuItem();
  const inProject = Boolean(projects?.chatProject?.());
  toolsPopover?.querySelectorAll("[data-toggle]").forEach((item) => {
    const input = document.getElementById(item.dataset.toggle);
    if (input === useKbToggle) {
      // a project chat always searches its project's sources, and only them: the switch does not apply there
      if (item.dataset.title0 === undefined) item.dataset.title0 = item.getAttribute("title") || "";
      item.setAttribute("aria-disabled", inProject ? "true" : "false");
      item.title = inProject ? t(PROJECT_SOURCES_HINT) : t(item.dataset.title0);
      item.setAttribute("aria-checked", inProject || (input && input.checked) ? "true" : "false");
      return;
    }
    item.setAttribute("aria-checked", input && input.checked ? "true" : "false");
  });
  // the Create group disappears when the node can make nothing
  const createWrap = document.getElementById("toolsGroupCreateWrap");
  if (createWrap) createWrap.hidden = ![...createWrap.querySelectorAll(".tool-tile")].some((b) => b.style.display !== "none");
}
document.getElementById("compactMenuBtn")?.addEventListener("click", () => {
  toolsMenu?.close(false);
  promptInput.focus();
  compactBtn.click(); // the existing compact action
});
toolsPopover?.querySelectorAll("[data-toggle]").forEach((item) => {
  item.addEventListener("click", () => {
    const input = document.getElementById(item.dataset.toggle);
    if (!input) return;
    if (item.getAttribute("aria-disabled") === "true") {
      showToast(item.title);
      return;
    }
    input.checked = !input.checked;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    // choosing what to create is the last step: close and go back to writing; toggles stay open to combine
    if (item.getAttribute("role") === "menuitemradio" && input.checked) {
      toolsMenu?.close(false);
      promptInput.focus();
    }
  });
});

const MODE_CHIPS = [
  { el: webSearchToggle, label: "Web search", ico: "globe", ext: true },
  { el: useKbToggle, label: "Knowledge base", ico: "book" },
  { el: imageModeToggle, label: "Image", ico: "image" },
  { el: videoModeToggle, label: "Video", ico: "film" },
  { el: musicModeToggle, label: "Music", ico: "music" },
  { el: cadModeToggle, label: "3D part", ico: "cube" },
  { el: deepThinkToggle, label: "Deep thinking", ico: "brain" },
  { el: onDeviceToggle, label: "On this device", ico: "smartphone" },
];
const PROJECT_SOURCES_HINT = "In a project chat the project's sources are always searched, and only them.";
function renderActiveModeChips() {
  syncToolsMenu();
  if (!activeModeChips) return;
  const hadFocus = activeModeChips.contains(document.activeElement);
  const inProject = Boolean(projects?.chatProject?.());
  activeModeChips.innerHTML = "";
  MODE_CHIPS.forEach(({ el, label, ico, ext }) => {
    if (el && el === useKbToggle && inProject) {
      // in place of the Knowledge base chip: what a project chat searches, with nothing to switch off
      const chip = document.createElement("span");
      chip.className = "mode-chip mode-chip-fixed";
      chip.dataset.mode = "projectSources";
      chip.title = t(PROJECT_SOURCES_HINT);
      chip.innerHTML = `${icon(ico, 14)}<span></span>`;
      chip.querySelector("span").textContent = t("Project sources (always on)");
      activeModeChips.appendChild(chip);
      return;
    }
    if (!el || !el.checked) return;
    const chip = document.createElement("span");
    chip.className = ext ? "mode-chip ext" : "mode-chip";
    chip.dataset.mode = el.id;
    chip.innerHTML = `${icon(ico, 14)}<span></span><button class="chip-x" type="button">${icon("x", 14)}</button>`;
    chip.querySelector("span").textContent = t(label);
    const x = chip.querySelector(".chip-x");
    x.setAttribute("aria-label", `${t("Remove")}: ${t(label)}`);
    x.addEventListener("click", () => {
      el.checked = false;
      el.dispatchEvent(new Event("change", { bubbles: true }));
      promptInput.focus();
    });
    activeModeChips.appendChild(chip);
  });
  if (hadFocus && !activeModeChips.contains(document.activeElement)) promptInput.focus();
}
TOOL_TOGGLES.forEach((el) => el.addEventListener("change", renderActiveModeChips));
// image / printable part / video / music are one choice at a time, and only for the next message: a later ordinary question
// must not silently become another image or part job
const ONE_SHOT_MODES = [imageModeToggle, cadModeToggle, videoModeToggle, musicModeToggle].filter(Boolean);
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

let mediaRetry = 0;
async function loadMediaStatus() {
  try {
    const res = await apiFetch("/api/media");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    mediaRetry = 0;
    const data = await res.json();
    media.images = Boolean(data.images);
    media.speech = Boolean(data.speech && data.speech.transcription);
    media.tts = Boolean(data.speech && data.speech.speech);
    media.video = Boolean(data.video);
    // voice mode: needs transcription and a voice (a local Piper voice or the speech server)
    media.voice = Boolean(data.voice && data.voice.transcription && data.voice.tts);
    const voiceModeBtn = document.getElementById("voiceModeBtn");
    // shown whenever the node can talk: a browser without the microphone (no HTTPS, an in-app browser) hears why
    // when the button is tapped, instead of the button silently missing
    const voiceOk = media.voice;
    if (voiceModeBtn) voiceModeBtn.style.display = voiceOk ? "" : "none";
    const voiceQuick = document.getElementById("voiceModeQuickBtn");
    if (voiceQuick) voiceQuick.style.display = voiceOk ? "" : "none";
    media.music = Boolean(data.music);
    if (micBtn) micBtn.title = t(media.speech ? "Voice dictation (on the server)" : "Voice dictation");
    applyCreateModes();
  } catch (_) {
    // asked once at start: a failed answer (network waking up, the server restarting) hid voice and images
    // until a reload, so it is asked again a few times
    if (mediaRetry < 6) setTimeout(loadMediaStatus, 2000 * 2 ** mediaRetry++);
  }
}
loadMediaStatus();
// 3D parts need Node.js on the node (OpenSCAD itself installs on first use): without it the tile is hidden
async function loadCadStatus() {
  try {
    const res = await apiFetch("/api/cad/status");
    if (!res.ok) return;
    const st = await res.json();
    const label = document.getElementById("cadModeLabel");
    const usable = Boolean(st.available || st.node);
    // without Node.js the tile stays, disabled, and says what is missing
    if (label) {
      if (!label.dataset.titleOk) label.dataset.titleOk = label.title;
      label.setAttribute("aria-disabled", usable ? "false" : "true");
      label.title = usable ? label.dataset.titleOk : t(st.hint || "Install Node.js (nodejs.org) to render parts.");
      const hint = document.getElementById("cadModeHint");
      if (hint) hint.hidden = usable;
    }
    if (!usable && cadModeToggle?.checked) {
      cadModeToggle.checked = false;
      renderActiveModeChips();
    }
    applyCreateModes();
  } catch (_) { /* keep the tile: the job explains what is missing */ }
}
loadCadStatus();
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !media.voice) { mediaRetry = 0; loadMediaStatus(); }
});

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
    // with a resubmit key: a reconnect gets the first request's image instead of drawing a second one
    const res = await submitJob("/v1/images/generations", chatJobBody({ prompt: text, size: "1280x768" }));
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
      <div class="gen-image-meta"><span data-no-i18n>${escapeHtml(data.size || "")}</span> · ${secs} s${data.localmesh_node ? ` · ${escapeHtml(t("On"))} <span data-no-i18n>${escapeHtml(data.localmesh_node)}</span>` : ""} · <a href="${src}" download="localmesh-image.png">${escapeHtml(t("Download"))}</a></div>`;
    if (data.localmesh_route_notice) {
      // "there, else here" fell back to this node (#151): said with the image
      const note = document.createElement("div");
      note.className = "step-notice";
      note.textContent = t(data.localmesh_route_notice);
      answer.prepend(note);
    }
  } catch (err) {
    answer.innerHTML = `<div class="error-text">${escapeHtml(t("Image not created:"))} ${escapeHtml(err.message || String(err))}</div>`;
  } finally {
    ribbon.remove();
    scrollFeedToBottom(true);
  }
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
  const home = display !== "none";
  appShell.classList.toggle("has-messages", !home);
  if (home) {
    state.chatTitle = "";
    if (home_) home_.refresh();
  } else if (!state.chatTitle) {
    state.chatTitle = t("New chat");
  }
  if (projects) projects.onEmptyState(home);
  renderTopbar();
}

// Welcome / demo banner can be dismissed (remembered per banner text, so new warnings still show).
const onboardingDismissBtn = document.getElementById("onboardingDismissBtn");
function bannerKey() {
  return "lm_banner_dismissed:" + (onboardingBanner?.dataset.state || "");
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
  // the toast is translated by the i18n observer right after it is added: announce the text shown
  setTimeout(() => announce(t.textContent), 0);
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
// desktop with the Canvas open: the chat/Canvas split handle (arrow keys, drag, double click; kept per device)
const splitHandle = document.getElementById("splitHandle");
initSplit({ shell: appShell, handle: splitHandle, prefGet: (k, d) => prefGet(k, d), prefSet: (k, v) => prefSet(k, v) });

// Theme, Experience Mode (Casual | Pro) & Telemetry Persistence
function setUxMode(mode, notify = false) {
  const ux = mode === "pro" ? "pro" : "casual";
  document.body.dataset.ux = ux;
  syncCompactMenuItem();
  localStorage.setItem("lm_ux", ux);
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
  const railTheme = document.getElementById("railThemeBtn");
  if (railTheme) railTheme.innerHTML = icon(theme === "light" ? "moon" : "sun", 18);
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
function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  prefSet("lm_theme", next);
  applyTheme(next);
}
themeToggleBtn.addEventListener("click", toggleTheme);
document.getElementById("railThemeBtn")?.addEventListener("click", toggleTheme);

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
renderActiveModeChips();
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
// Below 1024 px the sidebar is a drawer over the chat; on desktop with the Canvas open it is a 56 px rail and the
// menu button opens the full list over it; otherwise the menu button collapses it in place.
function sidebarIsDrawer() {
  return !isDesktop() || appShell.classList.contains("canvas-open") || appShell.classList.contains("cite-open");
}
function canvasIsSheet() {
  return !isDesktop() && appShell.classList.contains("canvas-open");
}
sidebarToggleBtn.addEventListener("click", () => {
  if (sidebarIsDrawer()) appShell.classList.toggle("mobile-drawer-open");
  else appShell.classList.toggle("sidebar-collapsed");
});
document.getElementById("drawerCloseBtn")?.addEventListener("click", () => appShell.classList.remove("mobile-drawer-open"));
mobileBackdrop.addEventListener("click", () => {
  if (appShell.classList.contains("mobile-drawer-open")) appShell.classList.remove("mobile-drawer-open");
  else if (!isDesktop() && citations.isOpen()) citations.close();
  else if (canvasIsSheet()) canvas.close();
});
// the rail (desktop with the Canvas open)
document.getElementById("railNewChatBtn")?.addEventListener("click", () => newChatBtn.click());
document.getElementById("railChatsBtn")?.addEventListener("click", () => appShell.classList.add("mobile-drawer-open"));
document.getElementById("railSearchBtn")?.addEventListener("click", () => palette.open());
document.getElementById("railSettingsBtn")?.addEventListener("click", () => statusPillBtn.click());

// Drawer and Canvas sheet are modal layers: focus moves in, Tab stays in, focus goes back on close.
// They are opened and closed from many places (class changes on the shell), so one observer handles them.
const sidebarEl = document.querySelector(".sidebar");
const canvasPaneEl = document.getElementById("canvasPane");
const layers = { drawer: null, sheet: null, canvasWasOpen: false };
function syncLayers(crossing = false) {
  const drawerOpen = appShell.classList.contains("mobile-drawer-open");
  sidebarToggleBtn.setAttribute("aria-expanded", String(drawerOpen || (!sidebarIsDrawer() && !appShell.classList.contains("sidebar-collapsed"))));
  if (drawerOpen && !layers.drawer) {
    layers.drawer = trapFocus(sidebarEl, { initial: () => document.getElementById("drawerCloseBtn"), returnTo: sidebarToggleBtn });
  } else if (!drawerOpen && layers.drawer) {
    layers.drawer();
    layers.drawer = null;
  }
  const sheet = canvasIsSheet() && !drawerOpen;
  canvasPaneEl.setAttribute("role", sheet ? "dialog" : "region");
  if (sheet) canvasPaneEl.setAttribute("aria-modal", "true");
  else canvasPaneEl.removeAttribute("aria-modal");
  canvasSentinel.tabIndex = sheet ? 0 : -1;
  if (sheet && !layers.sheet) {
    // the window crossed below 1024 px with the Canvas open: someone typing in the message box keeps the
    // focus (Tab still goes into the sheet)
    layers.sheet = trapFocus(canvasPaneEl, {
      initial: () => document.getElementById("canvasCloseBtn"),
      moveFocus: !(crossing && document.activeElement === promptInput),
    });
  } else if (!sheet && layers.sheet) {
    layers.sheet();
    layers.sheet = null;
  }
  // desktop: a closed Canvas gives the focus to its button (or the message box when the button is hidden)
  const canvasOpen = appShell.classList.contains("canvas-open");
  if (layers.canvasWasOpen && !canvasOpen && isDesktop()) {
    const active = document.activeElement;
    if (!active || active === document.body || canvasPaneEl.contains(active)) {
      const btn = document.getElementById("toggleCanvasBtn");
      (btn && !btn.hidden && btn.getClientRects().length ? btn : promptInput).focus({ preventScroll: true });
    }
  }
  layers.canvasWasOpen = canvasOpen;
}
// Tab out of a mini-app's iframe lands on the sentinel after it: back to the sheet's first control
const canvasSentinel = document.getElementById("canvasSentinel");
canvasSentinel.addEventListener("focus", () => focusables(canvasPaneEl)[0]?.focus());
new MutationObserver(() => syncLayers()).observe(appShell, { attributes: true, attributeFilter: ["class"] });
onLayoutChange(() => {
  appShell.classList.remove("mobile-drawer-open");
  syncLayers(true);
});
// swipe the sheet down by its grab bar or header to close it
(() => {
  let startY = null;
  const grabZone = (el) => el && (el.closest(".canvas-grab") || el.closest(".canvas-header"));
  canvasPaneEl.addEventListener("touchstart", (e) => {
    startY = canvasIsSheet() && grabZone(e.target) && e.touches.length === 1 ? e.touches[0].clientY : null;
  }, { passive: true });
  canvasPaneEl.addEventListener("touchend", (e) => {
    if (startY === null) return;
    const dy = (e.changedTouches[0]?.clientY ?? startY) - startY;
    startY = null;
    if (dy > 80) canvas.close();
  }, { passive: true });
})();

// System & Models Modal
let releaseModal = null;
function openModal(tabName = "models") {
  if (document.getElementById("hubPanel")?.classList.contains("open")) document.getElementById("hubCloseBtn").click();
  const opener = document.activeElement;
  appShell.classList.remove("mobile-drawer-open");
  systemModal.classList.add("open");
  switchModalTab(tabName);
  if (!releaseModal) {
    // a control in the closed drawer cannot take the focus back: the menu button does
    const back = opener && opener.closest && opener.closest(".sidebar") && !isDesktop() ? sidebarToggleBtn : opener;
    releaseModal = trapFocus(systemModal.querySelector(".modal"), { initial: () => document.getElementById("modalCloseBtn"), returnTo: back });
  }
}
function closeModal() {
  const wasOpen = systemModal.classList.contains("open");
  systemModal.classList.remove("open");
  if (releaseModal) { releaseModal(wasOpen); releaseModal = null; }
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
  if (tabName === "memory") loadMemoryPanel();
  if (tabName === "diag") diagLend.refresh();
}

statusPillBtn.addEventListener("click", () => openModal("models"));
// a project's Results tab → New run: the code agent with that project picked (#152)
window.addEventListener("lm:open-code-agent", (e) => {
  openModal("agent");
  setAgentProject(e.detail?.projectId || "");
});
modalCloseBtn.addEventListener("click", closeModal);
systemModal.addEventListener("click", (e) => {
  if (e.target === systemModal) closeModal();
});
document.querySelectorAll(".modal-tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchModalTab(btn.dataset.tab));
});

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
  state.lastSystemData = data;
  const hw = data.hardware;
  state.budgetGb = hw.safe_memory_budget_gb;
  tierSelect.value = String(hw.tier);
  if (data.context_preset) contextPresetSelect.value = data.context_preset;
  if (data.context_budget) {
    const cb = data.context_budget;
    contextBudgetInfo.textContent = `Handoff: ${cb.handoff_token_budget} tok · History: ${cb.max_history_chars} chars (${cb.max_turns} turns) · Files: ${cb.max_doc_chars} chars · Output: ${cb.max_output_tokens} tok`;
  }

  renderVariant(data.variant);
  if (Array.isArray(data.chat_models)) {
    state.chatModels = data.chat_models;
    renderWorkModeChip();
  }

  const gpuShort = hw.gpus.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : `CPU (${hw.ram_total_gb} GB)`;
  const readyCount = data.specialists.filter((s) => s.downloaded).length;
  statusPillTitle.textContent = `${gpuShort} · Tier ${hw.tier}`;
  statusPillSub.textContent = `${readyCount}/${data.specialists.length} models ready · ${state.budgetGb} GB${data.gpu_busy ? " · GPU busy" : ""}`;

  // First run and demo: one line on Home with one link; the link says what to do next
  renderBanner(data, readyCount);
  state.readyModels = readyCount;
  renderTopbar();
  applyCreateModes(); // re-renders Home too (the 3D part follows whether a chat model is ready)

  document.getElementById("hwGrid").innerHTML = `
    <div class="hw-stat"><div class="hw-stat-k">CPU</div><div class="hw-stat-v">${hw.cpu_cores_physical}C / ${hw.cpu_cores_logical}T</div></div>
    <div class="hw-stat"><div class="hw-stat-k">RAM</div><div class="hw-stat-v">${hw.ram_total_gb} GB</div></div>
    <div class="hw-stat"><div class="hw-stat-k">Mode</div><div class="hw-stat-v">${data.mode === "real" ? "Real (GGUF)" : "Simulated"}</div></div>
    <div class="hw-stat"><div class="hw-stat-k">Budget</div><div class="hw-stat-v">${state.budgetGb} GB</div></div>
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
      ? `<div style="font-size:var(--fs-2xs);color:var(--accent-2);margin-top:2px;">Shared GGUF with ${escapeHtml(sharedWith.join(", "))}${s.has_mmproj ? " + Vision projector" : ""}</div>`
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
    const missingSpecs = (state.lastSystemData?.specialists || []).filter((s) => !s.downloaded);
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
  getSystemData: () => state.lastSystemData,
  reloadSystem: () => loadSystemInfo(),
  onSendExample: (text) => sendPrompt(text),
  toast: (msg) => showToast(msg),
});
// Real mode: the banner's link opens the guided setup; demo mode: it says how to start with the real models.
onboardingBtn.addEventListener("click", () => {
  if (onboardingBanner.dataset.state === "demo") {
    onboardingHelp.hidden = !onboardingHelp.hidden;
    onboardingBtn.setAttribute("aria-expanded", String(!onboardingHelp.hidden));
    return;
  }
  onboarding.open();
});
const BANNERS = {
  demo: { title: "Demo mode", text: ": simulated answers.", link: "Use the real models",
    help: "Restart with `localmesh serve --real` (or open the `localmesh app`) to answer with the models on this computer." },
  engine: { title: "First run", text: ": the engine and the models are not installed yet.", link: "Set up" },
  models: { title: "No models yet", text: ": download them to start chatting.", link: "Set up" },
};
function renderBanner(data, readyCount) {
  let key = "";
  if (data.mode !== "real") key = "demo";
  else if (!data.engine_installed) key = "engine";
  else if (readyCount === 0) key = "models";
  onboardingBanner.dataset.state = key;
  if (!key) {
    onboardingBanner.classList.remove("show");
    return;
  }
  const b = BANNERS[key];
  onboardingTitle.textContent = t(b.title);
  onboardingText.textContent = t(b.text);
  onboardingBtn.textContent = t(b.link);
  onboardingHelp.textContent = b.help ? t(b.help) : "";
  if (!b.help) onboardingHelp.hidden = true;
  // the demo link shows the help line below it; the setup link opens the guided setup
  if (b.help) onboardingBtn.setAttribute("aria-expanded", String(!onboardingHelp.hidden));
  else onboardingBtn.removeAttribute("aria-expanded");
  onboardingBanner.classList.toggle("show", !bannerDismissed());
}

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
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.nodeOffline = false;
    applySystemData(await res.json());
  } catch (_) {
    state.nodeOffline = true;
    renderTopbar();
  }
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
      listEl.innerHTML = `<div class="hint">No GGUF models downloaded on disk yet.</div>`;
      return;
    }

    listEl.innerHTML = files
      .map((f) => {
        const badge = f.in_catalog
          ? `<span style="font-size:var(--fs-2xs);color:var(--ok);margin-left:6px;">Active</span>`
          : `<span style="font-size:var(--fs-2xs);color:var(--warn);margin-left:6px;">Unused / Legacy</span>`;
        const sizeLabel = f.size_gb >= 0.1 ? `${f.size_gb} GB` : `${f.size_mb} MB`;
        return `
          <div class="mesh-row">
            <div style="min-width:0;overflow:hidden;">
              <div style="font-size:var(--fs-sm);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}${badge}</div>
              <div style="font-size:var(--fs-2xs);color:var(--muted);">${sizeLabel}${f.model_ids && f.model_ids.length ? " · " + escapeHtml(f.model_ids.join(", ")) : ""}</div>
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
  if (sparkEl) sparkEl.innerHTML = renderSparkline(state.tpsHistory);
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
      html += `<div class="hint" style="margin-top:6px;">Loaded in local VRAM: <strong>${escapeHtml(d.loaded_models.join(", "))}</strong></div>`;
    } else {
      html += `<div class="hint" style="margin-top:6px;">No models currently pinned in local VRAM (lazy-loads on first prompt).</div>`;
    }
    box.innerHTML = html;

    const meshDiagEl = document.getElementById("meshDiagSection");
    if (meshDiagEl && Array.isArray(d.mesh_nodes) && d.mesh_nodes.length) {
      const sum = d.mesh_summary || {};
      const summaryHtml = `
        <div class="box" style="margin-bottom:8px;">
          <div class="row-between" style="margin-bottom:6px;">
            <strong class="text-md">Entire Mesh Hardware Telemetry</strong>
            <span style="font-size:var(--fs-xs);color:var(--accent);font-weight:700;">${num(sum.online_nodes, "1")}/${num(sum.total_nodes, "1")} online · Target: ${escapeHtml(sum.preferred_node || "auto")}</span>
          </div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:var(--fs-xs);color:var(--muted);">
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
                <div class="row">
                  <strong>${escapeHtml(node.name)}</strong>
                  <span style="font-size:var(--fs-2xs);color:var(--muted);">${node.is_local ? "[local]" : `[${escapeHtml(node.url)}]`}</span>
                </div>
                <div style="font-size:var(--fs-xs);color:var(--text);margin-top:2px;">${gpuStr}</div>
                <div style="font-size:var(--fs-2xs);color:var(--muted);margin-top:2px;">${[cpuStr, ramStr, modelsStr].filter(Boolean).join(" · ")}</div>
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

// Top bar: menu · title button (node status dot + chat title, or the node on Home) · search · Canvas.
// The dot is ok / warn / err for the node, and the button's label spells the state out.
let lastNodeState = "";
function nodeStatus() {
  const d = state.lastSystemData;
  if (state.nodeOffline) return { level: "err", text: t("Node not reachable"), short: t("offline") };
  if (!d) return { level: "pending", text: t("Connecting to the node…"), short: "" };
  const ready = state.readyModels || 0;
  const models = ready === 1 ? t("1 model ready") : t(`${ready} models ready`);
  if (d.mode !== "real") return { level: "warn", text: t("Demo mode: simulated answers"), short: t("demo") };
  if (!d.engine_installed || ready === 0) return { level: "warn", text: t("No models ready"), short: t("no models") };
  if (state.targetNote) return { level: "warn", text: state.targetNote, short: models };
  return { level: "ok", text: models, short: models };
}
function renderTopbar() {
  const pill = document.getElementById("activeTargetPill");
  const topbarTitleEl = document.getElementById("topbarTitle");
  const topbarSubEl = document.getElementById("topbarSub");
  if (!pill || !topbarTitleEl) return;
  const st = nodeStatus();
  document.querySelectorAll("[data-node-dot]").forEach((dot) => { dot.dataset.state = st.level; });
  const node = (state.lastSystemData && state.lastSystemData.node_name) || t("This computer");
  const home = !document.getElementById("appShell").classList.contains("has-messages");
  const viewTitle = home && projects ? projects.topbarTitle() : null;
  const title = viewTitle || (home ? node : state.chatTitle || t("New chat"));
  topbarTitleEl.textContent = title;
  topbarSubEl.textContent = home && st.short ? `· ${st.short}` : "";
  topbarSubEl.hidden = !home || !st.short;
  pill.setAttribute("aria-label", `${title}. ${home ? "" : `${node}: `}${st.text}. ${t("Node and model details")}`);
  pill.title = `${node}: ${st.text}${state.targetDetail ? ` · ${state.targetDetail}` : ""}`;
  const railSettings = document.getElementById("railSettingsBtn");
  if (railSettings) railSettings.setAttribute("aria-label", `${t("Settings")} · ${node}: ${st.text}`);
  // a change of the node's state (not the first reading) is announced
  const key = `${st.level}|${st.text}`;
  if (lastNodeState && key !== lastNodeState && st.level !== "pending") announce(`${node}: ${st.text}`);
  lastNodeState = st.level === "pending" ? lastNodeState : key;
}
function setChatTitle(title) {
  state.chatTitle = String(title || "").replace(/\s+/g, " ").trim().slice(0, 80);
  renderTopbar();
}

function updateActiveTargetPill(meshData = null, catalogue = null) {
  if (!activeTargetPill) return;
  state.targetNote = "";
  const hw = state.lastSystemData?.hardware;
  const localGpu = hw?.gpus?.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : hw ? `CPU · T${hw.tier}` : "Local";
  const localCoder = (state.lastSystemData?.specialists || []).find((s) => s.role === "coder");
  const localModel = localCoder ? localCoder.name : "";
  const pref = meshData?.preferred_node || "auto";
  const onlinePeers = (meshData?.peers || []).filter((p) => p.online);

  if (pref !== "auto" && pref !== "local") {
    const forced = onlinePeers.find((p) => p.name.toLowerCase() === pref.toLowerCase());
    const catState = (catalogue?.peers || []).find((p) => p.name.toLowerCase() === pref.toLowerCase())?.state;
    if (forced && catState !== "unauthorized" && catState !== "incompatible") {
      state.targetDetail = `Mesh → ${forced.name} (${forced.tier_label || "Remote"})`;
      renderTopbar();
      return;
    }
    // the backend refuses to send (it never runs a pinned request here instead): say exactly that
    state.targetNote = catState === "unauthorized"
      ? t(`${pref} refuses this node's access: nothing will be sent`)
      : catState === "incompatible"
        ? t(`${pref} runs an incompatible version: nothing will be sent`)
        : t(`${pref} is offline: nothing will be sent`);
    state.targetDetail = `${pref} → ${t("not sent")}`;
    renderTopbar();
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
      state.targetDetail = `Mesh Auto → ${better.name}`;
      renderTopbar();
      return;
    }
  }

  state.targetDetail = `Local · ${localGpu}${localModel ? ` · ${localModel}` : ""}`;
  renderTopbar();
}

let meshRecheck = 0;
async function loadMeshInfo() {
  const box = document.getElementById("meshList");
  const topoEl = document.getElementById("meshTopology");
  try {
    const [res, catRes, fwdRes] = await Promise.all([apiFetch("/api/mesh"), apiFetch("/api/mesh/catalogue").catch(() => null),
      apiFetch("/api/mesh/forward").catch(() => null)]);
    const data = await res.json();
    // media forwarding rules (#151): null on older nodes, so the controls are not shown there
    const forward = fwdRes && fwdRes.ok ? await fwdRes.json().catch(() => null) : null;
    // the capability catalogue: from the node's cache, so it never waits for a peer (null on older nodes)
    const catalogue = catRes && catRes.ok ? await catRes.json().catch(() => null) : null;
    const catOf = (name) => (catalogue?.peers || []).find((p) => p.name === name) || null;
    updateActiveTargetPill(data, catalogue);
    renderSelfCaps(document.getElementById("selfCaps"), catalogue?.self || null);
    routeLineApi?.refreshNow();
    // peers not fetched yet ("configured"): look again once the background fetch has had time to finish
    if ((catalogue?.peers || []).some((p) => p.state === "configured") && meshRecheck < 3) {
      meshRecheck += 1;
      setTimeout(loadMeshInfo, 3000);
    } else if (!(catalogue?.peers || []).some((p) => p.state === "configured")) meshRecheck = 0;
    if (topoEl) {
      const hw = state.lastSystemData?.hardware;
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
      const curTier = state.lastSystemData?.hardware?.tier;
      const showApplyTier = typeof curTier === "number" && a.recommended_tier !== curTier;
      const modelsHtml = (a.recommended_models || []).length
        ? `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">${a.recommended_models
            .map((m) => `<span style="font-size:var(--fs-2xs);padding:2px 7px;border-radius:var(--r-pill);background:var(--surface-2);border:1px solid var(--border);color:var(--text);">${escapeHtml(m)}</span>`)
            .join("")}</div>`
        : "";
      const cmdHtml = a.suggested_command
        ? `<div class="mono-box" style="margin-top:7px;">${escapeHtml(a.suggested_command)}</div>`
        : "";
      const applyBtnHtml = showApplyTier
        ? `<button id="applyRecommendedTierBtn" class="btn-pull" type="button" style="padding:4px 10px;font-size:var(--fs-xs);">Apply Tier ${a.recommended_tier}</button>`
        : "";
      advisorEl.style.display = "block";
      advisorEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
          <div class="row">
            <span style="font-size:var(--fs-2xs);font-weight:700;text-transform:uppercase;letter-spacing:0.04em;padding:2px 7px;border-radius:var(--r-pill);background:rgba(16,185,129,0.2);color:var(--accent);">${escapeHtml(a.mode_label)}</span>
            <span class="hint">Mesh memory: <strong>~${num(a.combined_memory_gb)} GB</strong></span>
          </div>
          ${applyBtnHtml}
        </div>
        <div style="font-weight:700;color:var(--text);margin-bottom:3px;">${escapeHtml(a.headline)}</div>
        <div style="font-size:var(--fs-xs);color:var(--muted);line-height:1.45;">${escapeHtml(a.rationale)}</div>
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
      box.innerHTML = `<div style="font-size:var(--fs-md);color:var(--muted);">Single-node mode active.<br/>Click <strong>Scan LAN / Tailscale</strong> or add a Tailscale / Ollama / PAIR peer URL below.</div>`;
      return;
    }
    box.innerHTML = data.peers
      .map((p) => {
        const warm = p.loaded_roles && p.loaded_roles.length ? ` · warm: ${escapeHtml(p.loaded_roles.join(", "))}` : "";
        const jobs = p.online ? ` · jobs: ${num(p.active_jobs, "0")}` : "";
        return `
      <div class="mesh-row device-row">
        <div class="device-main">
          <strong>${escapeHtml(p.name)}</strong> <span style="font-size:var(--fs-2xs);color:var(--accent);">[${escapeHtml(p.engine || "localmesh")}]</span>
          <div class="hint">${escapeHtml(p.url)}${warm}${jobs}</div>
          ${peerCatalogueHtml(catOf(p.name))}
          ${(p.engine || "localmesh") === "localmesh" ? forwardControlsHtml(p.name, forward) : ""}
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <span style="color:${p.online ? "var(--ok)" : "var(--err)"};font-weight:700;font-size:0.78rem;">
            ${p.online ? `● ${num(p.latency_ms)} ms` : "○ Offline"}
          </span>
          <button class="btn-ghost btn-remove-peer" type="button" data-peer-name="${escapeHtml(p.name)}" title="Remove peer" style="padding:2px 7px;font-size:var(--fs-xs);">×</button>
        </div>
      </div>`;
      })
      .join("");
    bindForwardControls(box, () => { loadMeshInfo(); routeLineApi?.refreshNow(); });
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
        lanDiscoveredList.innerHTML = `<div class="hint">No LAN peers found. Make sure the remote node runs with <code>--host 0.0.0.0</code>.</div>`;
      } else {
        lanDiscoveredList.innerHTML = items
          .map(
            (d) => `
          <div class="mesh-row">
            <div><strong>${escapeHtml(d.name)}</strong><div class="hint">${escapeHtml(d.url)} · ${escapeHtml(d.tier_label || "Tier " + d.tier)}</div></div>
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
      pairPinBox.innerHTML = `Pairing PIN for <strong>${escapeHtml(d.node_name)}</strong>: <code style="font-size:1.05rem;font-weight:800;color:var(--accent);">${escapeHtml(d.pin)}</code> (valid 2 min, 5 attempts).<br/><span style="color:var(--muted);font-size:var(--fs-xs);">On the other device: Mesh → enter this node's URL + PIN → Add Peer.</span>`;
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

// The node default (Settings · Models): which chat model answers when a chat is on Auto, and for IDEs and the API
// (/v1). The composer never changes it: each chat has its own model (#149), chosen in the work-mode chip.
const variantSelect = document.getElementById("variantSelect");
function renderVariant(v) {
  const row = document.getElementById("variantRow");
  if (!row || !variantSelect) return;
  row.hidden = !(v && v.available);
  if (!v || !v.available) return;
  variantSelect.options[1].textContent = `${t("Alternate model")} (${v.alt_model})`;
  variantSelect.value = v.default === "alt" ? "alt" : "main";
}
variantSelect?.addEventListener("change", async () => {
  const want = variantSelect.value;
  try {
    const res = await apiFetch("/api/gpu/variant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ default: want }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    renderVariant(data);
    showToast(want === "alt" ? t("This node now defaults to the alternate model") : t("This node now defaults to the main model"));
    loadSystemInfo(); // the chat models' "default" mark moves with it
  } catch (err) {
    variantSelect.value = want === "alt" ? "main" : "alt";
    showToast(t("Could not change the chat model:") + " " + (err.message || err));
  }
});

// ---- The chat's own model (#149): per chat, saved with it, Auto for a new chat; never the node default ----
/**
 * Models chosen in chats the server does not have yet (no message sent, or the first turn not saved), kept in
 * localStorage["lm_model_pref:<sessionId>"] beside the chat's draft: sent with the next request (the server saves
 * it when that turn creates the chat), else PATCHed once the chat exists. "" means Auto; undefined: nothing pending.
 */
const MODEL_PREF_PREFIX = "lm_model_pref:";
const pendingModelPrefs = {
  get(sid) {
    try {
      const raw = localStorage.getItem(MODEL_PREF_PREFIX + sid);
      if (raw === null) return undefined;
      const v = JSON.parse(raw);
      return typeof v?.id === "string" ? v.id : undefined;
    } catch (_) { return undefined; }
  },
  set(sid, id) {
    try {
      localStorage.setItem(MODEL_PREF_PREFIX + sid, JSON.stringify({ id: id || "", at: Date.now() }));
      const keys = [];
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (k && k.startsWith(MODEL_PREF_PREFIX)) keys.push(k);
      }
      if (keys.length > 40) {
        const at = (k) => { try { return Number(JSON.parse(localStorage.getItem(k))?.at) || 0; } catch (_) { return 0; } };
        keys.sort((x, y) => at(x) - at(y)).slice(0, keys.length - 40).forEach((k) => localStorage.removeItem(k));
      }
    } catch (_) { /* storage full or blocked: kept for this page only */ }
  },
  delete(sid) {
    try { localStorage.removeItem(MODEL_PREF_PREFIX + sid); } catch (_) {}
  },
};
function chatModelById(id) {
  return (state.chatModels || []).find((m) => m.id === id) || null;
}
function chatModelLabel() {
  if (!state.chatModelPref) return t("Auto");
  const m = chatModelById(state.chatModelPref);
  return m ? m.name : state.chatModelPref;
}
/** The open chat changed (opened, new, restored): its model comes with it (a pending choice first). */
function setOpenChatModel(pref) {
  const pending = pendingModelPrefs.get(state.sessionId);
  state.chatModelPref = (pending !== undefined ? pending : pref) || null;
  renderWorkModeChip();
}
/** PATCH the chat's model. True when saved; false when the chat is not on the server yet (kept pending). */
async function saveChatModel(sid, id) {
  const res = await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_pref: id || null }),
  });
  if (res.status === 404) {
    pendingModelPrefs.set(sid, id);
    return false;
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  pendingModelPrefs.delete(sid);
  const row = (state.allSessions || []).find((s) => s.session_id === sid);
  if (row) row.model_pref = id || null;
  return true;
}
async function chooseChatModel(id) {
  const sid = state.sessionId;
  const prev = state.chatModelPref;
  state.chatModelPref = id || null;
  renderWorkModeChip();
  // a chat the server does not have yet (no message, or its first answer still running or not saved): the choice
  // waits in pendingModelPrefs and goes with the next request; no request that would only answer 404
  const known = (state.allSessions || []).some((s) => s.session_id === sid)
    || state.chatTranscript.some((m) => m.role === "assistant");
  if (!known) {
    pendingModelPrefs.set(sid, id);
    return;
  }
  try {
    await saveChatModel(sid, id);
  } catch (err) {
    if (state.sessionId === sid) {
      state.chatModelPref = prev;
      renderWorkModeChip();
    }
    showToast(t("Could not change the chat model:") + " " + (err.message || err));
  }
}
/** After a saved turn: a choice made while the chat did not exist yet is stored now (unless it was the one sent). */
async function settlePendingModel(sid, sent) {
  const pending = pendingModelPrefs.get(sid);
  if (pending === undefined) return;
  if ((pending || null) === (sent || null)) {
    pendingModelPrefs.delete(sid);
    return;
  }
  try { await saveChatModel(sid, pending); } catch (_) { /* stays pending: sent with the next request */ }
}

// ---- The work-mode chip in the composer (#141): Mode (#profileSelect) and Model (the chat's own, #149) ----
const workModeBtn = document.getElementById("workModeBtn");
const workModeMenuEl = document.getElementById("workModeMenu");
const workModeLabel = document.getElementById("workModeLabel");
// English names by value (the options' own text may already be translated in the page)
const WORK_MODES = [
  ["general", "Auto", "Auto"],
  ["analyst", "Data Analyst", "Data Analyst (Charts)"],
  ["developer", "Developer", "Developer"],
  ["writer", "Writer", "Writer"],
];
function renderWorkModeChip() {
  if (!workModeLabel) return;
  // the chat's model ("Auto" or its short name), after the mode when it is not the general one
  const mode = WORK_MODES.find(([v]) => v === profileSelect.value);
  const modeLabel = t(mode ? mode[1] : profileSelect.selectedOptions[0]?.textContent || "Auto");
  const model = chatModelLabel();
  workModeLabel.textContent = profileSelect.value === "general" ? model : `${modeLabel} · ${model}`;
  workModeBtn.dataset.modelPref = state.chatModelPref || "";
  workModeBtn.setAttribute("aria-label", `${t("Mode and model")}: ${workModeLabel.textContent}`);
}
/** The node that runs the chat model: this one, or the mesh peer the requests go to. */
function chatNodeLabel() {
  const hw = state.lastSystemData?.hardware;
  const gpu = hw?.gpus?.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : hw ? `CPU · T${hw.tier}` : "";
  const coder = (state.lastSystemData?.specialists || []).find((sp) => sp.role === "coder");
  // the top bar's target ("Local · GPU · model", "Mesh → peer"): the model is already the item's own label
  let pill = document.getElementById("activeTargetPill")?.textContent.replace(/^●\s*/, "").trim() || "";
  if (coder?.name && pill.endsWith(` · ${coder.name}`)) pill = pill.slice(0, -` · ${coder.name}`.length);
  return pill || (gpu ? `${t("This node")} · ${gpu}` : t("This node"));
}
function workModeItem(role, label, sub, checked, { literal = false } = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "tool-row work-mode-item";
  b.setAttribute("role", role);
  if (role !== "menuitem") b.setAttribute("aria-checked", checked ? "true" : "false");
  b.innerHTML = `<span class="tool-row-left"><span><span class="wm-label"></span><span class="wm-sub" data-no-i18n></span></span></span>`
    + (role === "menuitem" ? "" : `<span class="wm-check">${icon("check", 15)}</span>`);
  const labelEl = b.querySelector(".wm-label");
  labelEl.textContent = label;
  if (literal) labelEl.setAttribute("data-no-i18n", ""); // a model's name: never run through the dictionary
  const subEl = b.querySelector(".wm-sub");
  if (sub) subEl.textContent = sub;
  else subEl.remove();
  return b;
}
function buildWorkModeMenu() {
  workModeMenuEl.innerHTML = "";
  const group = (id, title) => {
    const g = document.createElement("div");
    g.className = "tools-group";
    g.setAttribute("role", "group");
    g.setAttribute("aria-labelledby", id);
    g.innerHTML = `<div id="${id}" class="tools-group-title"></div>`;
    g.firstChild.textContent = t(title);
    workModeMenuEl.appendChild(g);
    return g;
  };
  // Model first (the choice made most often, next to the thumb on a phone): Auto (always there: the node
  // default), then every chat model of the node with its node; Mode after it
  const models = group("workModeGroupModel", "Model");
  const list = state.chatModels || [];
  const def = list.find((m) => m.default);
  const pick = (id) => {
    workModeMenu.close(true);
    if ((state.chatModelPref || null) === (id || null)) return;
    chooseChatModel(id);
  };
  const auto = workModeItem("menuitemradio", t("Auto"), def ? `${t("Node default")}: ${def.name}` : t("Node default"), !state.chatModelPref);
  auto.dataset.modelPref = "";
  auto.addEventListener("click", () => pick(null));
  models.appendChild(auto);
  list.forEach((m) => {
    const item = workModeItem("menuitemradio", m.name, m.node || chatNodeLabel(), state.chatModelPref === m.id, { literal: true });
    item.dataset.modelPref = m.id;
    item.addEventListener("click", () => pick(m.id));
    models.appendChild(item);
  });
  if (state.chatModelPref && !chatModelById(state.chatModelPref)) {
    // chosen earlier, gone now: shown so the person sees why the answers come from Auto
    const gone = workModeItem("menuitemradio", state.chatModelPref, t("Not available: answers use Auto"), true, { literal: true });
    gone.setAttribute("aria-disabled", "true");
    gone.dataset.modelPref = state.chatModelPref;
    models.appendChild(gone);
  }
  const modes = group("workModeGroupMode", "Mode");
  WORK_MODES.forEach(([value, , full]) => {
    if (![...profileSelect.options].some((o) => o.value === value)) return;
    const item = workModeItem("menuitemradio", t(full), "", profileSelect.value === value);
    item.dataset.profile = value;
    item.addEventListener("click", () => {
      profileSelect.value = value;
      profileSelect.dispatchEvent(new Event("change", { bubbles: true }));
      workModeMenu.close(true);
    });
    modes.appendChild(item);
  });
  const more = workModeItem("menuitem", t("More options…"), "", false);
  more.classList.add("work-mode-more");
  more.addEventListener("click", () => {
    workModeMenu.close(false);
    openModal("models");
  });
  workModeMenuEl.appendChild(more);
}
const workModeMenu = workModeBtn && workModeMenuEl
  ? bindMenu(workModeBtn, workModeMenuEl, { focusChecked: true, onOpen: () => { toolsMenu?.close(false); buildWorkModeMenu(); } })
  : { open() {}, close() {}, isOpen: () => false };
profileSelect.addEventListener("change", renderWorkModeChip);
renderWorkModeChip();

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

// Lend the GPU to another app (#197): next to Free VRAM, which only unloads LocalMesh's own models
const diagLend = createGpuLend({ openDialog, toast: showToast, settings: true });
unloadVramBtn.after(diagLend.button);
document.getElementById("gpuLendDiag").appendChild(diagLend.box);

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
      updateAppBtn.innerHTML = `${icon("download", 14)} Update App (${escapeHtml(d.latest_version || d.latest_commit || "new")})`;
      updateAppBtn.style.borderColor = "var(--accent)";
      updateAppBtn.style.color = "var(--accent)";
    } else {
      updateAppBtn.innerHTML = `${icon("check", 14)} Up to date (${escapeHtml(d.installed_commit || "ok")})`;
      updateAppBtn.style.borderColor = "";
      updateAppBtn.style.color = "";
      updateAppBtn.title = d.message || "";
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
        updateAppBtn.innerHTML = `${icon("check", 14)} Restart to apply (${escapeHtml(status.latest_version || d.current_commit || "new")})`;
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
          <strong class="text-md">${escapeHtml(it.title)}</strong>
          <button class="btn-ghost connect-copy-btn" type="button" data-idx="${idx}" style="padding:3px 8px;">${icon("copy", 12)} Copy</button>
        </div>
        <div class="hint">${escapeHtml(it.sub)}</div>
        <pre style="margin:2px 0 0;padding:8px 10px;border-radius:var(--r-sm);background:var(--bg);border:1px solid var(--border);font-size:var(--fs-xs);overflow-x:auto;color:var(--text);"><code>${escapeHtml(it.code)}</code></pre>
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

// Projects (#152): the sidebar section, the Projects page, a project's home, the composer chip (projects.js)
projects = initProjects({
  appShell,
  newChat: async ({ projectId = null, force = false } = {}) => {
    if (!force && guardRunActive()) return false;
    startNewChat(false, { projectId });
    return true;
  },
  openSession: async (sid) => {
    if ((await restoreSession(sid)) === "missing") showToast(t("This chat no longer exists."));
  },
  toast: showToast,
  focusPrompt: () => promptInput.focus(),
  renderTopbar: () => renderTopbar(),
  getSessionList: () => sessionList,
  onChatProject: () => renderActiveModeChips(),
  openLibraryItem: (item, opener) => hub.openItem(item, opener),
});
document.getElementById("railProjectsBtn")?.addEventListener("click", () => projects.openList());
// Settings → Data (#154): everything as one checked archive
document.getElementById("exportAllBtn")?.addEventListener("click", (e) => openExportDialog({
  scope: "all", returnTo: e.currentTarget, openDialog, toast: showToast,
  openSession: async (sid) => {
    closeModal();
    if ((await restoreSession(sid)) === "missing") showToast(t("This chat no longer exists."));
  },
}));

// Citations, source chips, the excerpt viewer and Context used (#153): the panel takes the Canvas slot on desktop
const citations = initCitations({
  appShell,
  getProjectId: () => state.chatProjectId || null,
  openSources: (pid) => projects.openProject(pid, { tab: "sources" }),
  closeCanvas: () => canvas.close(),
});
// Settings → Data (#154): an archive back, a dry run first
document.getElementById("restoreBtn")?.addEventListener("click", (e) => openRestoreDialog({
  returnTo: e.currentTarget, openDialog, toast: showToast,
  onDone: () => projects.refresh(),
}));

// Sessions: the sidebar list (pages, server search, archive, the ⋯ menu) lives in sessions.js
const sessionList = initSessionList({
  listEl: sessionListEl,
  searchEl: sessionSearchEl,
  toast: showToast,
  renderTop: (el) => projects.renderNav(el),
  moveSession: (s, opts) => projects.moveChat(s, opts),
  variantSession: (s) => projects.makeVariant(s),
  onLoaded: () => projects.refresh(),
  openSession: async (sid, opts = {}) => {
    const out = await restoreSession(sid);
    if (out === "missing") {
      showToast(t("This chat no longer exists."));
      return;
    }
    if (Number.isInteger(opts.messageIndex) && sid === state.sessionId) highlightMessage(opts.messageIndex);
  },
  deleteSession: async (s) => {
    if (s.session_id === state.sessionId && guardRunActive()) return;
    if (!window.confirm(t(`Delete the chat "${s.title}"? This cannot be undone.`))) return;
    await apiFetch(`/api/sessions/${encodeURIComponent(s.session_id)}`, { method: "DELETE" });
    drafts.forget(s.session_id); // the deleted chat's draft goes with it (open or not); the box is emptied first
    if (s.session_id === state.sessionId) startNewChat(false);
    await loadSessions();
    showToast("Chat deleted");
  },
});

function renderSessions() {
  sessionList.render();
}

async function loadSessions() {
  await sessionList.load();
  if (!appShell.classList.contains("has-messages") && home_) home_.refresh();
}
// the server's title (first message, or a rename from the ⋯ menu) is the one the top bar shows: the list
// re-renders after each of those
new MutationObserver(() => {
  const cur = (state.allSessions || []).find((x) => x.session_id === state.sessionId);
  if (cur && cur.title && appShell.classList.contains("has-messages") && cur.title !== state.chatTitle) setChatTitle(cur.title);
}).observe(sessionListEl, { childList: true });

/** A search result opens its chat at the matching message, highlighted for a moment. */
function highlightMessage(index) {
  const el = feedInner.querySelector(`[data-msg-index="${index}"]`);
  if (!el) return;
  state.autoScrollEnabled = false;
  el.scrollIntoView({ block: "center", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  el.classList.remove("msg-hit");
  void el.offsetWidth; // restart the highlight when the same message is opened again
  el.classList.add("msg-hit");
  setTimeout(() => el.classList.remove("msg-hit"), 2600);
}

/** Which model answered when the chat has its own (#149): a fallback to Auto is said, never silent (D4). */
function renderModelNotice(botEl, anchor, info, before = false) {
  if (!info || !botEl || !anchor) return;
  if (info.notice) {
    const note = document.createElement("div");
    note.className = "step-notice model-notice";
    note.textContent = `⚠ ${t(info.notice)}`;
    if (before) anchor.before(note);
    else anchor.after(note);
    if (!before) setTimeout(() => announce(note.textContent), 0);
  }
  const tele = botEl.querySelector(".telemetry");
  if (tele && info.pref && !info.fallback) {
    const chip = document.createElement("span");
    chip.className = "model-used";
    chip.setAttribute("data-no-i18n", "");
    chip.textContent = info.node ? `${info.name} · ${info.node}` : String(info.name || info.pref);
    tele.prepend(chip);
  }
}

async function restoreSession(sid, { keepTyped = false } = {}) {
  if (sid !== state.sessionId && guardRunActive()) return;
  const res = await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`);
  if (!res.ok) return res.status === 404 ? "missing" : undefined;
  const data = await res.json();
  state.sessionId = data.session_id;
  if (drafts.sessionId !== state.sessionId) hideResend();
  drafts.switchTo(state.sessionId, { keepTyped });
  updateContextMeter(data.compaction || { used_chars: 0 });
  profileSelect.value = data.profile || "general";
  setOpenChatModel(data.model_pref || null);
  if (pendingModelPrefs.get(state.sessionId) !== undefined) settlePendingModel(state.sessionId, data.model_pref || null);
  state.chatTitle = String(data.title || "").trim();
  projects.onChatOpened(data);
  state.attachedFiles = data.attached_files || [];
  renderAttachments();
  canvas.clear();
  citations.close({ restore: false });

  releaseChatMedia();
  feedInner.querySelectorAll(".msg").forEach((m) => m.remove());
  state.chatTranscript = (data.messages || []).map((m) => ({ role: m.role, content: m.content }));
  setEmptyState(data.messages.length ? "none" : "block");

  // restored turns get the same message cards (and actions) as live ones
  let lastPrompt = "";
  const stamp = (el, m) => { const ts = Date.parse(m.created_at || ""); if (!Number.isNaN(ts)) el.dataset.ts = String(ts / 1000); return el; };
  // data-msg-index: the message's position in the chat, where a search result opens it
  data.messages.forEach((m, msgIndex) => {
    if (m.role === "user") {
      lastPrompt = m.content;
      const userEl = stamp(createUserMessage(m.content), m);
      userEl.dataset.msgIndex = String(msgIndex);
      feedInner.appendChild(userEl);
      return;
    }
    const card = createBotMessageCard(lastPrompt);
    card.botEl.querySelector(".status-ribbon")?.remove();
    card.timeline.remove();
    card.telemetryEl.remove();
    card.answerEl.style.color = "";
    const media = mediaResultText(m);
    // a media result is not a chat answer: Regenerate would re-ask the image/song request as a chat question
    if (m.telemetry && m.telemetry.media) card.botEl.querySelector(".regen-msg-btn")?.remove();
    card.answerEl.appendChild(renderMarkdown(media ?? m.content, showToast));
    card.setFinal(media ?? m.content);
    // an image, video, song or part made here: the library item takes this place (restoreLibraryItems)
    const libIds = (m.telemetry && m.telemetry.library_ids) || [];
    if (libIds.length) card.botEl.dataset.libraryIds = libIds.join(" ");
    if (m.artifacts && m.artifacts.length) {
      canvas.register(m.artifacts, false);
      appendArtifactCards(card.answerEl, m.artifacts);
    }
    if (m.telemetry && m.telemetry.model) renderModelNotice(card.botEl, card.answerEl, m.telemetry.model, true);
    card.botEl.dataset.msgIndex = String(msgIndex);
    feedInner.appendChild(stamp(card.botEl, m));
    if (!media) citations.decorate(card, { sid: data.session_id, messageId: m.id, context: m.context, hasContext: m.has_context });
  });
  appShell.classList.remove("mobile-drawer-open");
  renderSessions();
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

// a media result saved by the server (media_chat.py): failures in the UI's language, results as saved
const MEDIA_FAILED = { image: "Image not created:", video: "Video not created:", music: "Music not created:", part: "Part not created:" };
function mediaResultText(m) {
  const tm = m.telemetry || {};
  if (!tm.media || !MEDIA_FAILED[tm.media] || (tm.status !== "failed" && tm.status !== "cancelled")) return null;
  return `${t(MEDIA_FAILED[tm.media])} ${tm.status === "cancelled" ? t("stopped") : tm.error || ""}`;
}

async function restoreLibraryItems(sid) {
  let items = [];
  try {
    const res = await apiFetch(`/api/library?session_id=${encodeURIComponent(sid)}&limit=100`);
    if (res.ok) items = (await res.json()).items || [];
  } catch (_) { return; }
  if (state.sessionId !== sid) return; // another chat opened meanwhile
  // each image, video or part goes back where it was made among the chat's messages (not all at the bottom)
  const msgs = [...feedInner.querySelectorAll(".msg[data-ts]")];
  const placed = new Set();
  items.reverse().forEach((item) => {
    const el = renderLibraryItem(item);
    const at = Number(item.created) || 0;
    el.dataset.ts = String(at);
    // the result message saved with the chat says where it goes; older items go by time
    const marker = msgs.find((m) => (m.dataset.libraryIds || "").split(" ").includes(item.id));
    const next = marker || (at ? msgs.find((m) => Number(m.dataset.ts) > at) : null);
    if (marker) {
      placed.add(marker);
      if (marker.dataset.msgIndex) el.dataset.msgIndex = marker.dataset.msgIndex; // a search can open it
    }
    if (next) feedInner.insertBefore(el, next);
    else feedInner.appendChild(el);
  });
  placed.forEach((m) => m.remove()); // the item replaces its "🎵 title" line (kept when the item was deleted)
  if (items.length) scrollFeedToBottom(true);
}

function renderLibraryItem(item) {
  const el = document.createElement("div");
  el.className = "msg";
  const label = { image: t("Image"), video: t("Video"), music: t("Music"), part: t("Printable part") }[item.kind] || item.kind;
  el.innerHTML = `<div class="msg-label"><span>LocalMesh · ${escapeHtml(label)}</span></div><div class="answer"><div class="lib-prompt"></div><div class="lib-media"></div></div>`;
  el.querySelector(".lib-prompt").textContent = item.prompt || "";
  const box = el.querySelector(".lib-media");
  // nothing is read until it is needed: images when they scroll into view, audio and video when played
  if (item.kind === "image" && item.files.includes("image.png")) {
    const img = document.createElement("img");
    img.className = "gen-image";
    img.alt = item.prompt || "";
    lazyImage(img, item, chatMediaPool, { thumb: false });
    box.appendChild(img);
  } else if (item.kind === "video" && item.files.includes("video.mp4")) {
    box.appendChild(onDemandMedia("video", item, "video.mp4", chatMediaPool, { className: "gen-video" }));
  } else if (item.kind === "music" && item.files.some((f) => f.startsWith("song."))) {
    const name = item.files.find((f) => f.startsWith("song."));
    box.appendChild(onDemandMedia("audio", item, name, chatMediaPool, { className: "gen-audio" }));
    if (item.extra && item.extra.notice) {
      const note = document.createElement("div");
      note.className = "step-notice";
      note.textContent = t(item.extra.notice);
      box.prepend(note);
    }
    const lyrics = (item.extra && item.extra.lyrics) || "";
    if (lyrics && lyrics !== "[Instrumental]") {
      const d = document.createElement("details");
      d.className = "song-lyrics";
      d.innerHTML = `<summary>${escapeHtml(t("Lyrics"))}</summary><pre></pre>`;
      d.querySelector("pre").textContent = lyrics;
      box.appendChild(d);
    }
    decorateSong(box, { ...(item.extra || {}), id: item.id }, { context: "chat" });
  } else {
    for (const name of item.files) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "msg-act-btn";
      b.textContent = `${t("Download")} ${name}`;
      b.addEventListener("click", async () => {
        const a = document.createElement("a");
        a.href = needsAuth() ? await chatMediaPool.fetch(libFileUrl(item, name)) : libFileUrl(item, name);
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
    promptInput.dispatchEvent(new Event("input"));
    promptInput.focus();
  });
  return userEl;
}

async function startNewChat(notify = true, { projectId = null } = {}) {
  if (notify && guardRunActive()) return;
  state.sessionId = "sess-" + Math.random().toString(36).slice(2, 10);
  projects.onNewChat(state.sessionId, projectId); // a project's home is the empty state of a new chat in it
  hideResend();
  drafts.switchTo(state.sessionId);
  setOpenChatModel(null); // a brand-new chat starts on Auto
  state.attachedFiles = [];
  state.chatTranscript = [];
  renderAttachments();
  canvas.clear();
  citations.close({ restore: false });
  updateContextMeter({ used_chars: 0 });
  releaseChatMedia();
  feedInner.querySelectorAll(".msg").forEach((m) => m.remove());
  setEmptyState("block");
  appShell.classList.remove("mobile-drawer-open");
  renderSessions();
  rememberSession("");
  if (notify) showToast("Started new chat");
}
newChatBtn.addEventListener("click", () => startNewChat(true));

// Attachments: chips with name, size and an × that takes the file out of the chat before the next message
const fmtSize = (bytes) => {
  const lang = document.documentElement.lang || undefined;
  const n = Number(bytes) || 0;
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toLocaleString(lang, { maximumFractionDigits: 1 })} MB`;
  return `${Math.max(1, Math.round(n / 1024)).toLocaleString(lang)} KB`;
};
function renderAttachments() {
  const hadFocus = attachmentsEl.contains(document.activeElement);
  attachmentsEl.innerHTML = "";
  state.attachedFiles.forEach((f, i) => {
    const chip = document.createElement("span");
    chip.className = "att-chip";
    chip.innerHTML = `${icon(/\.(png|jpe?g|webp|gif)$/i.test(f.name) ? "image" : "file", 14)}<span class="att-name" data-no-i18n></span>`
      + `<span class="att-size" data-no-i18n></span><button class="chip-x" type="button">${icon("x", 14)}</button>`;
    chip.querySelector(".att-name").textContent = f.name;
    chip.querySelector(".att-name").title = f.name;
    chip.querySelector(".att-size").textContent = fmtSize(f.size);
    const x = chip.querySelector(".chip-x");
    if (f.file && media.video) x.before(clipChipButton(f));
    x.setAttribute("aria-label", `${t("Remove")}: ${f.name}`);
    x.addEventListener("click", () => removeAttachment(f, i));
    attachmentsEl.appendChild(chip);
  });
  if (hadFocus && !attachmentsEl.contains(document.activeElement)) promptInput.focus();
}
// Photo to clip (#155): an attached photo becomes the first frame of a clip made in this chat
function clipChipButton(f) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip-x chip-clip";
  b.innerHTML = icon("film", 14);
  b.setAttribute("aria-label", `${t("Make a clip")}: ${f.name}`);
  b.title = t("Make a clip");
  b.addEventListener("click", () => openClipSheet({
    source: { kind: "file", file: f.file, name: f.name }, openDialog, returnTo: b,
    preset: { prompt: promptInput.value.trim() },
    submit: async (body) => {
      // the clip is a turn of this chat, with its progress, Stop and result in the feed (and in Activity)
      mediaTurn((text) => sendVideoPrompt(text, body), body.prompt);
    },
  }));
  return b;
}
async function removeAttachment(file, index) {
  try {
    const res = await apiFetch("/api/upload/remove", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, filename: file.stored || file.name }),
    });
    if (!res.ok) throw new Error(await errorMessage(res));
  } catch (err) {
    showToast(t("Could not remove the attachment:") + " " + (err.message || err));
    return;
  }
  state.attachedFiles = state.attachedFiles.filter((f) => f !== file);
  renderAttachments();
  // the focus goes to the next chip's ×, or back to the text
  const xs = attachmentsEl.querySelectorAll(".chip-x");
  (xs[Math.min(index, xs.length - 1)] || promptInput).focus();
  showToast(`${t("Removed")}: ${file.name}`);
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
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content_base64: resized.b64 }),
      });
    } else if (isBinary) {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binStr = "";
      for (let i = 0; i < bytes.length; i++) binStr += String.fromCharCode(bytes[i]);
      res = await apiFetch("/api/upload/binary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content_base64: btoa(binStr) }),
      });
    } else {
      res = await apiFetch("/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content: await file.text() }),
      });
    }
    if (!res.ok) {
      const err = await res.json();
      showToast(err.detail || "File upload error.");
      return;
    }
    const upData = await res.json();
    const stored = upData.stored_name || uploadName;
    state.attachedFiles = state.attachedFiles.filter((f) => f.name !== uploadName && f.name !== stored && f.stored !== stored);
    // a photo keeps its File in this tab: "Make a clip" (#155) starts from it
    state.attachedFiles.push({ name: uploadName, size: file.size, stored, ...(isImage ? { file } : {}) });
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
// Photo: the camera on a phone (capture), the file picker limited to images elsewhere
const photoInput = document.getElementById("photoInput");
document.getElementById("photoBtn")?.addEventListener("click", () => {
  setToolsPopoverOpen(false);
  photoInput?.click();
});
photoInput?.addEventListener("change", async () => {
  await uploadFileObj(photoInput.files[0]);
  photoInput.value = "";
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

ctxMeterEl?.addEventListener("click", () => {
  if (document.body.dataset.ux === "pro") compactBtn.click();
});
compactBtn.addEventListener("click", async () => {
  setToolsPopoverOpen(false);
  const res = await apiFetch("/api/session/compact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.sessionId }),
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
    <div class="answer text-muted"></div>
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
    // Last answer: replace it instead of appending a duplicate turn. The old answer stays (hidden) until the new
    // one is saved: if the regeneration fails or is stopped, it comes back, and the server keeps it too.
    const userEl = botEl.previousElementSibling;
    sendPrompt(promptText, {
      regenerate: true,
      previous: [userEl && userEl.classList.contains("user") ? userEl : null, botEl].filter(Boolean),
    });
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
  // how the run ended ("done", "cancelled", "error"...), for callers that must know more than "attached"
  state.lastAttachStatus = "";
  if (state.activeAttachSid === sid) return true;
  state.activeAttachSid = sid;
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
              state.sessionId = sid;
              await restoreSession(sid).catch(() => {});
              setEmptyState("none");
              if (d.prompt && (!state.chatTranscript.length || state.chatTranscript[state.chatTranscript.length - 1].content !== d.prompt)) {
                const userEl = document.createElement("div");
                userEl.className = "msg user";
                userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div>${escapeHtml(d.prompt)}</div>`;
                feedInner.appendChild(userEl);
                state.chatTranscript.push({ role: "user", content: d.prompt });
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
            state.lastAttachStatus = d.saved === false ? "unsaved" : "done";
            localStorage.removeItem("lm_active_run_sid");
            if (!els) {
              state.sessionId = sid;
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
            citations.decorate(els, { sid, messageId: d.message_id, context: d.context, hasContext: d.has_context });
            state.chatTranscript.push({ role: "assistant", content: ans });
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
            state.lastAttachStatus = d.status;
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
                  state.sessionId = sid;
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
                citations.decorate(els, { sid, messageId: last.id, context: last.context, hasContext: last.has_context });
                state.chatTranscript.push({ role: "assistant", content: last.content || "" });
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
    if (state.activeAttachSid === sid) state.activeAttachSid = null;
    if (!state.currentRunAbort) setRunningButton(false);
  }
  return false;
}

async function resumePendingRunIfAny() {
  const pendingSid = localStorage.getItem("lm_active_run_sid");
  if (!pendingSid || state.currentRunAbort || state.activeAttachSid) return;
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
          state.sessionId = pendingSid;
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
  if (state.currentRunAbort) {
    // If browser froze the SSE stream in background while server already finished/progressed, hand off cleanly
    try {
      const res = await apiFetch(`/api/run/status/${encodeURIComponent(state.sessionId)}`);
      if (res.ok) {
        const d = await res.json();
        if (d.status === "done" || d.status === "error" || d.status === "cancelled") {
          state.sseSuperseded = true;
          state.currentRunAbort.abort();
        }
      }
    } catch (_) {}
  } else {
    resumePendingRunIfAny();
  }
});

async function stopCurrentRun() {
  state.sseSuperseded = false;
  localStorage.removeItem("lm_active_run_sid");
  if (state.currentRunAbort) state.currentRunAbort.abort();
  try {
    await apiFetch("/api/run/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.activeRunSid || state.sessionId }),
    });
  } catch (_) {}
  showToast("Generation stopped");
}

canvas.onFixRequest = (prompt) => {
  sendPrompt(t(prompt)); // in the UI language, so the model answers in it too
};

/** A media request is a chat turn too: the server saves it in this chat (creating the chat if it is new), so the
 * chat list shows it once the job has started and again when it ends, and a reload comes back to it. */
function mediaTurn(send, text) {
  const sid = state.sessionId;
  // the project chip goes with the request (chatJobBody): the server creates the chat in it when the job starts, so
  // New chat or a reload meanwhile changes nothing. Here only the breadcrumb learns where the chat really is.
  const pid = projects.pendingProject(sid);
  rememberSession(sid);
  setTimeout(() => { loadSessions(); if (pid) projects.confirm(sid, pid); }, 1500);
  return Promise.resolve(send(text)).finally(() => {
    loadSessions();
    if (pid) projects.confirm(sid, pid);
  });
}

/** The chat fields of a media request: this chat, and the project chip when the request creates the chat (#152). */
function chatJobBody(fields) {
  const body = { ...fields, session_id: state.sessionId };
  const pid = projects.pendingProject(state.sessionId);
  if (pid) body.project_id = pid;
  return body;
}

async function sendPrompt(text, opts = {}) {
  if (!text.trim()) return;
  const regenerate = Boolean(opts.regenerate);
  const previous = opts.previous || [];
  if (regenerate) return sendChatPrompt(text, regenerate, previous);
  if (imageModeToggle && imageModeToggle.checked && media.images) {
    consumeOneShotMode(imageModeToggle);
    return mediaTurn(sendImagePrompt, text.trim());
  }
  if (cadModeToggle && cadModeToggle.checked) {
    consumeOneShotMode(cadModeToggle);
    return mediaTurn(sendCadPrompt, text.trim());
  }
  if (videoModeToggle && videoModeToggle.checked && media.video) {
    consumeOneShotMode(videoModeToggle);
    return mediaTurn(sendVideoPrompt, text.trim());
  }
  if (musicModeToggle && musicModeToggle.checked && media.music) {
    consumeOneShotMode(musicModeToggle);
    return openLyricsEditor(text.trim()); // the lyrics first; the turn starts when the person composes
  }
  return sendChatPrompt(text, false, []);
}

async function sendChatPrompt(text, regenerate, previous) {
  hideResend(); // a new send replaces the offer to resend the failed one
  setEmptyState("none");
  // Regenerate: the old exchange is hidden, not removed, until the new answer is saved
  let previousSettled = !regenerate;
  const transcriptBefore = state.chatTranscript.length;
  previous.forEach((el) => { el.style.display = "none"; });
  const settlePrevious = (replaced) => {
    if (previousSettled) return;
    previousSettled = true;
    if (replaced) {
      previous.forEach((el) => el.remove());
      // keep the client-side transcript (used for export) in sync: drop the replaced exchange
      const newer = state.chatTranscript.splice(transcriptBefore);
      if (state.chatTranscript.length && state.chatTranscript[state.chatTranscript.length - 1].role === "assistant") state.chatTranscript.pop();
      if (state.chatTranscript.length && state.chatTranscript[state.chatTranscript.length - 1].role === "user") state.chatTranscript.pop();
      state.chatTranscript.push(...newer);
    } else {
      userEl.remove();
      botEl.remove();
      state.chatTranscript.splice(transcriptBefore);
      previous.forEach((el) => { el.style.display = ""; });
      showToast(t("Regeneration did not finish: the previous answer is kept"));
    }
  };

  const userEl = createUserMessage(text);
  feedInner.appendChild(userEl);
  rememberSession(state.sessionId);
  if (!state.chatTranscript.length && !regenerate) setChatTitle(text);
  state.chatTranscript.push({ role: "user", content: text });

  const botEls = createBotMessageCard(text);
  const { botEl, ribbonRow, ribbonText, shimmerBar, timeline, answerEl, telemetryEl } = botEls;
  let finalAnswerText = "";
  feedInner.appendChild(botEl);
  scrollFeedToBottom(true);

  const wantsVisual = /grafico|grafici|plot|chart|graph|draw|disegna|istogramma|histogram|mini-app|html|game|gioco|playable|giocabile|dashboard|widget|interactive|interattiv/i.test(text);
  // on a phone the canvas covers the chat: opening it before the answer exists hid the streaming text and Stop,
  // so there it opens when an artifact arrives
  if (wantsVisual && isDesktop()) canvas.showLoading("Preparing Canvas...");

  state.sseSuperseded = false;
  state.activeRunSid = state.sessionId;
  state.currentRunAbort = new AbortController();
  setRunningButton(true);
  acquireWakeLock();
  localStorage.setItem("lm_active_run_sid", state.sessionId);

  const useOnDeviceNow = Boolean((onDeviceToggle && onDeviceToggle.checked) || (!navigator.onLine && onDevice.isReady()));
  if (useOnDeviceNow) {
    try {
      if (!onDevice.isReady()) {
        ribbonText.textContent = "Loading WebGPU model on this device...";
        const ok = await loadOnDeviceModel();
        if (!ok) {
          shimmerBar.style.display = "none";
          answerEl.innerHTML = `<div class="err-box">Could not load WebGPU model on this device.</div>`;
          settlePrevious(false);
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
        ...state.chatTranscript.slice(-8).map((m) => ({ role: m.role, content: m.content })),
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
      state.tpsHistory.push(res.tokens_per_second);
      if (state.tpsHistory.length > 24) state.tpsHistory.shift();
      renderThroughputSpark();

      finalAnswerText = res.content;
      botEls.setFinal(finalAnswerText);
      state.chatTranscript.push({ role: "assistant", content: finalAnswerText });
      settlePrevious(true);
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
      settlePrevious(false);
    } finally {
      localStorage.removeItem("lm_active_run_sid");
      releaseWakeLock();
      state.currentRunAbort = null;
      setRunningButton(false);
    }
    return;
  }

  const preset = presetSelect.value;
  bumpContextMeter(text.length);
  const body = {
    prompt: text,
    regenerate,
    session_id: state.sessionId,
    profile: profileSelect.value,
    roles: preset === "auto" ? null : preset.split(","),
    use_router_model: useRouterModel.checked,
    web_search: Boolean(webSearchToggle && webSearchToggle.checked),
    use_kb: Boolean(useKbToggle && useKbToggle.checked),
    think_mode: deepThinkToggle && deepThinkToggle.checked ? "deep" : "fast",
  };
  // the chat's own model: sent only while the choice is not saved on the server yet (a chat with no turn); once
  // saved the server uses the chat's stored one, so a device with an old choice never applies it (another device
  // may have changed it). Regenerate goes the same way.
  const pendingPref = pendingModelPrefs.get(state.sessionId);
  if (pendingPref !== undefined) body.model_pref = pendingPref || null;
  // the composer's project chip: the turn that creates the chat creates it inside the project (#152)
  const chipProject = projects.pendingProject(state.sessionId);
  if (chipProject) body.project_id = chipProject;
  // the chip as it was when this message left: the done event only corrects it if the user did not change it meanwhile
  const chipPrefAtSend = state.chatModelPref || null;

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
      signal: state.currentRunAbort.signal,
    });
    if (!response.ok || !response.body) {
      const msg = await errorMessage(response);
      if (regenerate) {
        localStorage.removeItem("lm_active_run_sid");
        settlePrevious(false);
        showToast(msg);
        return;
      }
      localStorage.removeItem("lm_active_run_sid");
      shimmerBar.style.display = "none";
      ribbonRow.innerHTML = `${icon("stop", 13)}<span>Request failed</span>`;
      answerEl.innerHTML = `<div class="err-box">Error: ${escapeHtml(msg)}</div>`;
      offerResend(text, msg, [userEl, botEl], { status: response.status }); // the prompt is not lost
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
          ribbonText.textContent = lentWaitText(stepLabel)
            || (stepLabel.includes("waiting for the GPU")
            ? t("Waiting for the GPU: another job is using it, the answer starts as soon as it is free...")
            : stepLabel.includes("· queued (")
              ? t("Waiting in line: the model is answering another request...")
            : stepLabel.endsWith("· testing the app")
              ? t("Testing the app in a browser...")
              : stepLabel.endsWith("· fixing the app")
                ? t("The app crashed in the test: fixing it...")
                : ROLE_FRIENDLY[payload.role] || `Step ${payload.index}/${payload.total}...`);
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
            state.tpsHistory.push(instTps);
            if (state.tpsHistory.length > 24) state.tpsHistory.shift();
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
            note.textContent = `⚠ ${payload.notice}`;
            timeline.after(note);
            setTimeout(() => announce(note.textContent), 0); // read once translated, through the one live region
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
            state.tpsHistory.push(tps);
            if (state.tpsHistory.length > 24) state.tpsHistory.shift();
            renderThroughputSpark();
          }
        } else if (eventType === "done") {
          streamRenderer.cancel();
          localStorage.removeItem("lm_active_run_sid");
          shimmerBar.style.display = "none";
          const totalSec = ((payload.total_generation_time_ms + payload.total_swap_time_ms) / 1000).toFixed(1);
          ribbonRow.classList.add("done");
          ribbonRow.innerHTML = `<span>✓</span><span>Completed in ${totalSec}s</span>`;
          announce(t("Answer ready"));

          answerEl.style.color = "var(--text)";
          answerEl.innerHTML = "";
          finalAnswerText = payload.final_answer || "";
          botEls.setFinal(finalAnswerText);
          state.chatTranscript.push({ role: "assistant", content: finalAnswerText });
          answerEl.appendChild(renderMarkdown(finalAnswerText, showToast));
          if (payload.saved) {
            citations.decorate(botEls, { sid: body.session_id, messageId: payload.message_id, context: payload.context, hasContext: payload.has_context });
          }
          // replaced: false = the chat changed meanwhile (e.g. a song's result arrived), so the server kept the
          // old exchange and added this one: show both
          if (payload.replaced === false && !previousSettled) {
            previousSettled = true;
            previous.forEach((el) => { el.style.display = ""; });
          }
          settlePrevious(true);
          if (payload.saved === false) {
            // the answer exists but the server could not store it: say so, the person can copy it
            const warn = document.createElement("div");
            warn.className = "err-box";
            warn.textContent = t("Answer ready, but it could not be saved in the chat. Copy it if you need it.");
            answerEl.appendChild(warn);
          }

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
          renderModelNotice(botEl, timeline, payload.model);
          if (payload.memory_proposal) showMemoryProposal(answerEl, payload.memory_proposal); // #152: saved only on a tap
          if (payload.saved && "model_pref" in body) settlePendingModel(body.session_id, body.model_pref);
          if (payload.saved && body.project_id) projects.settled(body.session_id, payload.project_id || null, body.project_id);
          // the model the chat really has now (another device may have changed it): the chip follows it
          if ("model_pref" in payload && state.sessionId === body.session_id
              && pendingModelPrefs.get(body.session_id) === undefined && (state.chatModelPref || null) === chipPrefAtSend
              && (payload.model_pref || null) !== state.chatModelPref) {
            state.chatModelPref = payload.model_pref || null;
            renderWorkModeChip();
          }

          if (payload.compaction) {
            updateContextMeter(payload.compaction);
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
          settlePrevious(false);
        } else if (eventType === "error") {
          streamRenderer.cancel();
          localStorage.removeItem("lm_active_run_sid");
          shimmerBar.style.display = "none";
          answerEl.innerHTML = `<div class="err-box">Error: ${escapeHtml(payload.message)}</div>`;
          renderModelNotice(botEl, timeline, payload.model);
          settlePrevious(false);
          if (!regenerate) offerResend(text, payload.message, [userEl, botEl]);
        }
        scrollFeedToBottom();
      }
    }
  } catch (err) {
    streamRenderer.cancel();
    if (err.name === "AbortError" && !state.sseSuperseded) {
      if (streamedText) answerEl.replaceChildren(renderMarkdown(streamedText, showToast));
      localStorage.removeItem("lm_active_run_sid");
      shimmerBar.style.display = "none";
      ribbonRow.innerHTML = `${icon("stop", 13)}<span>Stopped</span>`;
      settlePrevious(false);
    } else {
      // Mobile sleep / network switch / app-switch drops SSE stream while server finishes & saves
      state.currentRunAbort = null;
      const recovered = await attachToLiveRun(state.sessionId, botEls);
      if (recovered && state.lastAttachStatus === "done") settlePrevious(true);
      else settlePrevious(false);
      if (!recovered) {
        localStorage.removeItem("lm_active_run_sid");
        shimmerBar.style.display = "none";
        answerEl.innerHTML = `<div class="err-box">Connection interrupted: ${escapeHtml(String(err))}. Reopen the chat from History to check if it finished.</div>`;
        if (!regenerate) offerResend(text, String(err.message || err), [userEl, botEl], { network: true });
      }
    }
  } finally {
    releaseWakeLock();
    state.currentRunAbort = null;
    if (!state.activeAttachSid) setRunningButton(false);
  }
}

sendBtn.addEventListener("click", () => {
  if (sendBtn.classList.contains("stop-mode")) stopCurrentRun();
});
composer.addEventListener("submit", (e) => {
  e.preventDefault();
  if (sendBtn.classList.contains("stop-mode")) return;
  const val = promptInput.value;
  if (!val.trim()) return;
  promptInput.value = "";
  promptInput.style.height = "auto";
  drafts.clear();
  // the same prompt sent again after a failure replaces the failed exchange, as Resend does
  if (pendingResend && pendingResend.sid === state.sessionId && pendingResend.text.trim() === val.trim()) dropFailedExchange(pendingResend);
  hideResend();
  sendPrompt(val);
});
function autosizePrompt() {
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 140) + "px";
}
promptInput.addEventListener("input", autosizePrompt);

// ---- Resend (#141): a send that failed keeps its prompt and offers to send it again, once ----
const resendBar = document.getElementById("composerResend");
const resendText = document.getElementById("composerResendText");
let pendingResend = null;
function hideResend() {
  pendingResend = null;
  if (resendBar) resendBar.hidden = true;
}
function offerResend(text, reason, els, { status = 0, network = false } = {}) {
  if (!text.trim()) return;
  if (!promptInput.value.trim()) {
    promptInput.value = text; // not lost: back in the box (and in the chat's draft)
    promptInput.dispatchEvent(new Event("input"));
  }
  // a request the server refused as invalid (400, 422...) would fail the same way again: only 409 (another turn was
  // running), 5xx, a failed stream and network errors are offered again
  if (status >= 400 && status < 500 && status !== 409) return;
  pendingResend = { text, els, sid: state.sessionId, network };
  if (resendText) resendText.textContent = `${t("Not sent:")} ${reason || t("connection error")}`;
  if (resendBar) resendBar.hidden = false;
  if (resendText) announce(resendText.textContent); // the one live region (#143)
}
function dropFailedExchange(p) {
  p.els.forEach((el) => el.remove());
  const last = state.chatTranscript[state.chatTranscript.length - 1];
  if (last && last.role === "user" && last.content === p.text) state.chatTranscript.pop();
}
/** After a dropped connection the server may have finished (and saved) the turn anyway: "saved", "running" or "". */
async function failedTurnOnServer(p) {
  try {
    const st = await apiFetch(`/api/run/status/${encodeURIComponent(p.sid)}`);
    if (st.ok && (await st.json()).status === "running") return "running";
    const res = await apiFetch(`/api/sessions/${encodeURIComponent(p.sid)}`);
    if (!res.ok) return "";
    const msgs = (await res.json()).messages || [];
    const n = msgs.length;
    return n >= 2 && msgs[n - 2].role === "user" && msgs[n - 2].content === p.text && msgs[n - 1].role === "assistant" ? "saved" : "";
  } catch (_) {
    return "";
  }
}
document.getElementById("resendBtn")?.addEventListener("click", async () => {
  const p = pendingResend;
  if (!p || isRunActive()) return;
  hideResend(); // one click, one send
  if (p.sid !== state.sessionId) return;
  const clearBox = () => {
    if (promptInput.value === p.text) {
      promptInput.value = "";
      autosizePrompt();
      drafts.clear();
    }
  };
  if (p.network) {
    const found = await failedTurnOnServer(p);
    if (p.sid !== state.sessionId || isRunActive()) return;
    if (found) {
      // the turn reached the server after all: show it instead of sending it twice
      clearBox();
      if (found === "running") {
        try { localStorage.setItem("lm_active_run_sid", p.sid); } catch (_) {}
        dropFailedExchange(p);
        resumePendingRunIfAny();
      } else {
        await restoreSession(p.sid);
        showToast(t("The answer was saved after all"));
      }
      promptInput.focus();
      return;
    }
  }
  // the failed exchange goes away: the resent one takes its place
  dropFailedExchange(p);
  clearBox();
  promptInput.focus();
  sendChatPrompt(p.text, false, []);
});

// per-chat drafts: what is typed in a chat comes back when that chat is opened again
const drafts = createDrafts(promptInput, state.sessionId, {
  onRestore: autosizePrompt,
  // a draft typed in a brand-new chat: remember the chat, so a reload comes back to it (and its draft)
  onType: (sid, text) => {
    if (text.trim() && sid === state.sessionId && !state.chatTranscript.length && lastSession() !== sid) rememberSession(sid);
  },
});
// Esc closes the topmost overlay (modal, then the chat drawer, then the Canvas sheet)
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || e.defaultPrevented) return; // a layer above (hub, menu, palette) already took it
  if (systemModal.classList.contains("open")) {
    closeModal();
  } else if (appShell.classList.contains("mobile-drawer-open")) {
    appShell.classList.remove("mobile-drawer-open");
  } else if (canvasIsSheet() && !e.defaultPrevented) {
    canvas.close();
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
// Export the chat as Markdown: from the command palette (the top bar keeps only menu, title, search, Canvas)
function exportChat() {
  if (!state.chatTranscript.length) {
    showToast("No messages to export yet");
    return;
  }
  const md = state.chatTranscript
    .map((m) => (m.role === "user" ? `## You\n\n${m.content}` : `## LocalMesh\n\n${m.content}`))
    .join("\n\n---\n\n");
  const blob = new Blob([`# LocalMesh Conversation Export\n\n${md}\n`], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `localmesh_${state.sessionId}.md`;
  a.click();
  URL.revokeObjectURL(url);
  showToast("Conversation exported as Markdown");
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
  const isMobile = () => !isDesktop();
  const hubPanel = document.getElementById("hubPanel");
  const paletteEl = () => document.getElementById("paletteBackdrop");
  const voiceEl = () => document.getElementById("voicePanel");
  const anyOverlay = () => systemModal.classList.contains("open") || hubPanel.classList.contains("open")
    || Boolean(paletteEl()?.classList.contains("open")) || Boolean(voiceEl()?.classList.contains("open"))
    || appShell.classList.contains("mobile-drawer-open")
    || (isMobile() && appShell.classList.contains("canvas-open"))
    || (isMobile() && appShell.classList.contains("cite-open"));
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
  // the palette is created after this block runs: observe it once it exists
  setTimeout(() => {
    for (const el of [paletteEl(), voiceEl()]) if (el) mo.observe(el, { attributes: true, attributeFilter: ["class"] });
  }, 0);
  window.addEventListener("popstate", () => {
    if (ignorePop) { ignorePop = false; return; }
    wasOpen = false;
    if (paletteEl()?.classList.contains("open")) paletteEl().classList.remove("open");
    else if (voiceEl()?.classList.contains("open")) document.getElementById("voiceCloseBtn").click();
    else if (hubPanel.classList.contains("open")) document.getElementById("hubCloseBtn").click();
    else if (systemModal.classList.contains("open")) closeModal();
    else if (isMobile() && appShell.classList.contains("cite-open")) citations.close();
    else if (isMobile() && appShell.classList.contains("canvas-open")) { appShell.classList.remove("canvas-open"); setMobileNavActive(mNavChat); }
    else if (appShell.classList.contains("mobile-drawer-open")) appShell.classList.remove("mobile-drawer-open");
    if (anyOverlay()) { history.pushState({ lmOverlay: true }, ""); wasOpen = true; }
  });
})();

// Voice mode (the + menu or the palette): talk to this chat, the answer is spoken while it is written
initVoice({
  showToast,
  sessionId: () => state.sessionId,
  pendingProject: (sid) => projects.pendingProject(sid),
  guardRunActive,
  onTurnDone: (compaction, sent, done) => {
    if (compaction) updateContextMeter(compaction);
    // a voice turn that carried the project chip: the breadcrumb follows the chat's real project, never the chip
    if (sent && sent.projectId && done && done.saved) projects.settled(sent.sid, done.projectId, sent.projectId);
    restoreSession(state.sessionId); // the spoken turn is a chat turn: show it in the chat
    loadSessions();
  },
});
document.getElementById("voiceModeBtn")?.addEventListener("click", () => setToolsPopoverOpen(false));
// the dedicated button next to the dictation mic: the microphone types, the waveform talks
document.getElementById("voiceModeQuickBtn")?.addEventListener("click", () => document.getElementById("voiceModeBtn")?.click());

// Command palette (Ctrl+K; the top-bar search on desktop): jump to a new chat, a settings section, Activity, Library, a chat
const palette = initPalette({
  extraCommands: () => (state.chatTranscript.length
    ? [{ group: t("Actions"), label: t("Export chat as Markdown"), ico: "download", run: exportChat, keys: "export esporta markdown" }]
    : []),
});
// The top-bar search: the palette on desktop; below 1024 px the chat list opens with its search field focused
document.getElementById("paletteBtn")?.addEventListener("click", () => {
  if (isDesktop()) { palette.open(); return; }
  appShell.classList.add("mobile-drawer-open");
  setTimeout(() => sessionSearchEl.focus(), 30);
});

// Activity (jobs) and Library (everything made), in a panel over the chat
const hub = initHub({
  openDialog,
  // photo to clip (#155): from a Library image; the job goes to Activity and its clip to the Library
  clip: {
    available: () => Boolean(media.video),
    open: (item, returnTo, after) => openClipSheet({
      source: { kind: "library", item }, openDialog, returnTo,
      preset: { prompt: "" },
      submit: async (body) => {
        await startClip(body);
        showToast(t("Clip started: follow it in Activity"));
        after();
      },
    }),
    again: async (settings) => {
      await startClip(sameSettingsBody(settings));
      showToast(t("Clip started: follow it in Activity"));
    },
  },
  openChat: async (sid) => {
    if ((await restoreSession(sid)) === "missing") showToast(t("The chat of this item no longer exists"));
  },
  showToast,
  onOpenChange: (open) => {
    // below 1024 px the Canvas is a modal sheet: it closes, or its focus trap would sit behind the hub
    if (open) { closeModal(); appShell.classList.remove("mobile-drawer-open"); if (canvasIsSheet()) canvas.close(); setMobileNavActive(null); }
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
    bar.innerHTML = `<span>${escapeHtml(t("A new version of LocalMesh is ready."))}</span>`;
    announce(t("A new version of LocalMesh is ready."));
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

watchKeyboard();

// Home: greeting + actions from what the node can do (home.js); refreshed when the chat list or media change
home_ = initHome({
  media,
  openSession: async (sid) => {
    if ((await restoreSession(sid)) === "missing") showToast(t("This chat no longer exists."));
  },
  startVoice: () => document.getElementById("voiceModeBtn")?.click(),
  focusPrompt: () => promptInput.focus(),
  chatReady,
});
window.addEventListener("lm:media-changed", () => home_.render());

initOnDeviceUI();
hydrateIcons();
watchAnnounce();
startI18n();
initPreferences();
renderActiveModeChips();
loadSystemInfo().then(() => {
  loadMeshInfo();
  resumeRunningDownloads();
  onboarding.maybeAutoOpen(state.lastSystemData);
});
loadSessions().then(async () => {
  // a reload (or a reopened phone app) comes back to the chat it was on, unless a run is being resumed
  const pending = (() => { try { return localStorage.getItem("lm_active_run_sid"); } catch (_) { return null; } })();
  const last = lastSession();
  if (!pending && last) {
    // text typed while the last chat was still loading stays in the box
    try {
      const out = await restoreSession(last, { keepTyped: true });
      // a brand-new chat with only a draft is not on the server yet: come back to it with its draft
      if (out === "missing" && drafts.has(last) && !isRunActive()) {
        state.sessionId = last;
        drafts.switchTo(last, { keepTyped: true });
        setOpenChatModel(null); // with the model chosen for it, if any
      }
    } catch (_) {}
  }
  resumePendingRunIfAny();
});
loadDiagnostics();
// Poll telemetry only while the tab is visible (each poll also probes every mesh peer).
setInterval(() => {
  if (document.visibilityState === "visible") loadDiagnostics();
}, 10000);

// ---- Route line (#150): where the next message runs, from the scheduler's own decision ----
{
  const el = document.getElementById("routeLine");
  if (el) {
    const isImage = (f) => /\.(png|jpe?g|webp|gif)$/i.test(f.name || "");
    const routeInputs = () => {
      const mode = onDeviceToggle?.checked ? "on_device"
        : imageModeToggle?.checked ? "image"
          : videoModeToggle?.checked ? "video"
            : musicModeToggle?.checked ? "music"
              : cadModeToggle?.checked ? "part" : "chat";
      const preset = presetSelect ? presetSelect.value : "auto";
      const files = state.attachedFiles || [];
      return {
        mode,
        profile: profileSelect.value,
        roles: preset === "auto" ? null : preset.split(","),
        use_router_model: Boolean(useRouterModel && useRouterModel.checked),
        prompt: promptInput.value.slice(0, 20000), // the server's limit for a preview
        session_id: state.sessionId || null,
        attachments: files.some(isImage) ? "images" : files.length ? "files" : "none",
      };
    };
    routeLineApi = createRouteLine(el, routeInputs);
    TOOL_TOGGLES.forEach((tg) => tg.addEventListener("change", () => routeLineApi.schedule()));
    [profileSelect, presetSelect, useRouterModel].filter(Boolean)
      .forEach((c) => c.addEventListener("change", () => routeLineApi.schedule()));
    promptInput.addEventListener("input", () => routeLineApi.schedule({ typing: true, delay: 700 }));
    // attachments added or removed, or another chat opened (its attachments are re-rendered)
    if (attachmentsEl) new MutationObserver(() => routeLineApi.schedule()).observe(attachmentsEl, { childList: true });
    routeLineApi.schedule({ delay: 400 });
  }
}
