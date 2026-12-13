// Opening a saved chat (#159, moved out of app.js): the chat list's data, a chat's messages, media and model notices
// restored into the feed, the last open chat remembered across reloads, and a new chat started (in a project or not).
import { apiFetch } from "/assets/api.js";
import { escapeHtml, renderMarkdown } from "/assets/canvas.js";
import { appendArtifactCards, createBotMessageCard, markInterrupted } from "/assets/chat-stream.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";
import { lazyImage, libFileUrl, needsAuth, onDemandMedia } from "/assets/library-media.js";
import { decorateSong } from "/assets/music-studio.js";
import { state } from "/assets/state.js";
import { renderAttachments } from "/assets/attachments.js";
import { pendingModelPrefs, setOpenChatModel, settlePendingModel } from "/assets/chat-model.js";
import {
  appShell, canvas, chatMediaPool, citations, drafts, feedInner, guardRunActive, hideResend, home_,
  profileSelect, projects, promptInput, releaseChatMedia, scrollFeedToBottom, sessionList, setEmptyState,
  showToast, updateContextMeter,
} from "/assets/app.js";

function renderSessions() {
  sessionList.render();
}
export async function loadSessions() {
  await sessionList.load();
  if (!appShell.classList.contains("has-messages") && home_) home_.refresh();
}

/** A search result opens its chat at the matching message, highlighted for a moment. */
export function highlightMessage(index) {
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
export function renderModelNotice(botEl, anchor, info, before = false) {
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
export async function restoreSession(sid, { keepTyped = false } = {}) {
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
  // the answer being written now is not part of the chat yet: the live run's card takes its place (attachToLiveRun)
  // an answer that did not complete stays in the transcript (export) flagged as such: it is never model context
  state.chatTranscript = (data.messages || []).filter((m) => !m.in_progress).map((m) => {
    const turn = { role: m.role, content: m.content };
    if (m.role === "assistant" && m.telemetry && m.telemetry.interrupted) turn.interrupted = true;
    return turn;
  });
  setEmptyState(data.messages.length ? "none" : "block");

  // restored turns get the same message cards (and actions) as live ones
  let lastPrompt = "";
  let lastUserEl = null;
  const stamp = (el, m) => { const ts = Date.parse(m.created_at || ""); if (!Number.isNaN(ts)) el.dataset.ts = String(ts / 1000); return el; };
  // data-msg-index: the message's position in the chat, where a search result opens it
  data.messages.forEach((m, msgIndex) => {
    if (m.role === "user") {
      lastPrompt = m.content;
      const userEl = stamp(createUserMessage(m.content), m);
      userEl.dataset.msgIndex = String(msgIndex);
      feedInner.appendChild(userEl);
      lastUserEl = userEl;
      return;
    }
    if (m.in_progress) return; // still being written: shown by the live run, not as an interrupted answer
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
    const cut = m.telemetry && m.telemetry.interrupted;
    if (cut) {
      // the question was kept, its answer did not complete: why, and Retry (the server replaces this exchange)
      markInterrupted(card, { prompt: lastPrompt, userEl: lastUserEl, reason: cut.reason, error: cut.error,
        retry: msgIndex === data.messages.length - 1 });
    }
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
export function rememberSession(sid) {
  try { localStorage.setItem(LAST_SESSION_KEY, sid || ""); } catch (_) {}
}
export function lastSession() {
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
export function createUserMessage(text) {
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
export async function startNewChat(notify = true, { projectId = null } = {}) {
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
