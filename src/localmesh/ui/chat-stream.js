// The chat's transport (#159, moved out of app.js): a turn sent to POST /api/run/stream and its server-sent events
// rendered as they arrive (steps, tokens, artifacts, the done event), re-attaching to a run still going after a reload
// or on another device, stopping it, and keeping the screen awake meanwhile. app.js wires it to the composer.
import { apiFetch, errorMessage } from "/assets/api.js";
import { ARTIFACT_ICONS, copyText, escapeHtml, renderMarkdown } from "/assets/canvas.js";
import { lentWaitText } from "/assets/gpu-lend.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce, isDesktop } from "/assets/layout.js";
import { speakOnServer } from "/assets/media-jobs.js";
import { showMemoryProposal } from "/assets/memory.js";
import { state } from "/assets/state.js";
import {
  createUserMessage, loadSessions, rememberSession, renderModelNotice, restoreSession,
} from "/assets/chat-history.js";
import { pendingModelPrefs, renderWorkModeChip, settlePendingModel } from "/assets/chat-model.js";
import { loadDiagnostics, renderThroughputSpark } from "/assets/diagnostics.js";
import {
  bumpContextMeter, canvas, citations, deepThinkToggle, feedInner, hideResend, loadOnDeviceModel, media,
  offerResend, onDevice, onDeviceToggle, presetSelect, profileSelect, projects, ROLE_FRIENDLY,
  scrollFeedToBottom, sendBtn, sendPrompt, setChatTitle, setEmptyState, showToast, updateContextMeter,
  useKbToggle, useRouterModel, webSearchToggle,
} from "/assets/app.js";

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

export function appendArtifactCards(container, artifacts) {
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
/** An answer that did not complete (#zero lost turns): the server kept the question and marked its answer as
 * interrupted. The card keeps what was written so far, says why it stopped, and offers Retry: the same question
 * sent again takes this exchange's place on the server and here (never a second copy of the question). */
export function markInterrupted(card, { prompt, userEl = null, reason = "restart", error = "", retry = true }) {
  const { botEl, answerEl } = card;
  botEl.dataset.interrupted = "1";
  botEl._lmPrompt = prompt || "";
  botEl._lmUserEl = userEl;
  botEl.querySelector(".regen-msg-btn")?.remove(); // Retry says it better (and keeps no empty "previous answer")
  botEl.querySelector(".interrupted-note")?.remove();
  const note = document.createElement("div");
  note.className = "interrupted-note";
  const why = document.createElement("span");
  if (reason === "cancelled") why.textContent = t("Answer stopped before it was complete.");
  else if (reason === "error") why.textContent = `${t("Answer not completed:")} ${error || ""}`.trim();
  else why.textContent = t("Answer interrupted: LocalMesh stopped before it was complete.");
  note.appendChild(why);
  if (retry && prompt) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msg-act-btn interrupted-retry";
    btn.innerHTML = `${icon("refresh", 12)}<span class="lbl-keep"></span>`;
    btn.querySelector(".lbl-keep").textContent = t("Retry");
    btn.addEventListener("click", () => {
      if (sendBtn.classList.contains("stop-mode")) return;
      hideResend();
      sendChatPrompt(prompt, false, []); // replaces this exchange when it is still the chat's last one
    });
    note.appendChild(btn);
  }
  answerEl.after(note);
}

/** The same question sent again right after an interrupted answer replaces that exchange on the server (begin_turn):
 * the page drops it too. Returns whether it did. */
function dropInterruptedExchange(text) {
  const msgs = feedInner.querySelectorAll(".msg");
  const last = msgs[msgs.length - 1];
  if (!last || last.dataset.interrupted !== "1" || last._lmPrompt !== text) return false;
  const userEl = last._lmUserEl;
  last.remove();
  if (userEl) userEl.remove();
  const tr = state.chatTranscript;
  if (tr.length && tr[tr.length - 1].role === "assistant") tr.pop();
  if (tr.length && tr[tr.length - 1].role === "user" && tr[tr.length - 1].content === text) tr.pop();
  return true;
}

/** The transcript as model context: an answer that did not complete (and its question) is left out, as the server
 * leaves it out of the chat's memory: the model never answered that question. */
export function contextTurns(transcript) {
  const out = [];
  for (const m of transcript) {
    if (m.interrupted) {
      if (out.length && out[out.length - 1].role === "user") out.pop();
      continue;
    }
    out.push(m);
  }
  return out;
}

export function createBotMessageCard(promptText) {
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
                const cut = last.telemetry && last.telemetry.interrupted;
                if (cut) {
                  // the run ended without an answer (a restart): the question is kept, Retry sends it again
                  state.lastAttachStatus = "interrupted";
                  els.shimmerBar.style.display = "none";
                  els.ribbonRow.innerHTML = `${icon("stop", 13)}<span>${escapeHtml(t("Not completed"))}</span>`;
                  els.answerEl.style.color = "var(--text)";
                  els.answerEl.replaceChildren(renderMarkdown(last.content || "", showToast));
                  const userEl = els.botEl.previousElementSibling;
                  const all = sData.messages || [];
                  const asked = all[all.indexOf(last) - 1];
                  markInterrupted(els, { prompt: asked && asked.role === "user" ? asked.content : "",
                    userEl: userEl && userEl.classList.contains("user") ? userEl : null, reason: cut.reason, error: cut.error });
                  return true;
                }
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
export async function resumePendingRunIfAny() {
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

export async function stopCurrentRun() {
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

export async function sendChatPrompt(text, regenerate, previous) {
  hideResend(); // a new send replaces the offer to resend the failed one
  const useOnDeviceNow = Boolean((onDeviceToggle && onDeviceToggle.checked) || (!navigator.onLine && onDevice.isReady()));
  if (!regenerate && !useOnDeviceNow) dropInterruptedExchange(text); // the server replaces it the same way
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
        ...contextTurns(state.chatTranscript).slice(-8).map((m) => ({ role: m.role, content: m.content })),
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
          if (!regenerate) { // kept as it is on the server
            markInterrupted(botEls, { prompt: text, userEl, reason: "cancelled" });
            state.chatTranscript.push({ role: "assistant", content: streamedText || "", interrupted: true });
          }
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
      if (!regenerate) {
        markInterrupted(botEls, { prompt: text, userEl, reason: "cancelled" });
        state.chatTranscript.push({ role: "assistant", content: streamedText || "", interrupted: true });
      }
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
