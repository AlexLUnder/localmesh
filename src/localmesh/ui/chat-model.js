// The composer's work-mode chip (#141) and the chat's own model (#149, moved out of app.js #159): Mode and Model,
// chosen per chat, saved with it (or kept until the chat exists), Auto for a new chat, never the node default.
import { apiFetch } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { state } from "/assets/state.js";
import {
  openModal, profileSelect, showToast, workModeBtn, workModeLabel, workModeMenu, workModeMenuEl,
} from "/assets/app.js";

// ---- The chat's own model (#149): per chat, saved with it, Auto for a new chat; never the node default ----
/**
 * Models chosen in chats the server does not have yet (no message sent, or the first turn not saved), kept in
 * localStorage["lm_model_pref:<sessionId>"] beside the chat's draft: sent with the next request (the server saves
 * it when that turn creates the chat), else PATCHed once the chat exists. "" means Auto; undefined: nothing pending.
 */
const MODEL_PREF_PREFIX = "lm_model_pref:";
export const pendingModelPrefs = {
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
export function setOpenChatModel(pref) {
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
export async function settlePendingModel(sid, sent) {
  const pending = pendingModelPrefs.get(sid);
  if (pending === undefined) return;
  if ((pending || null) === (sent || null)) {
    pendingModelPrefs.delete(sid);
    return;
  }
  try { await saveChatModel(sid, pending); } catch (_) { /* stays pending: sent with the next request */ }
}
// English names by value (the options' own text may already be translated in the page)
const WORK_MODES = [
  ["general", "Auto", "Auto"],
  ["analyst", "Data Analyst", "Data Analyst (Charts)"],
  ["developer", "Developer", "Developer"],
  ["writer", "Writer", "Writer"],
];
export function renderWorkModeChip() {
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
export function buildWorkModeMenu() {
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
