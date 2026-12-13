// The composer's route line (#150): where the next message will run, asked from POST /api/route/preview (the
// scheduler's own decision), shown only when it tells something: several nodes, on-device, or a refusal.
//
// "On home-pc · Qwen…" for a mesh node, "Your device" for the browser's own model, and for a forced node that
// cannot be used the same refusal the send would get ("home-pc is offline: nothing will be sent").
import { apiFetch } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";

const REFUSAL_TEXT = {
  forced_offline: (n) => t(`${n} is offline: nothing will be sent`),
  forced_unauthorized: (n) => t(`${n} refuses this node's access: nothing will be sent`),
  forced_missing: (n) => t(`${n} is no longer configured: nothing will be sent`),
  forced_incompatible: (n) => t(`${n} runs an incompatible version: nothing will be sent`),
  // media forwarded to an allowed GPU node (#151): the same words when that node cannot be used
  forward_offline: (n) => t(`${n} is offline: nothing will be sent`),
  forward_unauthorized: (n) => t(`${n} refuses this node's access: nothing will be sent`),
  forward_missing: (n) => t(`${n} is no longer configured: nothing will be sent`),
  forward_incompatible: (n) => t(`${n} runs an incompatible version: nothing will be sent`),
  forward_unable: (n) => t(`${n} cannot make this: nothing will be sent`),
};

/** el: the line's element; getInputs(): the send's inputs ({ mode, profile, roles, ... }). */
export function createRouteLine(el, getInputs) {
  let timer = 0;
  let seq = 0;
  let meshKnown = null; // null: not asked yet; false: one node (only mode/target changes are worth a question)
  let lastKey = "";

  function hide() {
    el.hidden = true;
    el.textContent = "";
    el.removeAttribute("title");
    el.removeAttribute("data-announce");
    delete el.dataset.state;
  }

  function show(state, ico, parts, title) {
    el.hidden = false;
    el.dataset.state = state;
    // only a refusal is read out (through the one live region); the ordinary route is quiet
    const wasRefused = el.hasAttribute("data-announce") ? el.textContent : null;
    if (state === "refused") el.setAttribute("data-announce", "");
    else el.removeAttribute("data-announce");
    el.innerHTML = icon(ico, 13);
    parts.forEach((p, i) => {
      if (i) el.appendChild(document.createTextNode(" · "));
      const s = document.createElement("span");
      s.className = p.cls || "";
      if (p.noI18n) s.dataset.noI18n = "";
      s.textContent = p.text;
      el.appendChild(s);
    });
    if (title) el.title = title;
    else el.removeAttribute("title");
    // the attribute is set here, after watchAnnounce() ran at start: announce a new refusal directly
    if (state === "refused" && el.textContent !== wasRefused) announce(el.textContent.trim());
  }

  function render(r, inputs) {
    if (inputs.mode === "on_device") {
      show("device", "smartphone", [{ text: t("Your device") }], t("Runs in this browser: nothing leaves your device."));
      return;
    }
    if (!r) return hide();
    if (r.refused) {
      const node = r.node || "";
      const text = (REFUSAL_TEXT[r.reason] || (() => t("Not sent: the chosen node cannot be used")))(node);
      show("refused", "stop", [{ text }], r.refusal || "");
      return;
    }
    if (!r.mesh) return hide(); // one node: where else could it run
    const parts = [{ text: `${t("On")} ${r.node || ""}`.trim(), cls: "route-node", noI18n: true }];
    if (r.model) parts.push({ text: r.model, cls: "route-model", noI18n: true });
    // an older LocalMesh takes forwarded media through its own routes: progress and Stop are limited
    if (r.limited && r.where === "peer") parts.push({ text: t("older version"), cls: "route-limited" });
    // "there, else here" and there cannot be used now: made here, and the line says why
    if (r.fallback && r.forward_peer) parts.push({ text: t(`${r.forward_peer} unavailable, made here`), cls: "route-limited" });
    // the router model picks the specialists at send time: the model shown is the keyword router's guess
    if (r.estimated_plan) parts.push({ text: t("estimate"), cls: "route-estimate" });
    if (r.node_state === "busy" || r.function_state === "busy") parts.push({ text: t("busy, it will wait") });
    if (r.function_state === "missing" || r.function_state === "off") parts.push({ text: t("not available") });
    const remote = r.where === "peer" || r.where === "worker";
    show(remote ? "peer" : "local", remote ? "network" : "cpu", parts, r.message || "");
  }

  async function refresh() {
    const inputs = getInputs();
    if (inputs.mode === "on_device") {
      render(null, inputs);
      return;
    }
    const my = ++seq;
    try {
      const res = await apiFetch("/api/route/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(inputs),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const r = await res.json();
      if (my !== seq) return; // a newer question is on its way
      meshKnown = Boolean(r.mesh);
      render(r, inputs);
    } catch (_) {
      if (my === seq) hide(); // no guess when the node does not answer
    }
  }

  /** Ask again after `delay` ms. `typing`: only the text changed (worth a question only with several nodes). */
  function schedule({ delay = 150, typing = false } = {}) {
    if (typing && meshKnown === false) return;
    const inputs = getInputs();
    const key = JSON.stringify(typing ? inputs : { ...inputs, prompt: "" });
    if (!typing && key === lastKey && meshKnown !== null) return;
    if (!typing) lastKey = key;
    clearTimeout(timer);
    timer = setTimeout(refresh, delay);
  }

  return {
    schedule,
    /** the execution target or the peers changed (Settings): ask again whatever the text */
    refreshNow() { meshKnown = null; lastKey = ""; clearTimeout(timer); refresh(); },
  };
}
