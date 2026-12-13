// Lend the GPU to another app (#197): the owner frees the card for a program outside LocalMesh (3D rendering, a
// game, video editing) for 30 min, 1 h, 2 h or until they take it back, from Settings › Diagnostics and Activity.
//
// * The server takes an external lease (it stops the chat model) after any LocalMesh job that is running: it is
//   never cut, and the widget says what the lend waits for. The lease renews itself on the server, so closing
//   the browser does not drop it; "until I take it back" stops by itself after 8 hours.
// * While lent: who has the card, when it comes back (a countdown, rewritten at most once a minute), Extend (+30 min) and Take it back now. The countdown is read through the app's one polite
//   live region (layout.js announce), only when its text changes and never more than once a minute.
// * Owner only: for anyone else (403) and on nodes without the GPU governor the widget stays hidden.
// * When the lend could not write the shared GPU lock file (another program holds it), a short warning says the
//   node's own guard may restart the chat model; after a LocalMesh restart cut a lend, a note says so (once).
// * Optional (Diagnostics only): release the card after N minutes without chats (off by default).
import { apiFetch, errorMessage } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";

const POLL_MS = 15000;
const COUNT_MIN_MS = 60000; // the live countdown changes at most once a minute (WCAG 2.2.2 / 4.1.3)
const DURATIONS = [
  ["30m", "30 minutes"],
  ["1h", "1 hour"],
  ["2h", "2 hours"],
  ["until", "Until I take it back"],
];
const IDLE_CHOICES = [[0, "Never"], [10, "After 10 minutes"], [30, "After 30 minutes"], [60, "After 1 hour"], [120, "After 2 hours"]];

/** "14:30" in the viewer's own time zone. */
export function clockTime(epochS) {
  return new Date(epochS * 1000).toLocaleTimeString(currentLang() || undefined, { hour: "2-digit", minute: "2-digit" });
}

/** "1 h 5 min" / "42 min" / "less than a minute". */
export function minutesLeft(s) {
  const m = Math.round(Math.max(0, s) / 60);
  if (m <= 1) return s > 0 && s < 60 ? t("less than a minute") : t("1 min");
  if (m < 60) return t(`${m} min`);
  const h = Math.floor(m / 60);
  return m % 60 ? t(`${h} h ${m % 60} min`) : t(`${h} h`);
}

/** The countdown line for a lend: "Back at 14:30 · 42 min left" or, until taken back, "Until you take it back
 * (at the latest 22:30)". */
export function countdownText(st, now = Date.now() / 1000) {
  if (!st || st.state !== "lent" || !st.ends_at) return "";
  const left = Math.max(0, st.ends_at - now);
  if (st.until_back) return t(`Until you take it back (at the latest ${clockTime(st.ends_at)})`);
  return t(`Back at ${clockTime(st.ends_at)} · ${minutesLeft(left)} left`);
}

/**
 * The widget. `openDialog` comes from projects.js. Returns { button, box, refresh }: `button` is the action
 * ("Free the GPU for other apps", hidden unless the card can be lent now), `box` the state (waiting, lent,
 * countdown, Extend, Take it back now, and with `settings` the idle-release choice). Both start hidden.
 */
export function createGpuLend({ openDialog, toast = () => {}, settings = false, onChange = () => {} }) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn-ghost gl-btn";
  button.hidden = true;
  button.innerHTML = `${icon("cpu", 14)} <span></span>`;
  button.querySelector("span").textContent = t("Free the GPU for other apps");

  const box = document.createElement("div");
  box.className = "gl-box";
  box.hidden = true;
  box.innerHTML = `
    <div class="gl-state" hidden>
      <p class="gl-line"><span class="gl-ico" aria-hidden="true"></span><strong class="gl-title"></strong></p>
      <p class="gl-count"></p>
      <p class="gl-note"></p>
      <p class="gl-warn" hidden></p>
      <div class="gl-actions"></div>
    </div>
    <p class="gl-restart" hidden></p>
    <p class="gl-err" hidden></p>
    <div class="gl-idle" hidden>
      <label class="gl-idle-label"><span></span>
        <select class="gl-idle-select"></select></label>
      <p class="gl-idle-hint"></p>
    </div>`;
  const stateEl = box.querySelector(".gl-state");
  const titleEl = box.querySelector(".gl-title");
  const countEl = box.querySelector(".gl-count");
  const noteEl = box.querySelector(".gl-note");
  const actionsEl = box.querySelector(".gl-actions");
  const errEl = box.querySelector(".gl-err");
  const warnEl = box.querySelector(".gl-warn");
  const restartEl = box.querySelector(".gl-restart");
  box.querySelector(".gl-ico").innerHTML = icon("cpu", 16);

  let st = null;
  let lastCount = { text: "", at: 0, key: "" };
  let pollTimer = 0;
  let busy = false;
  let interrupted = false; // the server said once that a restart ended the lend: shown until the next lend

  function actionButton(label, ico, kind, run) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `btn-ghost gl-act${kind ? ` ${kind}` : ""}`;
    b.innerHTML = `${icon(ico, 14)} <span></span>`;
    b.querySelector("span").textContent = label;
    b.addEventListener("click", async () => {
      if (busy) return;
      busy = true;
      b.disabled = true;
      try { await run(); } finally { busy = false; b.disabled = false; }
    });
    return b;
  }

  const onScreen = (el) => el.isConnected && el.getClientRects().length > 0;

  function showError(msg) {
    const changed = (msg || "") !== errEl.textContent;
    errEl.textContent = msg || "";
    errEl.hidden = !msg;
    if (msg && changed && onScreen(errEl)) announce(msg);
  }

  /** The countdown is a live region: rewritten when the minute changes, never more than once a minute, at once
   * when the lend itself changes (started, extended, taken back). */
  function setCount(text, key, force = false) {
    const now = Date.now();
    if (text === lastCount.text) return;
    if (!force && key === lastCount.key && now - lastCount.at < COUNT_MIN_MS) return;
    countEl.textContent = text;
    lastCount = { text, at: now, key };
    if (text && onScreen(countEl)) announce(text); // through the one polite live region
  }

  function waitingJobsText(jobs) {
    if (!jobs?.length) return "";
    const names = jobs.map((n) => (n === "llm" || n.startsWith("llm-") ? t("chat model") : n));
    return t(`Waiting to use it again: ${[...new Set(names)].join(", ")}`);
  }

  function render(force = false) {
    const lendable = st && st.available && st.state === "idle";
    button.hidden = !lendable;
    box.hidden = !(st && st.available);
    showError(st?.error ? t(`The GPU could not be lent: ${st.error}`) : "");
    if (st?.interrupted_at) interrupted = true;
    if (st && st.state !== "idle") interrupted = false;
    restartEl.textContent = interrupted ? t("The GPU lend ended when LocalMesh restarted.") : "";
    restartEl.hidden = !interrupted;
    // lent, but the shared lock file names another program: the node's own guard does not see the lend
    const noLock = st?.state === "lent" && st.lock === false;
    warnEl.textContent = noLock ? t("Another program holds the GPU lock file: the node's own guard may restart the chat model during the lend.") : "";
    warnEl.hidden = !noLock;
    actionsEl.replaceChildren();
    if (!st || !st.available || st.state === "idle") {
      stateEl.hidden = true;
      setCount("", "idle", true);
    } else if (st.state === "waiting") {
      stateEl.hidden = false;
      box.dataset.state = "waiting";
      titleEl.textContent = t(`Freeing the GPU for ${st.program}…`);
      setCount("", "waiting", true);
      noteEl.textContent = st.waiting_for
        ? t(`A LocalMesh job is not cut: waiting until it finishes (${t(st.waiting_for)}).`)
        : t("A LocalMesh job is not cut: waiting until it finishes.");
      actionsEl.append(actionButton(t("Cancel"), "x", "", stop));
    } else {
      stateEl.hidden = false;
      box.dataset.state = "lent";
      titleEl.textContent = t(`GPU lent to ${st.program}`);
      setCount(countdownText(st), `lent:${st.lease_id}:${st.ends_at}`, force);
      noteEl.textContent = waitingJobsText(st.waiting_jobs);
      actionsEl.append(actionButton(t("Extend 30 min"), "plus", "", extend),
        actionButton(t("Take it back now"), "refresh", "primary", stop));
    }
    box.classList.toggle("gl-has-state", !stateEl.hidden || !errEl.hidden || !restartEl.hidden
      || !box.querySelector(".gl-idle").hidden);
  }

  async function call(path, opts) {
    const res = await apiFetch(path, opts);
    if (res.status === 403 || res.status === 404) {
      st = { available: false };
      return null;
    }
    if (!res.ok) throw new Error(await errorMessage(res));
    return res.json();
  }

  async function refresh(force = false) {
    try {
      const data = await call("/api/gpu/lend");
      const before = st && `${st.state}:${st.lease_id || ""}:${st.ends_at || ""}`;
      st = data || { available: false };
      const after = `${st.state}:${st.lease_id || ""}:${st.ends_at || ""}`;
      render(force || before !== after);
      if (before && before !== after) onChange(st);
    } catch (_) {
      // a network blip: keep what is shown, the next poll tries again
    }
    schedule();
  }

  function schedule() {
    clearTimeout(pollTimer);
    // waiting for a running job: look sooner; otherwise once every 15 s while the widget is on screen
    const ms = st?.state === "waiting" ? 3000 : POLL_MS;
    pollTimer = setTimeout(() => {
      if (!button.isConnected && !box.isConnected) { pollTimer = 0; return; }
      if (document.visibilityState === "visible") refresh(); else schedule();
    }, ms);
  }

  async function act(path, opts, done) {
    showError("");
    try {
      const data = await call(path, opts);
      if (data) { st = data; render(true); onChange(st); if (done) toast(done); }
    } catch (e) {
      showError(e.message || String(e));
    }
    schedule();
  }

  const extend = () => act("/api/gpu/lend/extend", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ minutes: 30 }) }); // the new countdown is shown and announced: no toast on top
  const stop = () => act("/api/gpu/lend", { method: "DELETE" }, t("GPU taken back: the chat model comes back with the next chat"));

  function confirmDialog(returnTo) {
    let program = null;
    let choice = "1h";
    const stops = st?.stops_label || "";
    openDialog({
      title: t("Free the GPU for other apps?"),
      returnTo,
      className: "pdlg-gpulend",
      build: (body) => {
        body.innerHTML = `
          <p class="pdlg-sub gl-stops"></p>
          <label class="pdlg-label" for="glProgram"></label>
          <input id="glProgram" class="pdlg-input" type="text" maxlength="80" autocomplete="off" />
          <fieldset class="pdlg-choices"><legend class="pdlg-label"></legend></fieldset>
          <p class="pdlg-sub gl-safe"></p>`;
        body.querySelector(".gl-stops").textContent = stops
          ? t(`The chat model (${stops}) stops and its memory on the card is freed. Chats wait until the GPU comes back.`)
          : t("The chat model stops and its memory on the card is freed. Chats wait until the GPU comes back.");
        body.querySelector('label[for="glProgram"]').textContent = t("Which program needs the GPU?");
        program = body.querySelector("#glProgram");
        program.placeholder = t("other app");
        body.querySelector("legend").textContent = t("For how long?");
        const fs = body.querySelector("fieldset");
        for (const [value, label] of DURATIONS) {
          const row = document.createElement("label");
          row.className = "pdlg-choice";
          row.innerHTML = `<input type="radio" name="glDuration" /><span><strong></strong>${value === "until" ? "<small></small>" : ""}</span>`;
          const input = row.querySelector("input");
          input.value = value;
          input.checked = value === choice;
          input.addEventListener("change", () => { if (input.checked) choice = value; });
          row.querySelector("strong").textContent = t(label);
          if (value === "until") row.querySelector("small").textContent = t("It stops by itself after 8 hours.");
          fs.appendChild(row);
        }
        body.querySelector(".gl-safe").textContent = t("A LocalMesh job that is running is never cut: the GPU is freed when it finishes.");
      },
      initial: () => document.getElementById("glProgram"),
      actions: [
        { id: "cancel", label: t("Cancel") },
        { id: "lend", label: t("Free the GPU"), kind: "primary", run: async () => {
          showError("");
          try {
            const data = await call("/api/gpu/lend", { method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ program: (program?.value || "").trim(), duration: choice }) });
            if (data) { st = data; render(true); onChange(st); }
            // lent at once: the countdown is shown and announced; waiting: say why
            if (data?.state === "waiting") toast(t("Freeing the GPU: a LocalMesh job finishes first"));
          } catch (e) {
            toast(e.message || String(e));
            return false; // keep the dialog open
          }
          schedule();
          return true;
        } },
      ],
    });
  }

  button.addEventListener("click", (e) => confirmDialog(e.currentTarget));

  // -- release the card after chat inactivity (Settings only) ---------------------------------------------
  async function loadIdleSetting() {
    const wrap = box.querySelector(".gl-idle");
    try {
      const res = await apiFetch("/api/gpu/settings");
      if (!res.ok) return;
      const data = await res.json();
      if (!data.available) return;
      const sel = wrap.querySelector("select");
      wrap.querySelector(".gl-idle-label span").textContent = t("Release the GPU when the chat model is idle");
      wrap.querySelector(".gl-idle-hint").textContent = t("The chat model stops after this long without chats and comes back with the next chat (it takes about a minute).");
      sel.replaceChildren();
      const cur = data.idle_release_min || 0;
      const opts = IDLE_CHOICES.some(([m]) => m === cur) ? IDLE_CHOICES : [...IDLE_CHOICES, [cur, `After ${cur} minutes`]];
      for (const [m, label] of opts) {
        const o = document.createElement("option");
        o.value = String(m);
        o.textContent = t(label);
        o.selected = m === cur;
        sel.appendChild(o);
      }
      if (!sel.dataset.bound) {
        sel.dataset.bound = "1";
        sel.addEventListener("change", async () => {
          const m = Number(sel.value) || null;
          const r = await apiFetch("/api/gpu/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ idle_release_min: m }) });
          toast(r.ok ? (m ? t(`The GPU is released after ${m} minutes without chats`) : t("The chat model keeps the GPU"))
            : await errorMessage(r));
        });
      }
      wrap.hidden = false;
      box.hidden = false;
      box.classList.add("gl-has-state");
    } catch (_) {}
  }

  return {
    button,
    box,
    // the countdown is rewritten only when the lend changed (or once a minute): never by a refresh alone
    refresh: async () => { await refresh(); if (settings) await loadIdleSetting(); },
  };
}

/** The chat's wait line when the GPU is lent: "GPU lent to Blender, back at 14:30" from the server's step label
 * ("waiting for the GPU (GPU lent to Blender, back at 14:30)"), else null. */
export function lentWaitText(label) {
  const m = /GPU lent to (.+?)(?:, back at (\d{1,2}:\d{2}))?\)?$/.exec(String(label || ""));
  if (!m) return null;
  return m[2] ? t(`GPU lent to ${m[1]}, back at ${m[2]}`) : t(`GPU lent to ${m[1]}`);
}
