// First-run setup wizard: hardware -> engine + models (with progress) -> first prompt.
//
// Opens by itself only in real mode when the engine or the essential models are missing, and can be
// reopened from the welcome banner. Downloads are server-side jobs (resumable, shared with the
// "Specialists & Downloads" tab), so closing the wizard or reloading never loses progress.

import { apiFetch, errorMessage } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { trapFocus } from "/assets/layout.js";

const DONE_KEY = "lm_wizard_done";

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function wizardDone() {
  try {
    return localStorage.getItem(DONE_KEY) === "1";
  } catch (_) {
    return false;
  }
}

function markDone() {
  try {
    localStorage.setItem(DONE_KEY, "1");
  } catch (_) {}
}

/** Group specialists that share a GGUF file: one download serves several roles. */
function downloadUnits(specialists) {
  const byFile = new Map();
  for (const s of specialists) {
    const key = s.filename || s.model_id;
    const unit = byFile.get(key) || { key, model_id: s.model_id, roles: [], names: new Set(), download_gb: 0, downloaded: true, essential: false, has_mmproj: false };
    unit.roles.push(s.role);
    unit.names.add(s.name);
    unit.download_gb = Math.max(unit.download_gb, Number(s.download_gb) || 0);
    unit.downloaded = unit.downloaded && s.downloaded;
    if (s.served_by) unit.served_by = s.served_by;
    unit.essential = unit.essential || s.essential;
    // prefer the model that also brings the vision projector, so one download satisfies every role
    if (s.has_mmproj && !unit.has_mmproj) {
      unit.has_mmproj = true;
      unit.model_id = s.model_id;
    }
    byFile.set(key, unit);
  }
  return [...byFile.values()];
}

async function readSse(resp, onEvent) {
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
      let ev = "message";
      let data = "";
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) onEvent(ev, JSON.parse(data));
    }
  }
}

function fmtEta(s) {
  if (s == null) return "";
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

export function createOnboarding({ getSystemData, reloadSystem, onSendExample, toast }) {
  let root = null;
  let releaseFocus = null; // the focus trap of the open wizard
  let running = false;
  let cancelled = false;
  let currentModel = null;

  function close(markAsDone = false) {
    if (running) {
      toast(t("Downloads continue in the background — see System & Models."));
    }
    if (markAsDone) markDone();
    root?.remove();
    root = null;
    if (releaseFocus) { releaseFocus(); releaseFocus = null; }
  }

  function shell(stepIndex, bodyHtml, footerHtml) {
    const steps = [t("Your hardware"), t("Install"), t("Ready")];
    return `
      <div class="modal wizard" role="document">
        <div class="modal-head">
          <strong>${escapeHtml(t("Set up LocalMesh"))}</strong>
          <button class="btn-ghost btn-icon wiz-close" type="button" aria-label="${escapeHtml(t("Close"))}">×</button>
        </div>
        <ol class="wiz-steps">${steps
          .map((s, i) => `<li class="${i === stepIndex ? "active" : i < stepIndex ? "done" : ""}">${i < stepIndex ? "✓ " : ""}${escapeHtml(s)}</li>`)
          .join("")}</ol>
        <div class="modal-body wiz-body">${bodyHtml}</div>
        <div class="wiz-footer">${footerHtml}</div>
      </div>`;
  }

  function mount(html) {
    if (!root) {
      root = document.createElement("div");
      root.className = "modal-backdrop open wizard-backdrop";
      root.setAttribute("role", "dialog");
      root.setAttribute("aria-modal", "true");
      root.setAttribute("aria-label", t("Set up LocalMesh"));
      document.body.appendChild(root);
      root.addEventListener("keydown", (e) => {
        if (e.key === "Escape") close(false);
      });
      // a dialog: Tab stays inside, the focus goes back to where it was when the wizard closes
      releaseFocus = trapFocus(root);
    }
    root.innerHTML = html;
    root.querySelector(".wiz-close")?.addEventListener("click", () => close(false));
    const focusable = root.querySelector(".wiz-footer .btn-pull, .wiz-footer button");
    if (focusable) setTimeout(() => focusable.focus(), 0);
  }

  // ---------------------------------------------------------------- step 1
  function stepHardware() {
    const data = getSystemData();
    if (!data) return;
    const hw = data.hardware;
    const gpu = hw.gpus && hw.gpus.length ? hw.gpus[0].name : t("No dedicated GPU (CPU / unified memory)");
    const units = downloadUnits(data.specialists || []);
    const rows = units
      .map((u, i) => {
        const checked = !u.downloaded && u.essential ? "checked" : "";
        const status = u.served_by ? `<span class="wiz-ok">${escapeHtml(t("On your model server"))}</span>`
          : u.downloaded ? `<span class="wiz-ok">${escapeHtml(t("Already installed"))}</span>` : `~${u.download_gb} GB`;
        return `
          <label class="wiz-model ${u.downloaded ? "is-done" : ""}">
            <input type="checkbox" data-unit="${i}" ${checked} ${u.downloaded ? "disabled" : ""} />
            <span class="wiz-model-main">
              <strong>${escapeHtml([...u.names][0])}</strong>
              <span class="wiz-roles">${u.roles.map((r) => escapeHtml(t(r))).join(" · ")}${u.essential ? "" : ` · <em>${escapeHtml(t("optional"))}</em>`}</span>
            </span>
            <span class="wiz-size">${status}</span>
          </label>`;
      })
      .join("");
    const body = `
      <p class="wiz-lead">${escapeHtml(t("LocalMesh picked the best models for this machine. They run on your hardware; the models are downloaded once, and nothing else leaves your devices unless you choose an external service."))}</p>
      <div class="wiz-hw">
        <div><span>${escapeHtml(t("Graphics"))}</span><strong>${escapeHtml(gpu)}</strong></div>
        <div><span>${escapeHtml(t("Memory"))}</span><strong>${escapeHtml(String(hw.ram_total_gb))} GB RAM</strong></div>
        <div><span>${escapeHtml(t("Profile"))}</span><strong>${escapeHtml(hw.tier_label)}</strong></div>
        <div><span>${escapeHtml(t("Engine"))}</span><strong>${escapeHtml(data.engine_installed ? t("Installed") : t("To install (~50-200 MB)"))}</strong></div>
      </div>
      <div class="wiz-models">${rows}</div>
      <div class="wiz-total" id="wizTotal"></div>
      <button class="btn-ghost wiz-import" type="button">${escapeHtml(t("I already have models in Ollama / LM Studio: use them (0 GB)"))}</button>`;
    const footer = `
      <button class="btn-ghost wiz-skip" type="button">${escapeHtml(t("Not now"))}</button>
      <button class="btn-pull wiz-next" type="button">${escapeHtml(t("Install"))}</button>`;
    mount(shell(0, body, footer));

    const updateTotal = () => {
      const picked = [...root.querySelectorAll("input[data-unit]:checked")].map((el) => units[Number(el.dataset.unit)]);
      const gb = picked.reduce((a, u) => a + u.download_gb, 0);
      const free = data.disk_free_gb;
      const warn = free != null && gb > free - 2;
      root.querySelector("#wizTotal").innerHTML =
        `${escapeHtml(t("To download"))}: <strong>~${gb.toFixed(1)} GB</strong>` +
        (free != null ? ` · ${escapeHtml(t("free disk"))}: ${free} GB` : "") +
        (warn ? ` <span class="wiz-warn">${escapeHtml(t("Not enough disk space"))}</span>` : "");
      const next = root.querySelector(".wiz-next");
      next.disabled = warn || (!picked.length && data.engine_installed);
      next.textContent = !picked.length && data.engine_installed ? t("Nothing to install") : t("Install");
    };
    root.querySelectorAll("input[data-unit]").forEach((el) => el.addEventListener("change", updateTotal));
    updateTotal();

    root.querySelector(".wiz-skip").addEventListener("click", () => close(true));
    root.querySelector(".wiz-import").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      btn.disabled = true;
      btn.textContent = t("Looking for local models...");
      try {
        const res = await apiFetch("/api/models/import-local", { method: "POST" });
        const rep = res.ok ? await res.json() : null;
        toast(rep && rep.linked_count ? t(`Linked ${rep.linked_count} local model(s) (${rep.saved_gb} GB saved, 0 copy!)`) : t("No new matching models found in Ollama / LM Studio / HF cache."));
      } finally {
        await reloadSystem();
        stepHardware();
      }
    });
    root.querySelector(".wiz-next").addEventListener("click", () => {
      const picked = [...root.querySelectorAll("input[data-unit]:checked")].map((el) => units[Number(el.dataset.unit)]);
      stepInstall(picked, !data.engine_installed);
    });
  }

  // ---------------------------------------------------------------- step 2
  async function stepInstall(units, needEngine) {
    cancelled = false;
    const items = [];
    if (needEngine) items.push({ kind: "engine", label: t("Inference engine (llama.cpp)") });
    for (const u of units) items.push({ kind: "model", label: [...u.names][0], unit: u });
    const body = `
      <p class="wiz-lead">${escapeHtml(t("Downloading. You can close this window: downloads continue in the background and resume if interrupted."))}</p>
      <div class="wiz-progress-list">${items
        .map(
          (it, i) => `
        <div class="wiz-item" data-item="${i}">
          <div class="wiz-item-head"><strong>${escapeHtml(it.label)}</strong><span class="wiz-item-status">${escapeHtml(t("Waiting"))}</span></div>
          <div class="wiz-bar"><div class="wiz-fill" style="width:0%"></div></div>
        </div>`
        )
        .join("")}</div>`;
    const footer = `
      <button class="btn-ghost wiz-cancel" type="button">${escapeHtml(t("Pause"))}</button>
      <button class="btn-pull wiz-next" type="button" disabled>${escapeHtml(t("Continue"))}</button>`;
    mount(shell(1, body, footer));
    const itemEl = (i) => root?.querySelector(`[data-item="${i}"]`);
    const setStatus = (i, text, pct = null, cls = "") => {
      const el = itemEl(i);
      if (!el) return;
      el.querySelector(".wiz-item-status").textContent = text;
      if (pct != null) el.querySelector(".wiz-fill").style.width = `${pct}%`;
      el.className = `wiz-item ${cls}`;
    };
    root.querySelector(".wiz-cancel").addEventListener("click", async () => {
      cancelled = true;
      if (currentModel) await apiFetch(`/api/models/downloads/${encodeURIComponent(currentModel)}/cancel`, { method: "POST" });
    });

    running = true;
    let failures = 0;
    for (let i = 0; i < items.length && !cancelled; i++) {
      const it = items[i];
      if (it.kind === "engine") {
        setStatus(i, t("Installing..."), 30, "running");
        try {
          const res = await apiFetch("/api/engine/update", { method: "POST" });
          if (!res.ok) throw new Error(await errorMessage(res));
          setStatus(i, t("Installed"), 100, "done");
        } catch (err) {
          failures += 1;
          setStatus(i, `${t("Error")}: ${err.message || err}`, null, "failed");
        }
        continue;
      }
      currentModel = it.unit.model_id;
      setStatus(i, t("Starting..."), 0, "running");
      try {
        const res = await apiFetch("/api/models/pull", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_id: it.unit.model_id }),
        });
        if (!res.ok || !res.body) throw new Error(await errorMessage(res));
        let ok = false;
        await readSse(res, (ev, p) => {
          if (ev === "progress") {
            const extra = [p.speed_mbps ? `${p.speed_mbps} MB/s` : "", p.eta_s != null ? `${fmtEta(p.eta_s)} ${t("left")}` : ""].filter(Boolean).join(" · ");
            setStatus(i, `${p.percent}% · ${p.mb_done}/${p.mb_total} MB${extra ? " · " + extra : ""}`, p.percent, "running");
          } else if (ev === "done") {
            ok = true;
            setStatus(i, t("Ready"), 100, "done");
          } else if (ev === "error") {
            setStatus(i, p.cancelled ? t("Paused — resumes from where it stopped") : `${t("Error")}: ${p.message}`, null, p.cancelled ? "paused" : "failed");
          }
        });
        if (!ok) failures += 1;
      } catch (err) {
        failures += 1;
        setStatus(i, `${t("Error")}: ${err.message || err}`, null, "failed");
      }
    }
    running = false;
    currentModel = null;
    await reloadSystem();
    if (!root) return;
    const next = root.querySelector(".wiz-next");
    const pause = root.querySelector(".wiz-cancel");
    if (failures || cancelled) {
      pause.textContent = t("Close");
      pause.onclick = () => close(false);
      next.disabled = false;
      next.textContent = t("Retry");
      next.onclick = () => stepInstall(units, needEngine && !getSystemData()?.engine_installed);
    } else {
      stepReady();
    }
  }

  // ---------------------------------------------------------------- step 3
  function stepReady() {
    markDone();
    const examples = [
      t("Create a snake game in HTML"),
      t("Explain how photosynthesis works, simply"),
      t("Write a Python script that reads a CSV and makes a chart"),
    ];
    const body = `
      <div class="wiz-ready">
        <div class="wiz-ready-icon">✓</div>
        <h3>${escapeHtml(t("LocalMesh is ready"))}</h3>
        <p>${escapeHtml(t("Try one of these, or just type your question."))}</p>
        <div class="wiz-examples">${examples.map((e) => `<button class="btn-ghost wiz-example" type="button">${escapeHtml(e)}</button>`).join("")}</div>
      </div>`;
    const footer = `<button class="btn-pull wiz-done" type="button">${escapeHtml(t("Start chatting"))}</button>`;
    mount(shell(2, body, footer));
    root.querySelector(".wiz-done").addEventListener("click", () => close(true));
    root.querySelectorAll(".wiz-example").forEach((b) =>
      b.addEventListener("click", () => {
        const text = b.textContent;
        close(true);
        onSendExample(text);
      })
    );
  }

  return {
    open: stepHardware,
    /** Auto-open on first run in real mode when the engine or essential models are missing. */
    maybeAutoOpen(data) {
      if (!data || data.mode !== "real" || wizardDone() || root) return false;
      const essentialMissing = (data.specialists || []).some((s) => s.essential && !s.downloaded);
      if (!data.engine_installed || essentialMissing) {
        stepHardware();
        return true;
      }
      return false;
    },
  };
}
