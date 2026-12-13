// The node's state in the page (#159, moved out of app.js): /api/system applied to the top bar, the composer and
// the Models settings, the onboarding banner, the GPU variant switch, and model downloads with their progress
// (re-attached after a reload).
import { apiFetch, errorMessage } from "/assets/api.js";
import { escapeHtml } from "/assets/canvas.js";
import { renderWorkModeChip } from "/assets/chat-model.js";
import { deleteDiskFile, loadDiskModels, renderGpuBusy, renderGpuStatus } from "/assets/diagnostics.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { initBenchButton, initCustomModels, initDevices, initMetricsDashboard } from "/assets/settings-panels.js";
import { state } from "/assets/state.js";
import {
  applyCreateModes, bannerDismissed, contextBudgetInfo, contextPresetSelect, downloadAllBtn, onboardingBanner,
  onboardingBtn, onboardingHelp, onboardingText, onboardingTitle, renderTopbar, showToast, statusPillSub,
  statusPillTitle, tierSelect, variantSelect,
} from "/assets/app.js";

export function applySystemData(data) {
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
export async function pullModelInUI(modelId, btn, cardEl) {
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
function formatEta(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}
// After a reload (or on another device), re-attach to downloads still running on the server.
export async function resumeRunningDownloads() {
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
export async function loadSystemInfo() {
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

export function renderVariant(v) {
  const row = document.getElementById("variantRow");
  if (!row || !variantSelect) return;
  row.hidden = !(v && v.available);
  if (!v || !v.available) return;
  variantSelect.options[1].textContent = `${t("Alternate model")} (${v.alt_model})`;
  variantSelect.value = v.default === "alt" ? "alt" : "main";
}
