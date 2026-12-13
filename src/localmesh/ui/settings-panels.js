// Settings panels: code agent, knowledge base, custom models, device links, speed dashboard, benchmark.
// Split out of app.js; app.js hands over the few helpers these panels share with the rest of the page.
import { apiFetch, errorMessage } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { icon } from "/assets/icons.js";
import { browserDictationAllowed, setBrowserDictationAllowed } from "/assets/dictation.js";

let app = {};
/** Called by app.js before any panel is used: { showToast, num, applySystemData, pullModelInUI }. */
export function bindSettingsPanels(helpers) {
  app = helpers;
}
const showToast = (...a) => app.showToast(...a);
const num = (...a) => app.num(...a);
const applySystemData = (...a) => app.applySystemData(...a);
const pullModelInUI = (...a) => app.pullModelInUI(...a);
const useKbToggle = document.getElementById("useKbToggle");

// ---- Code agent panel (renamed from "Project agent", D9): start a run, follow its steps, review the diff, apply or
// discard. A run can be filed in a project (#152): chosen before the start (filed when it stops), or afterwards with
// "File in the project"; the project keeps the result (summary, changed files, diff) across restarts.
let agentRunId = null;
let agentRun = null;
let agentWantProject = null; // a project picked before the list of projects arrived (Results → New run)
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
async function fillAgentProjects() {
  const sel = document.getElementById("agentProject");
  if (!sel) return;
  const keep = agentWantProject ?? sel.value;
  try {
    const res = await apiFetch("/api/projects");
    if (!res.ok) return;
    const projects = (await res.json()).projects || [];
    sel.innerHTML = "";
    const none = document.createElement("option");
    none.value = "";
    none.textContent = t("No project");
    sel.appendChild(none);
    projects.forEach((p) => {
      const o = document.createElement("option");
      o.value = p.project_id;
      o.textContent = p.name;
      sel.appendChild(o);
    });
    sel.value = projects.some((p) => p.project_id === keep) ? keep : "";
    agentWantProject = null;
  } catch (_) { /* the select keeps "No project" */ }
  if (agentRun) renderAgentRun(agentRun);
}
/** Open the panel with this project picked (a project's Results tab → New run). */
export function setAgentProject(pid) {
  agentWantProject = pid || "";
  const sel = document.getElementById("agentProject");
  if (sel && [...sel.options].some((o) => o.value === agentWantProject)) {
    sel.value = agentWantProject;
    agentWantProject = null;
  }
  fillAgentProjects();
}
function renderAgentRun(run) {
  agentRun = run;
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
  const fileBtn = document.getElementById("agentFileBtn");
  if (fileBtn) {
    const pick = document.getElementById("agentProject")?.value || "";
    fileBtn.hidden = !(reviewable || run.status === "applied") || Boolean(run.project_id) || !pick;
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
export function initAgentPanel() {
  const form = document.getElementById("agentForm");
  if (!form) return;
  if (form.dataset.wired) { fillAgentProjects(); return; } // projects may have changed since
  form.dataset.wired = "1";
  const post = (url, body) => apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const folder = document.getElementById("agentFolder").value.trim();
    const task = document.getElementById("agentTask").value.trim();
    if (!folder || !task) return;
    const project = document.getElementById("agentProject")?.value || "";
    const res = await post("/api/agent/runs", project ? { folder, task, project_id: project } : { folder, task });
    const data = await res.json();
    if (!res.ok) return showToast(data.detail || `HTTP ${res.status}`);
    agentRunId = data.id;
    clearTimeout(agentPoll);
    renderAgentRun(data);
    pollAgentRun();
  });
  document.getElementById("agentProject")?.addEventListener("change", () => { if (agentRun) renderAgentRun(agentRun); });
  document.getElementById("agentFileBtn")?.addEventListener("click", async () => {
    const sel = document.getElementById("agentProject");
    const pid = sel?.value;
    if (!agentRunId || !pid) return;
    const res = await post(`/api/projects/${encodeURIComponent(pid)}/items`, { kind: "agent", ref: agentRunId });
    if (!res.ok) return showToast(`${t("Could not file the result:")} ${await errorMessage(res)}`);
    agentRun = { ...agentRun, project_id: pid };
    renderAgentRun(agentRun);
    showToast(`${t("Result filed in")} ${sel.options[sel.selectedIndex]?.textContent || ""}`);
    window.dispatchEvent(new CustomEvent("lm:project-items-changed", { detail: { projectId: pid } }));
  });
  document.getElementById("agentCancelBtn").addEventListener("click", () => agentRunId && post(`/api/agent/runs/${agentRunId}/cancel`));
  document.getElementById("agentApplyBtn").addEventListener("click", async () => {
    if (!agentRunId || !confirm(t("Copy the changed files into your folder?"))) return;
    const res = await post(`/api/agent/runs/${agentRunId}/apply`);
    const data = await res.json();
    if (res.status === 409 && data.detail && Array.isArray(data.detail.conflicts)) {
      // the user edited some of these files after the agent's copy: nothing was written, say which ones
      const msg = t("Not applied: these files changed in your folder after the agent started:") + " " + data.detail.conflicts.join(", ");
      await pollAgentRun(); // refresh the diff, which now marks those files
      document.getElementById("agentSummary").textContent = msg;
      return showToast(msg);
    }
    if (!res.ok) return showToast(typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`);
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
  fillAgentProjects();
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
export async function loadKnowledgeBase() {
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
        (src) => `<div class="mesh-row" style="padding:5px 8px;"><span style="font-size:var(--fs-xs);overflow-wrap:anywhere;">${escapeHtml(src.source)}</span><span style="font-size:var(--fs-2xs);color:var(--muted);white-space:nowrap;">${num(src.chunk_count, "0")} chunks</span></div>`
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
        showToast(`Indexed ${d.files_indexed} files (${d.chunks_indexed} chunks)${d.files_removed ? `, removed ${d.files_removed} no longer on disk` : ""}${d.truncated ? " — limit reached, pick a smaller folder for the rest" : d.partial ? " — some folders were unreadable, nothing was removed" : ""}`);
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
    const fit = m.fits ? "" : " · does not fit the memory free now";
    row.innerHTML = `
      <div class="custom-item-name"><strong>${escapeHtml(m.name)}</strong> <span class="spec-role-wrap">${escapeHtml(m.role)}</span>
        <div class="custom-item-meta">${escapeHtml(m.hf_repo)} · ${m.params_b}B · ${escapeHtml(m.quantization)} · ~${m.est_memory_gb} GB${escapeHtml(t(fit))}</div>
        ${benchHtml(m.bench)}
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
export function initCustomModels() {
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

// ---- Capability catalogue (#148): each node's state and what it can do (Settings -> Network and devices) ----
const PEER_STATE = {
  configured: () => t("Not reached yet"),
  reachable: () => t("Reachable, nothing ready"),
  ready: () => t("Ready"),
  busy: () => t("Busy"),
  unauthorized: () => t("Access refused"),
  offline: () => t("Offline"),
  incompatible: () => t("Incompatible version"),
  limited: () => t("Older version, limited info"),
};
const PEER_STATE_HINT = {
  configured: () => t("Saved, not contacted yet: the first check runs in the background."),
  unauthorized: () => t("It refuses this node's token: pair the two nodes again with a PIN."),
  incompatible: () => t("It speaks another LocalMesh protocol: update both nodes."),
  limited: () => t("An older LocalMesh: it works, but tells less about what it can do."),
  offline: () => t("No answer: it may be off, asleep or on another network."),
};
const FUNCTION_LABEL = {
  chat: () => t("Chat"),
  images: () => t("Images"),
  video: () => t("Video"),
  music: () => t("Music"),
  parts: () => t("3D part"),
  speech: () => t("Voice"),
  embeddings: () => t("Search by meaning"),
};
const FUNCTION_STATE = {
  busy: () => t("busy"),
  configured: () => t("not ready"),
  missing: () => t("missing"),
};

export function peerStateLabel(state) {
  return (PEER_STATE[state] || PEER_STATE.configured)();
}

/** One chip per function the node has (off ones are left out): name, the chat model, limits, readiness. */
export function capabilityChips(functions) {
  const out = [];
  for (const [name, label] of Object.entries(FUNCTION_LABEL)) {
    const fn = functions?.[name];
    if (!fn || fn.state === "off") continue;
    let text = label();
    if (name === "chat") {
      const main = (fn.models || []).find((m) => (m.roles || []).some((r) => r !== "vision")) || (fn.models || [])[0];
      if (main?.name) text += ` · ${main.name}`;
    }
    if (name === "video" && fn.max_seconds) text += ` · ≤${fn.max_seconds} s`;
    if (name === "music" && fn.max_seconds) text += ` · ≤${Math.round(fn.max_seconds / 60)} min`;
    if (name === "images" && fn.max_size) text += ` · ${fn.max_size}`;
    const st = FUNCTION_STATE[fn.state];
    if (st) text += ` (${st()}${fn.missing ? `: ${fn.missing}` : ""})`;
    out.push(`<span class="cap-chip" data-state="${escapeHtml(fn.state)}" data-no-i18n>${escapeHtml(text)}</span>`);
  }
  return out.join("");
}

/** The catalogue part of a peer row: state badge, what it can do, version. */
export function peerCatalogueHtml(entry) {
  if (!entry) return "";
  const state = entry.state || "configured";
  const hint = PEER_STATE_HINT[state] ? PEER_STATE_HINT[state]() : "";
  const version = entry.app_version ? `LocalMesh ${entry.app_version}` : "";
  const chips = capabilityChips(entry.functions);
  return `<div class="device-cat">
      <span class="device-state" data-state="${escapeHtml(state)}">${escapeHtml(peerStateLabel(state))}</span>
      ${version ? `<span class="hint" data-no-i18n>${escapeHtml(version)}</span>` : ""}
    </div>
    ${chips ? `<div class="cap-chips">${chips}</div>` : ""}
    ${hint ? `<div class="hint">${escapeHtml(hint)}</div>` : ""}`;
}

// ---- Media forwarding (#151): which media kinds this node sends to a GPU node (owner only, off by default) ----
const FORWARD_KINDS = [["images", () => t("Images")], ["video", () => t("Video")], ["music", () => t("Music")],
  ["parts", () => t("3D part")]];

/** A short stable hash of a name: ids stay unique when two names differ only in characters an id drops. */
function nameHash(name) {
  let h = 5381;
  for (let i = 0; i < name.length; i++) h = ((h * 33) ^ name.charCodeAt(i)) >>> 0;
  return h.toString(36);
}

/** The allow controls of one LocalMesh peer: one select per media kind (off / there / there, else here). */
export function forwardControlsHtml(peerName, forward) {
  if (!forward) return "";
  const rules = forward.rules || {};
  const disabled = forward.can_edit ? "" : " disabled";
  const rows = FORWARD_KINDS.map(([kind, label]) => {
    const rule = rules[kind];
    const mine = rule && rule.peer === peerName ? rule.mode : "off";
    const elsewhere = rule && rule.peer !== peerName ? rule.peer : "";
    const id = `fwd-${kind}-${peerName.replace(/[^A-Za-z0-9_-]/g, "_")}-${nameHash(peerName)}`;
    return `<div class="fwd-row">
        <label for="${escapeHtml(id)}">${escapeHtml(label())}</label>
        <select id="${escapeHtml(id)}" class="fwd-select" data-peer="${escapeHtml(peerName)}" data-kind="${kind}"${disabled}>
          <option value="off"${mine === "off" ? " selected" : ""}>${escapeHtml(elsewhere ? t("Not here") : t("Off"))}</option>
          <option value="on"${mine === "on" ? " selected" : ""}>${escapeHtml(t("Always there"))}</option>
          <option value="prefer"${mine === "prefer" ? " selected" : ""}>${escapeHtml(t("There, else here"))}</option>
        </select>
      </div>`;
  }).join("");
  return `<details class="fwd-box"${Object.values(rules).some((r) => r.peer === peerName) ? " open" : ""}>
      <summary>${escapeHtml(t("Send media jobs to this node"))}</summary>
      <div class="hint">${escapeHtml(t("Off by default. Allowed jobs are made there and their files are copied back here; when it cannot be used the job is refused, unless you choose \"there, else here\"."))}</div>
      ${forward.can_edit ? "" : `<div class="hint">${escapeHtml(t("Only the owner can change this."))}</div>`}
      <div class="fwd-grid">${rows}</div>
    </details>`;
}

/** Saves a changed select (PUT /api/mesh/forward), then `after()` redraws the list and the route line. */
export function bindForwardControls(box, after) {
  box.querySelectorAll(".fwd-select").forEach((sel) => {
    sel.addEventListener("change", async () => {
      sel.disabled = true;
      try {
        const res = await apiFetch("/api/mesh/forward", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ peer: sel.dataset.peer, kind: sel.dataset.kind, mode: sel.value }),
        });
        if (!res.ok) throw new Error(await errorMessage(res));
        showToast(t("Saved"));
      } catch (err) {
        showToast(t("Could not save:") + " " + (err.message || err));
      }
      after();
    });
  });
}

/** This node's own capabilities, above the peers. */
export function renderSelfCaps(el, self) {
  if (!el) return;
  if (!self) { el.innerHTML = ""; return; }
  const state = self.status === "ready" ? "ready" : self.status === "busy" ? "busy" : "reachable";
  el.innerHTML = `<div class="mesh-row device-row">
      <div class="device-main">
        <div class="row"><strong data-no-i18n>${escapeHtml(self.node_name || t("This node"))}</strong>
          <span class="hint">${escapeHtml(t("This node"))}</span></div>
        <div class="device-cat">
          <span class="device-state" data-state="${state}">${escapeHtml(peerStateLabel(state))}</span>
          <span class="hint" data-no-i18n>LocalMesh ${escapeHtml(self.app_version || "")}</span>
        </div>
        <div class="cap-chips">${capabilityChips(self.functions)}</div>
      </div>
    </div>`;
}

// Device tokens: one revocable access link per device (owner only; hidden when the server has no token).
export function renderDeviceList(data) {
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
export function initMetricsDashboard() {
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
export function initDevices() {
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

// A benchmark result next to a model, with what it was measured on (#160): weights digest, engine, test
// version, node. Hashes are shortened; the details (tap or hover) give every value in full. A result of an older
// engine, file or test, or one stored before results had keys, is shown but flagged: it does not pick models.
const BENCH_CHANGED = {
  weights: "the model file changed",
  engine: "the engine changed",
  test: "the test changed",
  node: "measured on another node",
};
export function shortHash(id) {
  const v = String(id || "").replace(/^parts:/, "");
  return v.length > 12 ? v.slice(0, 12) : v;
}
export function benchHtml(b) {
  if (!b) return "";
  const nums = `${b.tasks_passed}/${b.tasks_total} code tasks · ${Math.round(b.write_tok_s)} tok/s`;
  const head = b.key_status === "current" ? `Measured here: ${nums}` : `Measured earlier: ${nums}`;
  let notes = "";
  if (b.key_status === "unknown") {
    notes = `<div class="spec-bench-old">${escapeHtml(t("Not used to pick models: measured before results had a version (unknown version)."))}</div>`;
  } else if (b.key_status === "stale") {
    const why = (b.key_changed || []).map((k) => BENCH_CHANGED[k]).filter(Boolean).map((w) => t(w));
    const text = why.length ? `${t("Not used to pick models:")} ${why.join(", ")}.` : t("Not used to pick models: the engine or the model file is not known yet.");
    notes = `<div class="spec-bench-old">${escapeHtml(text)}</div>`;
  }
  let key = "";
  if (b.key_status !== "unknown" && b.engine_id) {
    const hashed = !!b.weights_hashed;
    const weights = hashed ? shortHash(b.weights_id) : t("not hashed");
    const short = [b.engine_build || "?", b.engine_backend || "?", `${t("test")} v${b.test_version}`, weights].join(" · ");
    const full = [
      [t("Weights"), hashed ? `sha256 ${b.weights_id}` : `${b.weights_id.replace(/^name:/, "")} (${t("not hashed")})`],
      [t("Engine"), b.engine_id],
      [t("Test version"), String(b.test_version)],
      [t("Node"), b.node],
      [t("Measured"), b.timestamp_utc],
    ];
    const title = full.map(([k, v]) => `${k}: ${v}`).join("\n");
    key = `<details class="bench-key" data-no-i18n><summary title="${escapeHtml(title)}">${escapeHtml(short)}</summary>
      <dl>${full.map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v || "?")}</dd>`).join("")}</dl></details>`;
  }
  return `<div class="spec-bench">${escapeHtml(head)}</div>${notes}${key}`;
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
export function initBenchButton() {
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


// ---- Privacy: the browser-dictation consent given from the mic, shown and revocable here ----
export function initPrivacySettings() {
  const box = document.getElementById("browserDictationToggle");
  if (!box) return;
  box.checked = browserDictationAllowed();
  box.addEventListener("change", () => {
    setBrowserDictationAllowed(box.checked);
    showToast(box.checked ? t("Browser dictation allowed: your voice may go to an external service.") : t("Browser dictation off: dictation will ask again."));
  });
  // Another tab may have changed it.
  window.addEventListener("storage", (e) => {
    if (e.key === "lm_browser_dictation" || e.key === null) box.checked = browserDictationAllowed();
  });
}
