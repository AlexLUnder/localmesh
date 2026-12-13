// Diagnostics in Settings (#159, moved out of app.js): the node's gauges and loaded models, the whole mesh's
// telemetry, GPU status and who is using the GPU, and the GGUF files on disk (and freeing them).
import { apiFetch } from "/assets/api.js";
import { escapeHtml } from "/assets/canvas.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { state } from "/assets/state.js";
import { renderRadialGauge, renderSparkline } from "/assets/visuals.js";
import { applySystemData, loadSystemInfo } from "/assets/system-state.js";
import { appUpdateState, checkAppUpdateStatus, num, showToast } from "/assets/app.js";

// Who holds the GPU now (the LLM service LocalMesh uses, or a neighbour such as the image worker).
export function renderGpuStatus(info) {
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
export function renderGpuBusy(info) {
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

export async function deleteDiskFile(filename, label = null, skipConfirm = false) {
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
export async function loadDiskModels() {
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
export function renderThroughputSpark() {
  const sparkEl = document.getElementById("diagSpark");
  if (sparkEl) sparkEl.innerHTML = renderSparkline(state.tpsHistory);
}
export async function loadDiagnostics() {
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
