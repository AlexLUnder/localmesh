// The mesh in Settings (#159, moved out of app.js): the peers and their state, the execution target pill, the
// peer form's engine fields, and llama.cpp RPC workers.
import { apiFetch } from "/assets/api.js";
import { escapeHtml } from "/assets/canvas.js";
import { t } from "/assets/i18n.js";
import {
  bindForwardControls, forwardControlsHtml, peerCatalogueHtml, renderSelfCaps,
} from "/assets/settings-panels.js";
import { state } from "/assets/state.js";
import { applySystemData } from "/assets/system-state.js";
import { renderMeshTopology } from "/assets/visuals.js";
import {
  activeTargetPill, num, peerApiKeyInput, peerEngineSelect, peerModelInput, peerPinInputEl, renderTopbar,
  routeLineApi, rpcStatusBadge, rpcWorkersInput, showToast,
} from "/assets/app.js";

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
export async function loadMeshInfo() {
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

export function syncPeerEngineFields() {
  const isOpenAI = peerEngineSelect && peerEngineSelect.value === "openai";
  if (peerModelInput) peerModelInput.style.display = isOpenAI ? "" : "none";
  if (peerApiKeyInput) peerApiKeyInput.style.display = isOpenAI ? "" : "none";
  if (peerPinInputEl) peerPinInputEl.style.display = isOpenAI ? "none" : "";
}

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
