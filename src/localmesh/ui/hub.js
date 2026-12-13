// Activity and Library: what is running on this node, and everything it made.
//
// Activity polls /api/jobs (images, videos, printable parts, agent runs, and who holds the GPU) while it is open
// and keeps a badge with the number of running jobs. Library is a gallery of /api/library: images, videos and
// parts kept on disk, filterable, with "open the chat" and delete.

import { apiFetch, errorMessage } from "/assets/api.js";
import { icon } from "/assets/icons.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";

const KIND_ICON = { image: "image", video: "film", music: "music", part: "cube", agent: "terminal", chat: "chat" };
const KIND_LABEL = { image: "Image", video: "Video", music: "Music", part: "Printable part", agent: "Project agent", chat: "Answer" };
const STATUS_LABEL = { running: "Running", queued: "Queued", completed: "Done", failed: "Failed", cancelled: "Cancelled",
  discarded: "Discarded", applied: "Applied" };

function ago(ts) {
  if (!ts) return "";
  const s = Math.max(0, Date.now() / 1000 - ts);
  const fmt = new Intl.RelativeTimeFormat(document.documentElement.lang || undefined, { numeric: "auto" });
  if (s < 60) return fmt.format(-Math.round(s), "second");
  if (s < 3600) return fmt.format(-Math.round(s / 60), "minute");
  if (s < 86400) return fmt.format(-Math.round(s / 3600), "hour");
  return fmt.format(-Math.round(s / 86400), "day");
}

export function initHub({ openChat, showToast, onOpenChange }) {
  const panel = document.getElementById("hubPanel");
  const titleEl = document.getElementById("hubTitle");
  const body = document.getElementById("hubBody");
  const badges = document.querySelectorAll("[data-activity-badge]");
  let view = null;
  let timer = null;
  let filter = "";
  const blobUrls = [];

  const freeBlobs = () => { while (blobUrls.length) URL.revokeObjectURL(blobUrls.pop()); };
  const fileUrl = (item, name) => `/api/library/${encodeURIComponent(item.id)}/files/${encodeURIComponent(name)}`;
  async function blobUrl(item, name) {
    const u = URL.createObjectURL(await (await apiFetch(fileUrl(item, name))).blob());
    blobUrls.push(u);
    return u;
  }

  function setBadge(n) {
    badges.forEach((b) => { b.textContent = n ? String(n) : ""; b.hidden = !n; });
  }

  async function refreshBadge() {
    try {
      const res = await apiFetch("/api/jobs");
      if (res.ok) setBadge((await res.json()).running || 0);
    } catch (_) {}
  }

  // -- Activity ------------------------------------------------------------------------------
  async function renderActivity() {
    let data;
    try {
      const res = await apiFetch("/api/jobs");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (e) {
      body.innerHTML = `<div class="hub-empty">${escapeHtml(t("Could not load the activity."))}</div>`;
      return;
    }
    setBadge(data.running || 0);
    const gpu = data.gpu;
    const holderName = (h) => (h === "external" && gpu.external_programs?.length ? gpu.external_programs.join(", ") : h);
    const gpuLine = gpu ? `<div class="hub-gpu">${icon("cpu", 14)} ${escapeHtml(t("GPU"))}: <strong>${escapeHtml(gpu.switching ? `${gpu.switching[0] || "–"} → ${gpu.switching[1]}` : (holderName(gpu.holder) || t("free")))}</strong>${gpu.foreign_lock ? ` · ${escapeHtml(t("held by another program"))}: ${escapeHtml(gpu.foreign_lock)}` : ""}</div>` : "";
    if (!data.jobs.length) {
      body.innerHTML = `${gpuLine}<div class="hub-empty">${escapeHtml(t("Nothing running. Images, videos, music, printable parts and agent runs appear here."))}</div>`;
      return;
    }
    body.innerHTML = gpuLine + `<ul class="hub-jobs"></ul>`;
    const ul = body.querySelector(".hub-jobs");
    for (const j of data.jobs) {
      const li = document.createElement("li");
      li.className = `hub-job st-${j.status}`;
      const pct = typeof j.progress === "number" && j.status === "running" ? j.progress : null;
      li.innerHTML = `
        <span class="hub-job-ico">${icon(KIND_ICON[j.kind] || "zap", 18)}</span>
        <div class="hub-job-main">
          <div class="hub-job-title"></div>
          <div class="hub-job-meta">${escapeHtml(t(KIND_LABEL[j.kind] || j.kind))} · ${escapeHtml(t(STATUS_LABEL[j.status] || j.status))} · ${escapeHtml(ago(j.created_at))}${j.session_exists === false ? ` · ${escapeHtml(t("Chat deleted"))}` : ""}</div>
          ${pct !== null ? `<div class="hub-bar"><div style="width:${Math.max(3, pct)}%"></div></div>` : ""}
          ${j.error ? `<div class="hub-job-err"></div>` : ""}
        </div>
        <div class="hub-job-actions"></div>`;
      li.querySelector(".hub-job-title").textContent = j.title || "";
      if (j.error) li.querySelector(".hub-job-err").textContent = j.error;
      const actions = li.querySelector(".hub-job-actions");
      const running = j.status === "running" || j.status === "queued";
      // one Stop for every kind (images, videos, parts, agent runs, answers being written)
      const cancelUrl = running ? `/api/jobs/${encodeURIComponent(j.kind)}/${encodeURIComponent(j.id)}/cancel` : null;
      if (cancelUrl) {
        const stopBtn = button(t("Stop"), "stop", async () => {
          // the job is said to be stopping only when the server took the request; a refusal is shown, not hidden
          stopBtn.disabled = true;
          try {
            const res = await apiFetch(cancelUrl, { method: "POST" });
            if (!res.ok) throw new Error(await errorMessage(res));
            showToast(t("Stopping…"));
          } catch (err) {
            stopBtn.disabled = false;
            showToast(t("Could not stop the job:") + " " + (err.message || err));
          }
          renderActivity();
        });
        actions.appendChild(stopBtn);
      }
      if (j.session_id) actions.appendChild(chatButton(j));
      if (j.library_id) actions.appendChild(button(t("Library"), "grid", () => show("library")));
      ul.appendChild(li);
    }
  }

  // -- Library -------------------------------------------------------------------------------
  async function renderLibrary() {
    freeBlobs();
    const chips = ["", "image", "video", "music", "part"].map((k) =>
      `<button type="button" class="hub-chip${k === filter ? " active" : ""}" data-kind="${k}">${escapeHtml(t({ "": "All", image: "Images", video: "Videos", music: "Music", part: "Printable parts" }[k]))}</button>`).join("");
    body.innerHTML = `<div class="hub-chips">${chips}</div><div class="hub-grid"></div>`;
    body.querySelectorAll(".hub-chip").forEach((c) => c.addEventListener("click", () => { filter = c.dataset.kind; renderLibrary(); }));
    const grid = body.querySelector(".hub-grid");
    let items = [];
    try {
      const res = await apiFetch(`/api/library?limit=120${filter ? `&kind=${filter}` : ""}`);
      if (res.ok) items = (await res.json()).items || [];
    } catch (_) {}
    if (!items.length) {
      grid.outerHTML = `<div class="hub-empty">${escapeHtml(t("Nothing here yet. Images, videos, music and printable parts you create are kept here."))}</div>`;
      return;
    }
    for (const item of items) {
      const card = document.createElement("figure");
      card.className = `hub-card kind-${item.kind}`;
      card.innerHTML = `<div class="hub-thumb">${icon(KIND_ICON[item.kind] || "file", 28)}</div><figcaption><span class="hub-card-title"></span><span class="hub-card-meta">${escapeHtml(ago(item.created))}${item.session_exists === false ? ` · ${escapeHtml(t("Chat deleted"))}` : ""}</span></figcaption><div class="hub-card-actions"></div>`;
      card.querySelector(".hub-card-title").textContent = item.prompt || item.id;
      const thumb = card.querySelector(".hub-thumb");
      if (item.kind === "image" && item.files.includes("image.png")) {
        blobUrl(item, "image.png").then((u) => { thumb.innerHTML = ""; const img = new Image(); img.src = u; img.alt = item.prompt || ""; img.loading = "lazy"; thumb.appendChild(img); }).catch(() => {});
      }
      thumb.addEventListener("click", () => openItem(item));
      const actions = card.querySelector(".hub-card-actions");
      const main = item.kind === "image" ? "image.png" : item.kind === "video" ? "video.mp4"
        : item.kind === "music" ? item.files.find((f) => f.startsWith("song.")) : (item.files.find((f) => f.endsWith(".stl")) || item.files[0]);
      if (main) actions.appendChild(button(t("Download"), "download", async () => {
        const a = document.createElement("a");
        a.href = await blobUrl(item, main);
        a.download = main;
        a.click();
      }));
      if (item.session_id) actions.appendChild(chatButton(item));
      actions.appendChild(button(t("Delete"), "trash", async () => {
        if (!window.confirm(t("Delete this item from the library?"))) return;
        const res = await apiFetch(`/api/library/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        if (res.ok) { card.remove(); showToast(t("Deleted")); }
      }));
      grid.appendChild(card);
    }
  }

  async function openItem(item) {
    const box = document.createElement("div");
    box.className = "hub-lightbox";
    box.addEventListener("click", (e) => { if (e.target === box) box.remove(); });
    document.addEventListener("keydown", function esc(e) { if (e.key === "Escape") { box.remove(); document.removeEventListener("keydown", esc); } });
    if (item.kind === "image") {
      const img = new Image();
      img.src = await blobUrl(item, "image.png");
      box.appendChild(img);
    } else if (item.kind === "video") {
      const v = document.createElement("video");
      v.controls = true; v.autoplay = true; v.playsInline = true;
      v.src = await blobUrl(item, "video.mp4");
      box.appendChild(v);
    } else if (item.kind === "music") {
      const wrap = document.createElement("div");
      wrap.className = "hub-lightbox-text";
      const a = document.createElement("audio");
      a.controls = true; a.autoplay = true;
      a.src = await blobUrl(item, item.files.find((f) => f.startsWith("song.")));
      const ex = item.extra || {};
      const text = document.createElement("pre");
      text.textContent = `${ex.title || item.prompt || ""}\n\n${ex.notice ? `${t(ex.notice)}\n\n` : ""}${ex.lyrics && ex.lyrics !== "[Instrumental]" ? ex.lyrics : t("Instrumental")}`;
      wrap.append(a, text);
      box.appendChild(wrap);
    } else {
      const p = document.createElement("div");
      p.className = "hub-lightbox-text";
      const rep = (item.extra && item.extra.report) || {};
      p.textContent = `${item.prompt || ""}\n\n${rep.size_mm ? `${t("Size")}: ${rep.size_mm.join(" × ")} mm` : ""}\n${item.files.join(" · ")}`;
      box.appendChild(p);
    }
    document.body.appendChild(box);
  }

  // "Open chat" on something whose chat was deleted says so instead of opening nothing
  function chatButton(entry) {
    return button(t("Open chat"), "chat", () => {
      if (entry.session_exists === false) { showToast(t("The chat of this item no longer exists")); return; }
      close();
      openChat(entry.session_id);
    });
  }

  function button(label, ico, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "msg-act-btn";
    b.innerHTML = `${icon(ico, 13)}<span class="lbl"> </span>`;
    b.querySelector(".lbl").textContent = " " + label;
    b.addEventListener("click", onClick);
    return b;
  }

  // -- open / close --------------------------------------------------------------------------
  function show(which) {
    view = which;
    panel.classList.add("open");
    panel.setAttribute("aria-label", which === "activity" ? t("Activity") : t("Library"));
    titleEl.innerHTML = `${icon(which === "activity" ? "activity" : "grid", 18)} <span></span>`;
    titleEl.querySelector("span").textContent = which === "activity" ? t("Activity") : t("Library");
    document.querySelectorAll("[data-hub]").forEach((b) => b.classList.toggle("active", b.dataset.hub === which));
    clearInterval(timer);
    if (which === "activity") {
      renderActivity();
      timer = setInterval(() => { if (document.visibilityState === "visible") renderActivity(); }, 3000);
    } else {
      renderLibrary();
    }
    onOpenChange && onOpenChange(true);
  }

  function close() {
    if (!panel.classList.contains("open")) return;
    panel.classList.remove("open");
    clearInterval(timer);
    timer = null;
    view = null;
    freeBlobs();
    document.querySelectorAll("[data-hub]").forEach((b) => b.classList.remove("active"));
    onOpenChange && onOpenChange(false);
  }

  document.querySelectorAll("[data-hub]").forEach((b) => b.addEventListener("click", () => (view === b.dataset.hub ? close() : show(b.dataset.hub))));
  document.getElementById("hubCloseBtn").addEventListener("click", close);
  panel.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  refreshBadge();
  setInterval(() => { if (document.visibilityState === "visible" && !timer) refreshBadge(); }, 15000);
  return { show, close, isOpen: () => panel.classList.contains("open"), refreshBadge };
}
