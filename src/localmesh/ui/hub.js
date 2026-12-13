// Activity and Library: what is running on this node, and everything it made.
//
// Activity polls /api/jobs (images, videos, printable parts, agent runs, and who holds the GPU) while it is open
// and keeps a badge with the number of running jobs. Library is a paginated gallery of /api/library: images,
// videos, music and parts kept on disk, filterable, with the space used, a viewer (protect from rotation),
// "open the chat" and delete.

import { apiFetch, errorMessage } from "/assets/api.js";
import { icon } from "/assets/icons.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { createGpuLend } from "/assets/gpu-lend.js";
import { decorateSong } from "/assets/music-studio.js";
import { estimateRange } from "/assets/job-estimate.js";
import { createUrlPool, formatBytes, lazyImage, libFileUrl, needsAuth, onDemandMedia, resetLazy } from "/assets/library-media.js";

const KIND_ICON = { image: "image", video: "film", music: "music", part: "cube", agent: "terminal", chat: "chat", export: "download", restore: "upload" };
const KIND_LABEL = { image: "Image", video: "Video", music: "Music", part: "Printable part", agent: "Code agent", chat: "Answer", export: "Export", restore: "Restore" };
const STATUS_LABEL = { running: "Running", queued: "Queued", completed: "Done", failed: "Failed", cancelled: "Cancelled",
  discarded: "Discarded", applied: "Applied", interrupted: "Interrupted", stop_requested: "Stop requested",
  stopped: "Stopped", stop_failed: "Stop failed", not_copied: "Done there, not copied", copying: "Copying" };

// the timed phases of a job (#147)
const PHASE_LABEL = { forward: "Sending to the GPU node", prompt: "Writing the prompt", queue: "Waiting for the GPU", gpu_switch: "Switching the GPU",
  load: "Loading the model", generate: "Generating", transfer: "Transferring", save: "Saving",
  // an export (#154)
  collect: "Reading the data", write: "Writing the archive", verify: "Checking the archive" };

function secs(n) {
  const v = Math.max(0, Math.round(n || 0));
  return v < 60 ? `${v} s` : `${Math.floor(v / 60)} min ${v % 60} s`;
}

/** "Waiting for the GPU: llm is working on the GPU · 12 s · 1 min 4 s in all" for a running job. */
function phaseLine(j) {
  if (!j.phase) return "";
  // the GPU is lent to another app (#197): "GPU lent to Blender, back at 14:30" says it all
  const lent = j.phase === "queue" && String(j.phase_detail || "").startsWith("GPU lent to");
  let line = lent ? t(j.phase_detail) : t(PHASE_LABEL[j.phase] || j.phase);
  if (j.phase_detail && j.phase !== "load" && !lent) line += `: ${t(j.phase_detail)}`;
  if (j.phase === "load" && j.phase_detail) line += ` (${j.phase_detail})`;
  line += ` · ${secs(j.phase_elapsed_s)}`;
  if (j.elapsed_s != null && j.elapsed_s > (j.phase_elapsed_s || 0)) line += ` · ${secs(j.elapsed_s)} ${t("in all")}`;
  return line;
}

/** The estimate given when the job started (D12): only from at least 5 comparable jobs of this node (the server sends
 * none otherwise), never a made-up number. It leaves out the wait for the GPU unless it could add the jobs ahead. */
function estimateLine(e) {
  if (!e) return "";
  const range = estimateRange(e);
  const what = e.covers === "queue" ? t("with the jobs ahead") : t("without the queue");
  return `${t("Usually")} ${range} ${what} (${e.samples} ${t("measured runs")})`;
}

function ago(ts) {
  if (!ts) return "";
  const s = Math.max(0, Date.now() / 1000 - ts);
  const fmt = new Intl.RelativeTimeFormat(document.documentElement.lang || undefined, { numeric: "auto" });
  if (s < 60) return fmt.format(-Math.round(s), "second");
  if (s < 3600) return fmt.format(-Math.round(s / 60), "minute");
  if (s < 86400) return fmt.format(-Math.round(s / 3600), "hour");
  return fmt.format(-Math.round(s / 86400), "day");
}

export function initHub({ openChat, showToast, onOpenChange, openDialog, clip = null }) {
  const panel = document.getElementById("hubPanel");
  // lend the GPU to another app (#197): above the list, outside what the 3 s refresh rewrites (focus stays)
  const lendSlot = document.getElementById("hubLend");
  const lend = openDialog ? createGpuLend({ openDialog, toast: showToast, onChange: () => renderActivity() }) : null;
  if (lend && lendSlot) lendSlot.append(lend.button, lend.box);
  const titleEl = document.getElementById("hubTitle");
  const body = document.getElementById("hubBody");
  const badges = document.querySelectorAll("[data-activity-badge]");
  let view = null;
  let timer = null;
  let filter = "";
  const pool = createUrlPool(); // thumbnails and downloads of the Library view, released when it changes

  const freeBlobs = () => pool.release();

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
          ${j.phase ? `<div class="hub-job-phase"></div>` : ""}
          ${j.estimate ? `<div class="hub-job-meta hub-job-estimate"></div>` : ""}
          ${!j.phase && j.status === "completed" && j.phases?.length ? `<div class="hub-job-meta hub-job-took"></div>` : ""}
          ${pct !== null ? `<div class="hub-bar"><div style="width:${Math.max(3, pct)}%"></div></div>` : ""}
          ${j.error ? `<div class="hub-job-err"></div>` : ""}
          ${j.stop?.state === "stop_failed" && j.stop.reason ? `<div class="hub-job-err hub-job-stop"></div>` : ""}
        </div>
        <div class="hub-job-actions"></div>`;
      li.querySelector(".hub-job-title").textContent = j.title || "";
      if (j.phase) li.querySelector(".hub-job-phase").textContent = phaseLine(j);
      if (j.estimate) li.querySelector(".hub-job-estimate").textContent = estimateLine(j.estimate);
      const took = li.querySelector(".hub-job-took");
      if (took) took.textContent = `${t("Took")}: ` + j.phases.map((p) => `${t(PHASE_LABEL[p.phase] || p.phase)} ${secs(p.seconds)}`).join(" · ");
      // an interrupted job says why (a restart), and why it cannot be sent again when that is the case
      if (j.error) li.querySelector(".hub-job-err").textContent = t(j.error) + (j.status === "interrupted" && !j.retryable && !j.retried_by && j.not_retryable_reason ? " " + t(j.not_retryable_reason) : "");
      if (j.stop?.state === "stop_failed" && j.stop.reason) li.querySelector(".hub-job-stop").textContent = `${t("Stop failed:")} ${t(j.stop.reason)}`;
      if (j.retried_by) li.querySelector(".hub-job-meta").append(` · ${t("Retried")}`);
      if (j.forwarded?.peer) {
        // made on another node (#151): where, and whether that node is an older version
        const node = document.createElement("span");
        node.className = "hub-job-node";
        node.dataset.noI18n = "";
        node.textContent = ` · ${t("On")} ${j.forwarded.peer}${j.forwarded.limited ? ` (${t("older version")})` : ""}`;
        li.querySelector(".hub-job-meta").append(node);
      }
      const actions = li.querySelector(".hub-job-actions");
      // Stop comes back after a failed stop; while a stop is requested the job only waits for its confirmation
      const running = j.status === "running" || j.status === "queued" || j.status === "stop_failed";
      // one Stop for every kind (images, videos, parts, agent runs, answers being written)
      const cancelUrl = running ? `/api/jobs/${encodeURIComponent(j.kind)}/${encodeURIComponent(j.id)}/cancel` : null;
      if (cancelUrl) {
        const stopBtn = button(t("Stop"), "stop", async () => {
          // the job is said to be stopping only when the server took the request; a refusal is shown, not hidden
          stopBtn.disabled = true;
          try {
            const res = await apiFetch(cancelUrl, { method: "POST" });
            if (res.status === 409) { renderActivity(); return; } // it finished meanwhile: nothing to stop
            if (!res.ok) throw new Error(await errorMessage(res));
            const out = await res.json();
            if (out.stop?.state === "stop_failed") throw new Error(t(out.stop.reason || "Stop failed"));
            showToast(t("Stop requested"));
          } catch (err) {
            stopBtn.disabled = false;
            showToast(t("Could not stop the job:") + " " + (err.message || err));
          }
          renderActivity();
        });
        actions.appendChild(stopBtn);
      }
      if (j.status === "not_copied" && j.forwarded) {
        // done on the other node, the copy here failed: copied again on request, never rendered again
        const copyBtn = button(t("Retry copy"), "download", async () => {
          copyBtn.disabled = true;
          try {
            const res = await apiFetch(`/api/jobs/${encodeURIComponent(j.kind)}/${encodeURIComponent(j.id)}/copy`, { method: "POST" });
            if (!res.ok) throw new Error(await errorMessage(res));
            showToast(t("Copying the result"));
          } catch (err) {
            copyBtn.disabled = false;
            showToast(t("Could not copy the result:") + " " + (err.message || err));
          }
          setTimeout(renderActivity, 800);
        });
        actions.appendChild(copyBtn);
      }
      if (j.retryable && j.session_exists === false) {
        // a deleted chat stays deleted: the server refuses Retry, and the list says why
        li.querySelector(".hub-job-main").insertAdjacentHTML("beforeend", `<div class="hub-job-meta"></div>`);
        li.querySelector(".hub-job-main").lastElementChild.textContent = t("The chat of this job was deleted: it cannot be sent again.");
      } else if (j.retryable) {
        // Interrupted · Retry: the server sends the stored request through its normal route (and the GPU queue)
        const retryBtn = button(t("Retry"), "refresh", async () => {
          retryBtn.disabled = true;
          try {
            const res = await apiFetch(`/api/jobs/${encodeURIComponent(j.kind)}/${encodeURIComponent(j.id)}/retry`, { method: "POST" });
            if (!res.ok) throw new Error(await errorMessage(res));
            showToast(t("Sent again"));
          } catch (err) {
            retryBtn.disabled = false;
            showToast(t("Could not retry the job:") + " " + (err.message || err));
          }
          renderActivity();
        });
        actions.appendChild(retryBtn);
      }
      if (j.session_id) actions.appendChild(chatButton(j));
      if (j.library_id) actions.appendChild(button(t("Library"), "grid", () => show("library")));
      ul.appendChild(li);
    }
  }

  // -- Library -------------------------------------------------------------------------------
  // 40 items a page with the server's cursor (next_before); the next page loads when the end of the grid comes
  // into view, or with "Load more". Thumbnails and media are read on demand (library-media.js).
  const PAGE = 40;
  let libGen = 0; // a newer render (another filter) makes older page loads drop their results

  async function renderLibrary() {
    freeBlobs();
    resetLazy(body);
    const gen = ++libGen;
    const chips = ["", "image", "video", "music", "part"].map((k) =>
      `<button type="button" class="hub-chip${k === filter ? " active" : ""}" data-kind="${k}" aria-pressed="${k === filter}">${escapeHtml(t({ "": "All", image: "Images", video: "Videos", music: "Music", part: "Printable parts" }[k]))}</button>`).join("");
    body.innerHTML = `<div class="hub-usage" hidden></div><div class="hub-chips" role="group">${chips}</div><div class="hub-grid"></div><div class="hub-more"><button type="button" class="msg-act-btn hub-more-btn" hidden></button></div>`;
    body.querySelector(".hub-chips").setAttribute("aria-label", t("Filter by kind"));
    body.querySelectorAll(".hub-chip").forEach((c) => c.addEventListener("click", () => {
      filter = c.dataset.kind;
      renderLibrary().then(() => body.querySelector(`.hub-chip[data-kind="${filter}"]`)?.focus());
    }));
    renderUsage();
    const grid = body.querySelector(".hub-grid");
    const moreBtn = body.querySelector(".hub-more-btn");
    moreBtn.textContent = t("Load more");
    let cursor = null;
    let loading = false;
    let shown = 0;

    async function loadPage() {
      if (loading || gen !== libGen) return;
      loading = true;
      moreBtn.disabled = true;
      let data = null;
      try {
        const q = new URLSearchParams({ limit: String(PAGE) });
        if (filter) q.set("kind", filter);
        if (cursor !== null) q.set("before", String(cursor));
        const res = await apiFetch(`/api/library?${q}`);
        if (res.ok) data = await res.json();
      } catch (_) {}
      loading = false;
      if (gen !== libGen) return;
      moreBtn.disabled = false;
      if (!data) {
        if (!shown) grid.outerHTML = `<div class="hub-empty">${escapeHtml(t("Could not load the library."))}</div>`;
        else showToast(t("Could not load the library."));
        return;
      }
      const items = data.items || [];
      if (!shown && !items.length) {
        grid.outerHTML = `<div class="hub-empty">${escapeHtml(t("Nothing here yet. Images, videos, music and printable parts you create are kept here."))}</div>`;
        moreBtn.hidden = true;
        return;
      }
      items.forEach((item) => grid.appendChild(libraryCard(item)));
      shown += items.length;
      cursor = data.next_before ?? null;
      moreBtn.hidden = cursor === null;
      if (cursor !== null) whenNearEnd();
    }

    // infinite scroll: the "Load more" button doubles as the sentinel
    function whenNearEnd() {
      if (typeof IntersectionObserver === "undefined") return;
      const io = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting)) { io.disconnect(); loadPage(); }
      }, { root: body, rootMargin: "400px 0px" });
      io.observe(moreBtn);
    }
    moreBtn.addEventListener("click", loadPage);
    await loadPage();
  }

  async function renderUsage() {
    const box = body.querySelector(".hub-usage");
    if (!box) return null;
    try {
      const res = await apiFetch("/api/library/usage");
      if (!res.ok) return null;
      const u = await res.json();
      box.hidden = false;
      box.classList.toggle("over", Boolean(u.over_limit));
      const line = t(`${formatBytes(u.bytes)} of ${formatBytes(u.max_bytes)} · ${u.items} ${u.items === 1 ? "item" : "items"}`);
      box.innerHTML = `<span class="hub-usage-line">${icon("grid", 13)} <span></span></span>`;
      box.querySelector(".hub-usage-line span").textContent = line;
      if (u.protected) {
        const p = document.createElement("span");
        p.className = "hub-usage-prot";
        p.textContent = t(`${u.protected} protected`);
        box.appendChild(p);
      }
      if (u.over_limit) {
        const w = document.createElement("div");
        w.className = "hub-usage-warn";
        w.setAttribute("role", "alert");
        w.textContent = t("The library is over its limit. Protected items are never removed; the oldest unprotected items are removed when the next new result is saved. Delete or unprotect items to free space.");
        box.appendChild(w);
      }
      return u;
    } catch (_) { return null; }
  }

  const mainFile = (item) => (item.kind === "image" ? "image.png" : item.kind === "video" ? "video.mp4"
    : item.kind === "music" ? item.files.find((f) => f.startsWith("song.")) : (item.files.find((f) => f.endsWith(".stl")) || item.files[0]));

  function libraryCard(item) {
    const card = document.createElement("div");
    card.className = `hub-card kind-${item.kind}`;
    card.dataset.id = item.id;
    const label = item.prompt || item.id;
    card.innerHTML = `<button type="button" class="hub-thumb"><span class="hub-kind-ico">${icon(KIND_ICON[item.kind] || "file", 28)}</span><span class="hub-prot-badge" hidden>${icon("lock", 12)}</span></button><div class="hub-card-cap"><span class="hub-card-title"></span><span class="hub-card-meta">${escapeHtml(t(KIND_LABEL[item.kind] || item.kind))} · ${escapeHtml(ago(item.created))}${item.session_exists === false ? ` · ${escapeHtml(t("Chat deleted"))}` : ""}</span></div><div class="hub-card-actions"></div>`;
    card.querySelector(".hub-card-title").textContent = label;
    const thumb = card.querySelector(".hub-thumb");
    thumb.setAttribute("aria-label", `${t("Open")}: ${label}`);
    syncProtected(card, item);
    if (item.kind === "image" && item.files.includes("image.png")) {
      const img = document.createElement("img");
      img.alt = item.prompt || "";
      img.addEventListener("load", () => thumb.querySelector(".hub-kind-ico")?.remove(), { once: true });
      thumb.prepend(img);
      lazyImage(img, item, pool, { root: body });
    }
    thumb.addEventListener("click", () => openItem(item, thumb));
    const actions = card.querySelector(".hub-card-actions");
    const main = mainFile(item);
    if (main) actions.appendChild(button(t("Download"), "download", () => download(item, main)));
    if (item.session_id) actions.appendChild(chatButton(item));
    actions.appendChild(button(t("Delete"), "trash", async () => {
      if (!window.confirm(t("Delete this item from the library?"))) return;
      const res = await apiFetch(`/api/library/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      if (res.ok) {
        const next = card.nextElementSibling || card.previousElementSibling;
        card.remove();
        showToast(t("Deleted"));
        (next?.querySelector(".hub-thumb") || body.querySelector(".hub-chip.active"))?.focus();
        renderUsage();
      } else {
        showToast(t("Could not delete the item:") + " " + await errorMessage(res));
      }
    }));
    return card;
  }

  function syncProtected(card, item) {
    const badge = card?.querySelector(".hub-prot-badge");
    if (!badge) return;
    badge.hidden = !item.protected;
    badge.title = t("Protected from rotation");
  }

  async function download(item, name) {
    const a = document.createElement("a");
    a.href = needsAuth() ? await pool.fetch(libFileUrl(item, name)) : libFileUrl(item, name);
    a.download = name;
    a.click();
  }

  // the viewer: a modal dialog with a visible close, Esc, focus kept inside and given back to the tile
  async function openItem(item, opener) {
    const box = document.createElement("div");
    box.className = "hub-lightbox";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.setAttribute("aria-label", item.prompt || t(KIND_LABEL[item.kind] || item.kind));
    box.innerHTML = `<div class="hub-lightbox-bar"><button type="button" class="hub-lb-btn hub-lb-project" aria-expanded="false" aria-controls="hubLbProjects"></button><button type="button" class="hub-lb-btn hub-lb-protect"></button><button type="button" class="hub-lb-btn hub-lb-close">${icon("x", 18)}<span></span></button></div><div id="hubLbProjects" class="hub-lb-projects" role="group" hidden></div><div class="hub-lightbox-stage"></div>`;
    box.querySelector(".hub-lb-close span").textContent = t("Close");
    const stage = box.querySelector(".hub-lightbox-stage");
    const viewPool = createUrlPool();
    const closeBox = () => {
      box.querySelectorAll("video, audio").forEach((m) => m.pause());
      box.remove();
      viewPool.release();
      document.removeEventListener("keydown", onKey, true);
      if (opener && opener.isConnected) opener.focus();
    };
    const focusables = () => [...box.querySelectorAll("button, [href], audio, video, input, textarea, summary, [tabindex]:not([tabindex='-1'])")]
      .filter((el) => !el.disabled && el.offsetParent !== null);
    function onKey(e) {
      if (!box.isConnected) return;
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeBox(); return; }
      if (e.key !== "Tab") return;
      const f = focusables();
      if (!f.length) return;
      const first = f[0];
      const last = f[f.length - 1];
      if (!box.contains(document.activeElement)) { e.preventDefault(); first.focus(); }
      else if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
    document.addEventListener("keydown", onKey, true);
    box.addEventListener("click", (e) => { if (e.target === box || e.target === stage) closeBox(); });
    box.querySelector(".hub-lb-close").addEventListener("click", closeBox);

    const protBtn = box.querySelector(".hub-lb-protect");
    const paintProt = () => {
      protBtn.innerHTML = `${icon(item.protected ? "unlock" : "lock", 16)}<span></span>`;
      protBtn.querySelector("span").textContent = item.protected ? t("Unprotect") : t("Protect");
      protBtn.setAttribute("aria-pressed", String(Boolean(item.protected)));
      protBtn.title = t("A protected item is never removed to make room");
    };
    paintProt();
    protBtn.addEventListener("click", async () => {
      protBtn.disabled = true;
      try {
        const res = await apiFetch(`/api/library/${encodeURIComponent(item.id)}`, {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ protected: !item.protected }),
        });
        if (!res.ok) throw new Error(await errorMessage(res));
        item.protected = Boolean((await res.json()).protected);
        paintProt();
        syncProtected(body.querySelector(`.hub-card[data-id="${CSS.escape(item.id)}"]`), item);
        const u = await renderUsage();
        // unprotecting never deletes now; over the limit the item goes when the next result is saved
        showToast(item.protected ? t("Protected: it will not be removed to make room")
          : u && u.over_limit ? t("No longer protected. The library is over its limit: this item may be removed when the next new result is saved.")
            : t("No longer protected"));
      } catch (err) {
        showToast(t("Could not change the protection:") + " " + (err.message || err));
      }
      protBtn.disabled = false;
      protBtn.focus();
    });

    wireAddToProject(box, item);
    wireClip(box, item, opener, closeBox);

    if (item.kind === "image") {
      const img = new Image();
      img.alt = item.prompt || "";
      stage.appendChild(img);
      if (needsAuth()) viewPool.fetch(libFileUrl(item, "image.png")).then((u) => { img.src = u; }).catch(() => {});
      else img.src = libFileUrl(item, "image.png");
    } else if (item.kind === "video") {
      stage.appendChild(onDemandMedia("video", item, "video.mp4", viewPool, { autoplay: true }));
    } else if (item.kind === "music") {
      const wrap = document.createElement("div");
      wrap.className = "hub-lightbox-text";
      const ex = item.extra || {};
      const text = document.createElement("pre");
      text.textContent = `${ex.title || item.prompt || ""}\n\n${ex.notice ? `${t(ex.notice)}\n\n` : ""}${ex.lyrics && ex.lyrics !== "[Instrumental]" ? ex.lyrics : t("Instrumental")}`;
      wrap.append(onDemandMedia("audio", item, item.files.find((f) => f.startsWith("song.")), viewPool, { autoplay: true }), text);
      // its parameters, Same settings again, another style, and Keep this take for one of two takes (#156)
      decorateSong(wrap, { ...ex, id: item.id }, {
        context: "library",
        onKept: (_kept, deleted) => deleted.forEach((id) => body.querySelector(`.hub-card[data-id="${CSS.escape(id)}"]`)?.remove()),
      });
      stage.appendChild(wrap);
    } else {
      const p = document.createElement("div");
      p.className = "hub-lightbox-text";
      const rep = (item.extra && item.extra.report) || {};
      p.textContent = `${item.prompt || ""}\n\n${rep.size_mm ? `${t("Size")}: ${rep.size_mm.join(" × ")} mm` : ""}\n${item.files.join(" · ")}`;
      stage.appendChild(p);
    }
    document.body.appendChild(box);
    box.querySelector(".hub-lb-close").focus();
  }

  // Photo to clip (#155): "Make a clip" on an image opens the sheet (format, crop, duration, quality, seed); "Same
  // settings again" on a clip made by it sends its stored effective parameters back. The job goes to Activity.
  function wireClip(box, item, opener, closeBox) {
    if (!clip || !clip.available()) return;
    const settings = item.kind === "video" && item.extra && item.extra.settings;
    if (!(item.kind === "image" && item.files.includes("image.png")) && !settings) return;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hub-lb-btn hub-lb-clip";
    b.innerHTML = `${icon(settings ? "refresh" : "film", 16)}<span></span>`;
    b.querySelector("span").textContent = settings ? t("Same settings again") : t("Make a clip");
    box.querySelector(".hub-lb-close").before(b);
    b.addEventListener("click", async () => {
      if (settings) {
        b.disabled = true;
        try {
          await clip.again(settings);
          closeBox();
          show("activity");
        } catch (err) {
          b.disabled = false;
          showToast(t("Clip not started:") + " " + (err.message || err));
        }
        return;
      }
      // the viewer closes first: one dialog at a time, and the focus goes back to the tile afterwards
      const back = opener && opener.isConnected ? opener : null;
      closeBox();
      clip.open(item, back, () => show("activity"));
    });
  }

  // "Add to project" (#152 step 4): file a library item in a project. An item made in a project chat is already in
  // that project (derived on the server): the button says so and still lets it be filed in another one. The list is
  // inline in the viewer (no second dialog over this one), one 44 px button per project.
  function wireAddToProject(box, item) {
    const btn = box.querySelector(".hub-lb-project");
    const list = box.querySelector(".hub-lb-projects");
    let projects = null;
    const inProjects = () => new Set([item.project_id, ...(item.projects || [])].filter(Boolean));
    const paint = () => {
      const names = projects ? projects.filter((p) => inProjects().has(p.project_id)).map((p) => p.name) : [];
      btn.innerHTML = `${icon("folder", 16)}<span></span>`;
      btn.querySelector("span").textContent = names.length ? `${t("In")} ${names.join(", ")}` : t("Add to project");
      btn.title = t("Add to project");
    };
    const fill = () => {
      list.innerHTML = "";
      const head = document.createElement("p");
      head.className = "hub-lb-projects-head";
      head.textContent = t("Add to project");
      list.appendChild(head);
      if (!projects || !projects.length) {
        const p = document.createElement("p");
        p.className = "hub-lb-projects-empty";
        p.textContent = projects ? t("No projects yet. Create one from the Projects section.") : t("Could not load the projects.");
        list.appendChild(p);
        return;
      }
      const have = inProjects();
      projects.forEach((p) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "hub-lb-proj";
        b.dataset.pid = p.project_id;
        const on = have.has(p.project_id);
        b.setAttribute("aria-pressed", String(on));
        b.disabled = on;
        b.innerHTML = `${icon(on ? "check" : "folder", 14)}<span></span>`;
        b.querySelector("span").textContent = on ? `${p.name} · ${t(item.project_id === p.project_id ? "made in its chats" : "added")}` : p.name;
        b.addEventListener("click", async () => {
          b.disabled = true;
          try {
            const res = await apiFetch(`/api/projects/${encodeURIComponent(p.project_id)}/items`, {
              method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "media", ref: item.id }),
            });
            if (!res.ok) throw new Error(await errorMessage(res));
            item.projects = [...(item.projects || []), p.project_id];
            showToast(`${t("Added to")} ${p.name}`);
            window.dispatchEvent(new CustomEvent("lm:project-items-changed", { detail: { projectId: p.project_id } }));
            paint();
            fill();
            list.hidden = true;
            btn.setAttribute("aria-expanded", "false");
            btn.focus();
          } catch (err) {
            b.disabled = false;
            showToast(t("Could not add it to the project:") + " " + (err.message || err));
          }
        });
        list.appendChild(b);
      });
    };
    paint();
    apiFetch("/api/projects").then((r) => (r.ok ? r.json() : null)).then((d) => { projects = d ? d.projects || [] : null; paint(); fill(); })
      .catch(() => { projects = null; fill(); });
    btn.addEventListener("click", () => {
      const open = list.hidden;
      list.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      if (open) {
        fill();
        (list.querySelector(".hub-lb-proj:not([disabled])") || btn).focus();
      }
    });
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
    if (lendSlot) lendSlot.hidden = which !== "activity" || !lend;
    if (which === "activity") {
      lend?.refresh();
      libGen += 1; // the Library's pending page loads, thumbnails and object URLs go with it
      freeBlobs();
      resetLazy(body);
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
    libGen += 1;
    freeBlobs();
    resetLazy(body);
    document.querySelectorAll("[data-hub]").forEach((b) => b.classList.remove("active"));
    onOpenChange && onOpenChange(false);
  }

  document.querySelectorAll("[data-hub]").forEach((b) => b.addEventListener("click", () => (view === b.dataset.hub ? close() : show(b.dataset.hub))));
  document.getElementById("hubCloseBtn").addEventListener("click", close);
  // handled here: the page-level Esc (drawer, Canvas sheet) must not close a second layer with the same key
  panel.addEventListener("keydown", (e) => { if (e.key === "Escape" && !e.defaultPrevented) { e.preventDefault(); close(); } });
  refreshBadge();
  setInterval(() => { if (document.visibilityState === "visible" && !timer) refreshBadge(); }, 15000);
  return { show, close, isOpen: () => panel.classList.contains("open"), refreshBadge, openItem };
}
