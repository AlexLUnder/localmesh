// Export (D9, #154 step 9): a project, or everything, as one checked .zip.
//
// * Opens from a project's ⋯ menu ("Export…") and from Settings → Data ("Export everything").
// * Switches (role="switch", aria-checked): Chats and instructions (always on: aria-disabled), Uploaded files,
//   Media, Results (code agent results, off by default: diffs may hold code of the linked folder), Copy of the
//   linked folder (off: only names, sizes and fingerprints are kept), Memory (off; only when this node has it).
//   Each one shows its size; the footer shows the total. The choices are remembered per project (WCAG 3.3.7).
// * A fixed note lists what is never in the archive; a warning names the messages that look like they hold a key.
// * "Create archive" starts a job (Activity shows its phases); at the end the dialog offers Download and shows the
//   archive's SHA-256. Progress and the result go through the one polite live region.
import { apiFetch, errorMessage, getToken } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";
import { formatBytes } from "/assets/library-media.js";

const PREF_KEY = "lm_export_opts:";
const POLL_MS = 700;
const PHASE_TEXT = { collect: "Reading the data", write: "Writing the archive", verify: "Checking the archive" };

function num(n) {
  return Number(n || 0).toLocaleString(currentLang() || undefined);
}

function loadPrefs(scope) {
  try {
    const raw = JSON.parse(localStorage.getItem(PREF_KEY + scope) || "null");
    return raw && typeof raw === "object" ? raw : null;
  } catch (_) {
    return null;
  }
}

function savePrefs(scope, opts) {
  try { localStorage.setItem(PREF_KEY + scope, JSON.stringify(opts)); } catch (_) {}
}

/** The rows of the dialog for a preview from /api/export/preview. */
export function exportRows(plan) {
  const c = plan.chats || {};
  const chatsDetail = [c.sessions === 1 ? t("1 chat") : t(`${num(c.sessions)} chats`)];
  if (c.instructions) chatsDetail.push(t("instructions"));
  chatsDetail.push(t("saved citations"), t("always included"));
  const up = plan.uploaded_files || {};
  const media = plan.media || {};
  const res = plan.results || {};
  const fc = plan.folder_copies || {};
  const mem = plan.memory || {};
  const folders = (fc.folders || []).map((f) => f.name).filter(Boolean);
  const rows = [
    { key: "chats", ico: "chat", label: t("Chats and instructions"), detail: chatsDetail.join(" · "), bytes: c.bytes || 0, locked: true },
    { key: "uploaded_files", ico: "file", label: t("Uploaded files"),
      detail: `${up.count === 1 ? t("1 file") : t(`${num(up.count)} files`)} · ${formatBytes(up.bytes)}`, bytes: up.bytes || 0 },
    { key: "media", ico: "image", label: t("Media"),
      detail: `${media.count === 1 ? t("1 item") : t(`${num(media.count)} items`)} · ${formatBytes(media.bytes)}`, bytes: media.bytes || 0 },
    { key: "results", ico: "terminal", label: t("Results"),
      detail: `${res.agent === 1 ? t("1 agent result") : t(`${num(res.agent)} agent results`)} · ${t("Diffs may contain code from the linked folder.")}`,
      bytes: res.bytes || 0 },
  ];
  if (folders.length) {
    rows.push({ key: "folder_copies", ico: "folder", label: t("Copy of the linked folder"),
      detail: `${folders.join(", ")} · ${fc.files === 1 ? t("1 file") : t(`${num(fc.files)} files`)} · ${formatBytes(fc.bytes)}. ${t("When off, only names and fingerprints are kept.")}`,
      bytes: fc.bytes || 0, names: true });
  }
  if (mem.available) {
    rows.push({ key: "memory", ico: "brain", label: plan.scope?.kind === "project" ? t("Project memory") : t("Personal memory"),
      detail: mem.count === 1 ? t("1 item") : t(`${num(mem.count)} items`), bytes: mem.bytes || 0 });
  }
  return rows;
}

/** The warning about text that looks like a key: what, where, and that it is not changed. */
export function keyWarning(plan) {
  const list = plan.findings || [];
  const total = Number(plan.findings_total) || 0;
  if (!total) return "";
  const msgs = list.filter((f) => f.where === "message");
  const first = list[0] || {};
  const hint = first.hint && first.hint !== "key=" && first.hint !== "private key" ? ` («${first.hint}…»)` : "";
  let what;
  if (total === 1 && msgs.length === 1) what = t(`1 message in «${first.title || t("a chat")}» seems to contain a key`);
  else if (total === 1) what = t("1 item seems to contain a key");
  else what = t(`${num(total)} items seem to contain a key`);
  return `${what}${hint}. ${t("It stays as it is, but check before sharing.")}`;
}

/**
 * Open the export dialog. `scope`: "project:<id>" or "all"; `name`: the project's name (for the title).
 * `openDialog` comes from projects.js; `openSession(sid)` opens a chat a key warning points at.
 */
export function openExportDialog({ scope, name = "", returnTo = null, openDialog, toast = () => {}, openSession = null }) {
  const isProject = scope.startsWith("project:");
  let plan = null;
  let opts = null;
  let jobId = null;
  let job = null;
  let pollTimer = 0;
  let closed = false;
  let body = null;
  let foot = null;

  const dlg = openDialog({
    title: isProject ? `${t("Export")} «${name}»` : t("Export everything"),
    returnTo,
    className: "pdlg-export",
    build: (b) => { body = b; },
    actions: [],
  });
  foot = dlg.el.querySelector(".pdlg-foot");
  dlg.el.querySelector(".pdlg-title").setAttribute("data-no-i18n", "");
  const sub = document.createElement("p");
  sub.className = "pdlg-sub exp-sub";
  sub.textContent = t("A .zip archive with a manifest and SHA-256 fingerprints");
  const title = dlg.el.querySelector(".pdlg-head .pdlg-title");
  const headText = document.createElement("div");
  headText.className = "exp-head-text";
  title.before(headText);
  headText.append(title, sub);
  // the close button also stops polling (the job goes on: Activity shows it)
  const stopPolling = () => { closed = true; clearTimeout(pollTimer); };
  dlg.el.querySelector(".pdlg-x").addEventListener("click", stopPolling);
  const obs = new MutationObserver(() => { if (!dlg.el.isConnected) { stopPolling(); obs.disconnect(); } });
  obs.observe(document.body, { childList: true });

  function button(label, kind, run, action) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = kind ? `pdlg-btn ${kind}` : "pdlg-btn";
    b.innerHTML = label;
    if (action) b.dataset.action = action;
    b.addEventListener("click", run);
    return b;
  }

  function setFoot(total, buttons) {
    foot.innerHTML = "";
    const tot = document.createElement("span");
    tot.className = "exp-total";
    tot.textContent = total;
    foot.appendChild(tot);
    buttons.forEach((b) => foot.appendChild(b));
  }

  function totalText() {
    if (!plan || !opts) return "";
    const sum = exportRows(plan).filter((r) => r.locked || opts[r.key]).reduce((s, r) => s + (r.bytes || 0), 0);
    return `${t("About")} ${formatBytes(sum)}`;
  }

  function drawLoading() {
    body.innerHTML = `<div class="exp-rows" aria-busy="true">${'<div class="ph-skel exp-skel"></div>'.repeat(4)}</div>`;
    setFoot("", [button(escapeText(t("Cancel")), "", () => dlg.close(), "cancel")]);
  }

  function escapeText(s) {
    const d = document.createElement("span");
    d.textContent = s;
    return d.innerHTML;
  }

  function drawOptions() {
    const rows = exportRows(plan);
    body.innerHTML = "";
    const list = document.createElement("div");
    list.className = "exp-rows";
    rows.forEach((r) => {
      const row = document.createElement("div");
      row.className = "exp-row";
      row.dataset.key = r.key;
      const lid = `expL-${r.key}`;
      const did = `expD-${r.key}`;
      row.innerHTML = `<span class="exp-ico" aria-hidden="true">${icon(r.ico, 18)}</span>
        <span class="exp-text"><strong id="${lid}"></strong><small id="${did}"></small></span>
        <button type="button" class="exp-switch" role="switch" aria-labelledby="${lid}" aria-describedby="${did}"><span class="exp-knob" aria-hidden="true"></span></button>`;
      row.querySelector("strong").textContent = r.label;
      const small = row.querySelector("small");
      small.textContent = r.detail;
      if (r.names) small.setAttribute("data-no-i18n", "");
      const sw = row.querySelector(".exp-switch");
      const on = r.locked ? true : Boolean(opts[r.key]);
      sw.setAttribute("aria-checked", String(on));
      if (r.locked) sw.setAttribute("aria-disabled", "true");
      sw.addEventListener("click", () => {
        if (r.locked) return;
        opts[r.key] = !opts[r.key];
        sw.setAttribute("aria-checked", String(opts[r.key]));
        savePrefs(scope, opts);
        foot.querySelector(".exp-total").textContent = totalText();
      });
      list.appendChild(row);
    });
    body.appendChild(list);
    const never = document.createElement("p");
    never.className = "exp-note exp-never";
    never.innerHTML = `${icon("lock", 16)}<span><strong></strong> <span></span></span>`;
    never.querySelector("strong").textContent = t("Never in the archive:");
    never.querySelector("span span").textContent = t("access tokens, device keys, API keys, mesh node tokens, MCP server settings.");
    body.appendChild(never);
    const warn = keyWarning(plan);
    if (warn) {
      const box = document.createElement("div");
      box.className = "exp-note exp-warn";
      box.innerHTML = `${icon("key", 16)}<div class="exp-warn-main"><p></p><button type="button" class="pdlg-btn exp-show" aria-expanded="false"></button><ul class="exp-findings" hidden></ul></div>`;
      box.querySelector("p").textContent = warn;
      const show = box.querySelector(".exp-show");
      show.textContent = t("Show");
      const ul = box.querySelector(".exp-findings");
      ul.id = "expFindings";
      show.setAttribute("aria-controls", ul.id);
      (plan.findings || []).forEach((f) => {
        const li = document.createElement("li");
        const where = { message: t("Message"), instructions: t("Instructions"), result: t("Agent result"), memory: t("Memory") }[f.where] || f.where;
        if (f.where === "message" && f.session_id && openSession) {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "pdlg-link exp-open-chat";
          b.textContent = `${where}: ${f.title || f.session_id}`;
          b.setAttribute("data-no-i18n", "");
          b.addEventListener("click", () => { dlg.close(); openSession(f.session_id); });
          li.appendChild(b);
        } else {
          li.textContent = `${where}${f.title ? `: ${f.title}` : ""}`;
          li.setAttribute("data-no-i18n", "");
        }
        ul.appendChild(li);
      });
      show.addEventListener("click", () => {
        const open = ul.hidden;
        ul.hidden = !open;
        show.setAttribute("aria-expanded", String(open));
        show.textContent = open ? t("Hide") : t("Show");
      });
      body.appendChild(box);
    }
    const err = document.createElement("p");
    err.className = "pdlg-error";
    err.setAttribute("role", "alert");
    err.hidden = true;
    body.appendChild(err);
    setFoot(totalText(), [
      button(escapeText(t("Cancel")), "", () => dlg.close(), "cancel"),
      button(`${icon("download", 16)}<span>${escapeText(t("Create archive"))}</span>`, "primary", start, "create"),
    ]);
  }

  function drawProgress() {
    const phase = job?.phase ? t(PHASE_TEXT[job.phase] || job.phase) : t("Starting the export");
    let box = body.querySelector(".exp-progress");
    if (!box) {
      body.innerHTML = `<div class="exp-progress"><span class="exp-spin" aria-hidden="true">${icon("loader", 18)}</span><div><strong></strong><p class="pdlg-sub"></p></div></div>`;
      box = body.querySelector(".exp-progress");
      box.querySelector(".pdlg-sub").textContent = t("You can close this window: Activity shows the export.");
      setFoot("", [button(escapeText(t("Stop")), "", stop, "stop")]);
      foot.querySelector('[data-action="stop"]').focus();
    }
    const strong = box.querySelector("strong");
    if (strong.textContent !== phase) {
      strong.textContent = phase;
      announce(phase);
    }
  }

  function drawDone() {
    body.innerHTML = `<div class="exp-done"><p class="exp-done-title">${icon("check", 18)}<strong></strong></p>
      <p class="pdlg-sub exp-done-meta" data-no-i18n></p>
      <label class="pdlg-label" for="expSha">SHA-256</label>
      <input id="expSha" class="pdlg-input exp-sha" type="text" readonly data-no-i18n /></div>`;
    body.querySelector("strong").textContent = t("Archive ready");
    body.querySelector(".exp-done-meta").textContent = `${job.archive} · ${formatBytes(job.bytes)}`;
    body.querySelector(".exp-sha").value = job.sha256 || "";
    setFoot("", [
      button(escapeText(t("Close")), "", () => dlg.close(), "close"),
      button(`${icon("download", 16)}<span>${escapeText(t("Download"))}</span>`, "primary", download, "download"),
    ]);
    foot.querySelector('[data-action="download"]').focus();
    announce(`${t("Archive ready")}: ${job.archive}`);
  }

  function drawFailed(text) {
    body.innerHTML = `<p class="pdlg-error" role="alert"></p>`;
    body.querySelector("p").textContent = text;
    setFoot("", [
      button(escapeText(t("Close")), "", () => dlg.close(), "close"),
      button(escapeText(t("Try again")), "primary", () => (plan ? drawOptions() : dlg.close()), "retry"),
    ]);
    foot.querySelector('[data-action="retry"]').focus();
    announce(text);
  }

  async function start() {
    const btn = foot.querySelector('[data-action="create"]');
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope, options: opts }),
      });
      if (!res.ok) throw new Error(await errorMessage(res));
      const data = await res.json();
      jobId = data.job_id;
      job = data.job;
      drawProgress();
      poll();
    } catch (exc) {
      if (btn) btn.disabled = false;
      const err = body.querySelector(".pdlg-error");
      if (err) {
        err.textContent = `${t("Could not start the export:")} ${exc.message || ""}`;
        err.hidden = false;
      }
    }
  }

  async function poll() {
    if (closed || !jobId) return;
    try {
      const res = await apiFetch(`/api/export/${encodeURIComponent(jobId)}`);
      if (res.ok) job = await res.json();
    } catch (_) {}
    if (closed) return;
    if (job?.status === "completed") { drawDone(); return; }
    if (job?.status === "failed") { drawFailed(`${t("The export failed:")} ${t(job.error || "")}`); return; }
    if (job?.status === "cancelled") { drawFailed(t("The export was stopped: no archive was kept.")); return; }
    drawProgress();
    pollTimer = setTimeout(poll, POLL_MS);
  }

  async function stop() {
    try {
      await apiFetch(`/api/export/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    } catch (_) {}
  }

  async function download() {
    if (!getToken()) {
      // no token on this node: the browser saves the file itself (a multi-GB archive never sits in the tab's memory)
      const a = document.createElement("a");
      a.href = `/api/export/${encodeURIComponent(jobId)}/download`;
      a.download = job.archive || "localmesh-export.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      toast(t("Archive downloaded"));
      return;
    }
    try {
      const res = await apiFetch(`/api/export/${encodeURIComponent(jobId)}/download`);
      if (!res.ok) throw new Error(await errorMessage(res));
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = job.archive || "localmesh-export.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      toast(t("Archive downloaded"));
    } catch (exc) {
      toast(`${t("Could not download the archive:")} ${exc.message || ""}`);
    }
  }

  drawLoading();
  (async () => {
    try {
      const res = await apiFetch(`/api/export/preview?scope=${encodeURIComponent(scope)}`);
      if (!res.ok) throw new Error(await errorMessage(res));
      plan = await res.json();
      const saved = loadPrefs(scope) || {};
      opts = { ...plan.defaults };
      Object.keys(opts).forEach((k) => { if (typeof saved[k] === "boolean") opts[k] = saved[k]; });
      if (!plan.memory?.available) opts.memory = false;
      if (closed || !dlg.el.isConnected) return;
      drawOptions();
    } catch (exc) {
      if (!dlg.el.isConnected) return;
      drawFailed(`${t("Could not prepare the export:")} ${exc.message || ""}`);
    }
  })();
  return dlg;
}
