// A project's sources (D9, #153 step 5): the Sources tab of the project home.
//
// * "Upload files" (primary) and "Link folder" (a folder of this node's Knowledge base, or a path to index now).
// * A one-line summary with a count per state, then one row per source: an icon, the name, and its state as text
//   plus an icon (never colour alone): Ready · N passages, Partly read · what was read, Unreadable · why (with
//   Replace and Remove), Reading, Not found.
// * Each row's ⋯ menu: Read again, Remove. Additions and removals go through the one polite live region.
import { apiFetch, errorMessage } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";

const ACCEPT = ".md,.txt,.py,.js,.ts,.json,.yaml,.yml,.csv,.sql,.html,.css,.toml,.ini,.rst,.sh,.ps1,.pdf,.xlsx";
const STATE_ORDER = ["ready", "partial", "unreadable", "pending", "missing"];
// the server's limit per file (it says so in the list answer); this is only the value before the first answer
const DEFAULT_MAX_UPLOAD = 20 * 1024 * 1024;

/** A number in the language of the UI (5,000 in English, 5.000 in Italian), not the browser's. */
function num(n) {
  return Number(n || 0).toLocaleString(currentLang() || undefined);
}

/** The bold label and the detail line of a source's state. */
export function stateText(src) {
  const d = src.detail || {};
  const folder = src.kind === "folder";
  switch (src.state) {
    case "ready":
      if (folder) return { ico: "check", label: d.files === 1 ? t("1 file") : t(`${num(d.files)} files`), detail: t("Folder on this node") };
      return { ico: "check", label: t("Ready"), detail: d.chunks === 1 ? t("1 passage") : t(`${num(d.chunks)} passages`) };
    case "partial": {
      const parts = [];
      if (d.rows_total) {
        if ((d.sheets_read || []).length === 1) parts.push(t(`only the sheet «${d.sheets_read[0]}»`));
        parts.push(d.rows_total_more
          ? t(`${num(d.rows_read)} rows of more than ${num(d.rows_total)}`)
          : t(`${num(d.rows_read)} rows of ${num(d.rows_total)}`));
      } else if (d.pages_total) {
        parts.push(t(`${num(d.pages_read)} pages of ${num(d.pages_total)}`));
      } else if (folder) {
        parts.push(d.files === 1 ? t("1 file") : t(`${num(d.files)} files`));
        if (d.files_failed) parts.push(t(`${num(d.files_failed)} not readable`));
        if (d.files_skipped) parts.push(t(`${num(d.files_skipped)} too large`));
        if (d.truncated) parts.push(t("file limit reached"));
      }
      return { ico: "alert", label: t("Partly read"), detail: parts.join(", ") };
    }
    case "unreadable": {
      const why = {
        scanned_pdf: t("Scanned PDF, no text to read"),
        encrypted: t("Encrypted file"),
        empty: t("Empty file"),
        unsupported: t("File type not supported"),
        too_large: t("Too large to read"),
      }[d.reason] || t("The file could not be read");
      return { ico: "file-x", label: t("Unreadable"), detail: why };
    }
    case "missing":
      return { ico: "x", label: folder ? t("Folder not found") : t("File not found"), detail: t("moved or deleted") };
    default:
      return { ico: "loader", label: t("Reading"), detail: "" };
  }
}

/**
 * The Sources panel. `openDialog` and `popupMenu` come from projects.js; `onChange(pid, summary)` is called when the
 * counts change (the tab shows the total).
 */
export function createProjectSources({ toast, openDialog, popupMenu, onChange }) {
  const cache = new Map(); // pid -> { sources, summary, folders, loading, error }
  let target = null; // { el, pid }: where the panel is drawn now

  const entry = (pid) => cache.get(pid) || { sources: [], summary: null, folders: [], maxUpload: 0, loading: true, error: "" };
  const base = (pid) => `/api/projects/${encodeURIComponent(pid)}/sources`;

  async function load(pid) {
    const cur = entry(pid);
    cache.set(pid, { ...cur, loading: !cur.summary, error: "" });
    draw();
    try {
      const res = await apiFetch(base(pid));
      if (!res.ok) throw new Error(await errorMessage(res));
      const data = await res.json();
      cache.set(pid, { sources: data.sources || [], summary: data.summary || null, folders: data.folders || [],
        maxUpload: Number(data.max_upload_bytes) || 0, loading: false, error: "" });
      onChange?.(pid, data.summary);
    } catch (exc) {
      cache.set(pid, { ...entry(pid), loading: false, error: exc.message || "" });
    }
    draw();
  }

  function total(pid) {
    const s = cache.get(pid)?.summary;
    return s ? s.total : null;
  }

  function render(el, pid) {
    target = { el, pid };
    draw();
    if (!cache.has(pid)) load(pid);
  }

  function draw() {
    if (!target || !target.el.isConnected) return;
    const { el, pid } = target;
    const data = entry(pid);
    const keep = el.contains(document.activeElement) ? document.activeElement : null;
    const keepRef = keep?.closest?.(".src-row")?.dataset.ref || null;
    const keepAction = keep?.dataset?.action || null;
    el.innerHTML = `
      <div class="src-main">
        <div class="src-actions">
          <button class="src-upload btn-new-chat" type="button" data-action="upload">${icon("upload", 16)}<span></span></button>
          <button class="src-link pdlg-btn" type="button" data-action="link">${icon("folder", 16)}<span></span></button>
          <input class="src-file" type="file" multiple hidden accept="${ACCEPT}" />
        </div>
        <p class="src-summary"></p>
        <ul class="src-list" role="list"></ul>
      </div>
      <aside class="src-help" aria-labelledby="srcHelpTitle">
        <h3 id="srcHelpTitle">${icon("book", 15)}<span></span></h3>
        <p></p>
      </aside>`;
    el.querySelector(".src-upload span").textContent = t("Upload files");
    el.querySelector(".src-link span").textContent = t("Link folder");
    el.querySelector(".src-help h3 span").textContent = t("What I read");
    el.querySelector(".src-help p").textContent = t("Text, Markdown, code, CSV, PDF with text, Excel (up to 5,000 rows). A PDF made of images only cannot be read: export it with text or upload an OCR version. A project chat searches only these sources.");
    const input = el.querySelector(".src-file");
    el.querySelector(".src-upload").addEventListener("click", () => { input.value = ""; input.click(); });
    input.addEventListener("change", () => upload(pid, [...input.files]));
    el.querySelector(".src-link").addEventListener("click", (e) => linkDialog(pid, e.currentTarget));

    const sum = el.querySelector(".src-summary");
    const list = el.querySelector(".src-list");
    if (data.loading && !data.summary) {
      list.setAttribute("aria-busy", "true");
      for (let i = 0; i < 3; i++) list.insertAdjacentHTML("beforeend", `<li class="ph-skel" aria-hidden="true"></li>`);
    } else if (data.error) {
      sum.textContent = `${t("Could not load the sources:")} ${data.error}`;
    } else {
      drawSummary(sum, data.summary);
      if (!data.sources.length) {
        const li = document.createElement("li");
        li.className = "ph-empty src-empty";
        li.innerHTML = `<span class="ph-empty-ico">${icon("file", 20)}</span><strong></strong><p></p>`;
        li.querySelector("strong").textContent = t("No sources yet");
        li.querySelector("p").textContent = t("Upload files or link a folder: the chats of this project answer from them, and only from them.");
        list.appendChild(li);
      }
      data.sources.forEach((s) => list.appendChild(row(pid, s)));
    }
    if (keepRef) {
      const r = el.querySelector(`.src-row[data-ref="${CSS.escape(keepRef)}"]`);
      (r?.querySelector(`[data-action="${keepAction}"]`) || r?.querySelector(".src-more"))?.focus({ preventScroll: true });
    } else if (keepAction) {
      el.querySelector(`.src-actions [data-action="${keepAction}"]`)?.focus({ preventScroll: true });
    }
  }

  function drawSummary(el, summary) {
    if (!summary || !summary.total) { el.hidden = true; return; }
    el.hidden = false;
    const label = {
      ready: (n) => t(`${n} ready`),
      partial: (n) => t(`${n} partly read`),
      unreadable: (n) => t(`${n} unreadable`),
      pending: (n) => t(`${n} reading`),
      missing: (n) => t(`${n} not found`),
    };
    const head = document.createElement("span");
    head.textContent = summary.total === 1 ? t("1 source") : t(`${summary.total} sources`);
    el.appendChild(head);
    STATE_ORDER.filter((s) => summary[s]).forEach((s) => {
      el.append(" · ");
      const b = document.createElement("strong");
      b.className = `src-st-${s}`;
      b.textContent = label[s](summary[s]);
      el.appendChild(b);
    });
  }

  function row(pid, s) {
    const li = document.createElement("li");
    li.className = `src-row src-${s.state}`;
    li.dataset.ref = s.source_ref;
    const st = stateText(s);
    const ico = s.state === "unreadable" ? "file-x" : s.state === "pending" ? "loader" : s.kind === "folder" ? "folder" : "file";
    li.innerHTML = `
      <span class="src-ico" aria-hidden="true">${icon(ico, 18)}</span>
      <div class="src-text">
        <span class="src-name" data-no-i18n></span>
        <span class="src-state"><span class="src-state-ico">${icon(st.ico, 13)}</span><strong></strong><span class="src-detail" data-no-i18n></span></span>
      </div>
      <button class="session-more src-more" type="button" aria-haspopup="menu" aria-expanded="false" data-action="more">${icon("more", 16)}</button>`;
    li.querySelector(".src-name").textContent = s.display_name;
    li.querySelector(".src-state strong").textContent = st.label;
    li.querySelector(".src-detail").textContent = st.detail;
    const more = li.querySelector(".src-more");
    more.setAttribute("aria-label", `${t("Source options")}: ${s.display_name}`);
    more.title = t("Source options");
    more.addEventListener("click", (e) => {
      e.stopPropagation();
      popupMenu(more, [
        { id: "rescan", ico: "refresh", label: t("Read again"), run: () => rescan(pid, s) },
        { divider: true },
        { id: "remove", ico: "trash", label: t("Remove"), danger: true, run: () => remove(pid, s) },
      ]);
    });
    if (s.state === "unreadable" && s.kind === "file") {
      const acts = document.createElement("div");
      acts.className = "src-row-actions";
      acts.innerHTML = `<button class="pdlg-btn" type="button" data-action="replace"></button><button class="pdlg-btn" type="button" data-action="remove"></button>
        <input type="file" hidden accept="${ACCEPT}" />`;
      const [rep, rem] = acts.querySelectorAll("button");
      rep.textContent = t("Replace");
      rep.setAttribute("aria-label", `${t("Replace")}: ${s.display_name}`);
      rem.textContent = t("Remove");
      rem.setAttribute("aria-label", `${t("Remove")}: ${s.display_name}`);
      const pick = acts.querySelector("input");
      rep.addEventListener("click", () => { pick.value = ""; pick.click(); });
      pick.addEventListener("change", async () => {
        if (!pick.files.length) return;
        const added = await upload(pid, [pick.files[0]], { quiet: true });
        if (!added.length) return; // the upload failed and said why: the old source stays, nothing was replaced
        // the same bytes give back this very source: nothing to remove then
        if (added.some((a) => a.source_ref !== s.source_ref)) await remove(pid, s, { quiet: true });
        announce(t("Source replaced"));
      });
      rem.addEventListener("click", () => remove(pid, s));
      li.querySelector(".src-text").appendChild(acts);
    }
    return li;
  }

  /** Upload `files` one request each (the server takes one file per request), after checking each one's size
   * here so a file that is too large is named at once and never sent. Gives back the sources added. */
  async function upload(pid, files, { quiet = false } = {}) {
    if (!files.length) return [];
    const data = entry(pid);
    const max = data.maxUpload || DEFAULT_MAX_UPLOAD;
    const mb = Math.floor(max / (1024 * 1024));
    const fits = [];
    files.forEach((f) => {
      if (f.size > max) toast(`${f.name}: ${t(`larger than ${mb} MB, not uploaded`)}`);
      else fits.push(f);
    });
    if (!fits.length) return [];
    // the files being sent show as Reading rows until the answer comes
    const temp = fits.map((f, i) => ({ source_ref: `tmp${i}`, display_name: f.name, kind: "file", state: "pending", detail: {} }));
    cache.set(pid, { ...data, sources: [...temp, ...data.sources] });
    draw();
    announce(fits.length === 1 ? t("Reading 1 file") : t(`Reading ${fits.length} files`));
    const added = [];
    for (const f of fits) {
      const form = new FormData();
      form.append("file", f, f.name);
      try {
        const res = await apiFetch(base(pid), { method: "POST", body: form });
        if (!res.ok) throw new Error(await errorMessage(res));
        const out = await res.json();
        (out.errors || []).forEach((e) => toast(`${e.name}: ${e.detail}`));
        added.push(...(out.sources || []));
      } catch (exc) {
        toast(`${t("Could not upload:")} ${f.name}: ${exc.message || ""}`);
      }
    }
    if (!quiet && added.length) {
      const bad = added.filter((s) => s.state === "unreadable").length;
      announce(added.length === 1 ? t("1 source added") : t(`${added.length} sources added`));
      if (bad) toast(bad === 1 ? t("1 file could not be read") : t(`${bad} files could not be read`));
    }
    await load(pid);
    return added;
  }

  async function rescan(pid, s) {
    try {
      const res = await apiFetch(`${base(pid)}/${encodeURIComponent(s.source_ref)}/rescan`, { method: "POST" });
      if (!res.ok) throw new Error(await errorMessage(res));
      const out = await res.json();
      announce(`${s.display_name}: ${stateText(out.source).label}`);
    } catch (exc) {
      toast(`${t("Could not read the source again:")} ${exc.message || ""}`);
    }
    await load(pid);
  }

  async function remove(pid, s, { quiet = false } = {}) {
    try {
      const res = await apiFetch(`${base(pid)}/${encodeURIComponent(s.source_ref)}`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) throw new Error(await errorMessage(res));
      if (!quiet) announce(`${t("Source removed")}: ${s.display_name}`);
    } catch (exc) {
      toast(`${t("Could not remove the source:")} ${exc.message || ""}`);
    }
    await load(pid);
    // the row is gone: the focus goes to the next row's menu, or to Upload files
    if (target?.el.isConnected && !target.el.contains(document.activeElement)) {
      (target.el.querySelector(".src-more") || target.el.querySelector(".src-upload"))?.focus({ preventScroll: true });
    }
  }

  async function link(pid, body) {
    try {
      const res = await apiFetch(base(pid), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await errorMessage(res));
      const out = await res.json();
      const s = (out.sources || [])[0];
      if (s) announce(`${t("Folder linked")}: ${s.display_name}`);
      await load(pid);
      return true;
    } catch (exc) {
      toast(`${t("Could not link the folder:")} ${exc.message || ""}`);
      return false;
    }
  }

  function linkDialog(pid, returnTo) {
    const folders = entry(pid).folders || [];
    let pathInput = null;
    openDialog({
      title: t("Link folder"),
      returnTo,
      className: "pdlg-link-folder",
      initial: () => document.querySelector(".pdlg-link-folder .src-folder-btn:not([disabled])") || pathInput,
      build: (body, { close }) => {
        body.innerHTML = `<p class="pdlg-sub"></p><ul class="src-folders" role="list"></ul>
          <label class="pdlg-label" for="srcFolderPath"></label>
          <input id="srcFolderPath" class="pdlg-input" type="text" autocomplete="off" spellcheck="false" />
          <p class="pdlg-hint"></p>`;
        body.querySelector(".pdlg-sub").textContent = folders.length
          ? t("Folders in the Knowledge base of this node:")
          : t("No folders in the Knowledge base of this node yet.");
        const ul = body.querySelector(".src-folders");
        folders.forEach((f) => {
          const li = document.createElement("li");
          li.innerHTML = `<button class="src-folder-btn" type="button">${icon("folder", 16)}<span class="src-folder-name" data-no-i18n></span><span class="src-folder-meta"></span></button>`;
          const b = li.querySelector("button");
          li.querySelector(".src-folder-name").textContent = f.name;
          li.querySelector(".src-folder-meta").textContent = f.linked ? t("Linked") : (f.files === 1 ? t("1 file") : t(`${num(f.files)} files`));
          b.disabled = Boolean(f.linked);
          b.addEventListener("click", async () => { if (await link(pid, { folder_root_id: f.root_id })) close(); });
          ul.appendChild(li);
        });
        if (!folders.length) ul.hidden = true;
        body.querySelector(".pdlg-label").textContent = t("Or a folder path on this node");
        pathInput = body.querySelector("#srcFolderPath");
        pathInput.placeholder = t("e.g. ~/Documents/Kitchen");
        body.querySelector(".pdlg-hint").textContent = t("It is indexed now and also joins the Knowledge base of this node. A path that does not start with / or a drive starts from your home folder. A whole disk, your home folder or the LocalMesh data folder is refused.");
      },
      actions: [
        { id: "cancel", label: t("Cancel") },
        { id: "index", label: t("Index and link"), kind: "primary", run: async () => {
          const path = pathInput.value.trim();
          if (!path) { pathInput.focus(); return false; }
          return link(pid, { path });
        } },
      ],
    });
  }

  return { load, render, total };
}
