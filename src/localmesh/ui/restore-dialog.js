// Restore (D9, #154 step 10): an export archive back into this node, a dry run first, always.
//
// * Opens from the Projects page (⋯ → "Restore from archive…") and from Settings → Data ("Restore…").
// * Three steps: File → Check → Restore (an ordered list, the current one aria-current="step").
//   1. File: a .zip from this device. It is uploaded to a staging folder and checked; nothing is written.
//   2. Check: the checks (format, SHA-256 of every file, no credentials), what will be added, what is already here
//      and identical (skipped), and each conflict with its choices as radio cards: Keep both (the default), Merge
//      (projects only), Skip. There is no "Replace". A refused archive says why. The decisions survive going back
//      to the File step with the same archive (WCAG 3.3.7). "Restore N items" is disabled when there is nothing to do.
//   3. Restore: a job (Activity shows its phases; Stop works until the commit), then the result.
// * Cancel or × on the first two steps removes the staging folder. Progress and the result go through the one
//   polite live region; the focus moves to the step's main control.
import { apiFetch, errorMessage } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";
import { formatBytes } from "/assets/library-media.js";

const POLL_MS = 700;
const PHASE_TEXT = {
  check: "Checking the archive",
  copy: "Copying the files",
  write: "Writing the chats",
  place: "Putting the files in place",
  index: "Reading the sources again",
};
/** What the dialog says when the server refuses an archive (its `code`); the server's text otherwise. */
const REFUSED = {
  newer_format: "The archive was made by a newer LocalMesh: update LocalMesh to restore it.",
  hash_mismatch: "A file does not match its SHA-256 fingerprint: the archive was changed or damaged.",
  credentials: "The archive holds a credential file (a token or key file), so it is refused.",
  unsafe_path: "The archive has an unsafe path or a link, so it is refused.",
  too_large: "The archive is too large or compressed too much (a zip bomb?).",
  not_zip: "This file is not a .zip archive.",
  bad_format: "This file is not a LocalMesh export, or it is damaged.",
  bad_layout: "The archive holds files a LocalMesh export never has.",
  bad_data: "The archive's data cannot be read: it is damaged.",
  no_space: "Not enough free disk space on this node to check the archive.",
  gone: "This check is no longer on this node (over 24 hours old): choose the file again.",
};

function num(n) {
  return Number(n || 0).toLocaleString(currentLang() || undefined);
}

function plural(n, one, many) {
  return n === 1 ? t(one) : t(`${num(n)} ${many}`);
}

/** "2 projects · 4 chats · 1 source · 2 media · 3 items" for counts from the report (adds or same). */
export function countsText(c = {}) {
  const parts = [];
  if (c.projects) parts.push(plural(c.projects, "1 project", "projects"));
  if (c.sessions) parts.push(plural(c.sessions, "1 chat", "chats"));
  if (c.sources) parts.push(plural(c.sources, "1 source", "sources"));
  if (c.media) parts.push(plural(c.media, "1 media item", "media items"));
  if (c.items) parts.push(plural(c.items, "1 result", "results"));
  if (c.memory) parts.push(plural(c.memory, "1 memory item", "memory items"));
  if (c.attachments) parts.push(plural(c.attachments, "1 attachment", "attachments"));
  return parts.join(" · ");
}

/** The elements the chosen decisions restore: the report's total plus each conflict's change. */
export function restoreTotal(report, decisions) {
  return (report.conflicts || []).reduce((sum, c) => sum + (c.delta?.[decisions[c.id] || c.default] || 0), report.total || 0);
}

function conflictText(c) {
  const name = c.name || c.existing || "";
  if (c.kind === "project") return t(`The project «${name}» already exists, with different content`);
  if (c.kind === "session") return t(`The chat «${name}» already exists, with different messages`);
  if (c.kind === "media") return t(`The library item «${name}» already exists, with different files`);
  return t(`The memory item «${name}» already exists, with different text`);
}

function choiceText(c, choice, suffix) {
  const what = { project: "project", session: "chat", media: "library item", memory: "memory item" }[c.kind] || "item";
  if (choice === "copy") {
    return [t("Keep both"), c.kind === "project" ? t(`Import as «${c.name}${suffix}»`) : t("Import it as a copy with a new id")];
  }
  if (choice === "merge") return [t("Merge"), t("Add only the chats and files that are missing")];
  return [t("Skip"), t(`Do not import this ${what}`)];
}

/**
 * Open the restore dialog. `openDialog` comes from projects.js; `onDone()` runs after a restore wrote something
 * (the lists refresh).
 */
export function openRestoreDialog({ returnTo = null, openDialog, toast = () => {}, onDone = () => {} }) {
  const suffix = ` (${t("restored")})`;
  let step = 1;
  let report = null;
  let lastFile = null;
  const decisions = {}; // conflict id -> choice: kept when the same archive is checked again
  let jobId = null;
  let job = null;
  let pollTimer = 0;
  let closed = false;
  let body = null;

  const dlg = openDialog({
    title: t("Restore from archive"),
    returnTo,
    className: "pdlg-export pdlg-restore",
    build: (b) => { body = b; },
    actions: [],
  });
  const foot = dlg.el.querySelector(".pdlg-foot");
  const title = dlg.el.querySelector(".pdlg-head .pdlg-title");
  const headText = document.createElement("div");
  headText.className = "exp-head-text";
  const sub = document.createElement("p");
  sub.className = "pdlg-sub exp-sub";
  sub.textContent = t("A dry run before anything is written");
  const headIco = document.createElement("span");
  headIco.className = "rst-head-ico";
  headIco.setAttribute("aria-hidden", "true");
  headIco.innerHTML = icon("upload", 20);
  title.before(headIco, headText);
  headText.append(title, sub);

  // leaving before the restore starts: the staging folder goes (a running restore goes on: Activity shows it)
  const discard = () => {
    if (report && step < 3) {
      apiFetch(`/api/restore/inspect/${encodeURIComponent(report.inspect_id)}`, { method: "DELETE" }).catch(() => {});
    }
  };
  const stopPolling = () => { if (closed) return; closed = true; clearTimeout(pollTimer); discard(); };
  const obs = new MutationObserver(() => { if (!dlg.el.isConnected) { stopPolling(); obs.disconnect(); } });
  obs.observe(document.body, { childList: true });

  function esc(s) {
    const d = document.createElement("span");
    d.textContent = s;
    return d.innerHTML;
  }

  function button(label, kind, run, action) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = kind ? `pdlg-btn ${kind}` : "pdlg-btn";
    b.innerHTML = label;
    if (action) b.dataset.action = action;
    b.addEventListener("click", run);
    return b;
  }

  function setFoot(buttons) {
    foot.innerHTML = "";
    buttons.forEach((b) => foot.appendChild(b));
  }

  /** The step list; "File" is a button on the Check step (back, with the decisions kept). */
  function steps() {
    const ol = document.createElement("ol");
    ol.className = "rst-steps";
    ol.setAttribute("aria-label", t("Steps"));
    [["File", 1], ["Check", 2], ["Restore", 3]].forEach(([label, n]) => {
      const li = document.createElement("li");
      li.className = `rst-step${n < step ? " done" : ""}${n === step ? " current" : ""}`;
      if (n === step) li.setAttribute("aria-current", "step");
      const mark = n < step ? icon("check", 12) : String(n);
      if (n === 1 && step === 2) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "rst-step-back";
        b.innerHTML = `<span class="rst-num" aria-hidden="true">${mark}</span><span></span>`;
        b.querySelector("span:last-child").textContent = t(label);
        b.setAttribute("aria-label", t("Back to File: choose another archive"));
        b.addEventListener("click", () => drawFile());
        li.appendChild(b);
      } else {
        li.innerHTML = `<span class="rst-num" aria-hidden="true">${mark}</span><span></span>`;
        li.querySelector("span:last-child").textContent = t(label);
      }
      ol.appendChild(li);
    });
    return ol;
  }

  function drawFile(error = "") {
    step = 1;
    body.innerHTML = "";
    body.appendChild(steps());
    const box = document.createElement("div");
    box.className = "rst-file";
    box.innerHTML = `<p class="pdlg-sub"></p>
      <input type="file" id="rstFile" class="sr-only" accept=".zip,application/zip" tabindex="-1" aria-hidden="true" />
      <button type="button" class="pdlg-btn primary rst-pick" data-action="pick">${icon("file", 16)}<span></span></button>
      <p class="exp-note exp-never">${icon("lock", 16)}<span></span></p>`;
    box.querySelector(".pdlg-sub").textContent = t("A LocalMesh export (.zip). It is checked first: nothing is written until you confirm, and a restore never replaces what you have.");
    box.querySelector(".rst-pick span").textContent = t("Choose an archive…");
    box.querySelector(".exp-never span").textContent = t("Tokens, keys and other credential files are never restored: an archive that holds one is refused.");
    const input = box.querySelector("input");
    input.addEventListener("change", () => { if (input.files?.[0]) upload(input.files[0]); });
    const pick = box.querySelector(".rst-pick");
    pick.addEventListener("click", () => input.click());
    body.appendChild(box);
    if (error) {
      const err = document.createElement("p");
      err.className = "pdlg-error";
      err.setAttribute("role", "alert");
      err.textContent = error;
      body.appendChild(err);
    }
    setFoot([button(esc(t("Cancel")), "", () => dlg.close(), "cancel")]);
    requestAnimationFrame(() => pick.focus());
  }

  function drawChecking(file) {
    body.innerHTML = "";
    body.appendChild(steps());
    const p = document.createElement("div");
    p.className = "exp-progress";
    p.setAttribute("aria-busy", "true");
    p.innerHTML = `<span class="exp-spin" aria-hidden="true">${icon("loader", 18)}</span><div><strong></strong><p class="pdlg-sub" data-no-i18n></p></div>`;
    p.querySelector("strong").textContent = t("Uploading and checking the archive");
    p.querySelector(".pdlg-sub").textContent = `${file.name} · ${formatBytes(file.size)}`;
    body.appendChild(p);
    setFoot([button(esc(t("Cancel")), "", () => dlg.close(), "cancel")]);
    announce(t("Uploading and checking the archive"));
  }

  async function upload(file) {
    if (report) discard(); // another archive: the earlier check is not needed any more
    const sameFile = lastFile && lastFile.name === file.name && lastFile.size === file.size;
    if (!sameFile) Object.keys(decisions).forEach((k) => delete decisions[k]);
    lastFile = file;
    report = null;
    step = 2;
    drawChecking(file);
    try {
      const res = await apiFetch(`/api/restore/inspect?name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: file,
      });
      if (!res.ok) {
        let code = "";
        let text = "";
        try {
          const data = await res.clone().json();
          code = data.code || "";
        } catch (_) {}
        text = await errorMessage(res);
        if (closed) return;
        drawRefused(REFUSED[code] ? t(REFUSED[code]) : text);
        return;
      }
      report = await res.json();
      if (closed) { discard(); return; }
      drawReport();
    } catch (exc) {
      if (!closed) drawRefused(`${t("Could not check the archive:")} ${exc.message || ""}`);
    }
  }

  function drawRefused(text) {
    step = 2;
    body.innerHTML = "";
    body.appendChild(steps());
    const box = document.createElement("div");
    box.className = "exp-note rst-refused";
    box.setAttribute("role", "alert");
    box.innerHTML = `${icon("alert", 16)}<div><strong></strong><p></p></div>`;
    box.querySelector("strong").textContent = t("The archive is refused. Nothing was written.");
    box.querySelector("p").textContent = text;
    box.querySelector("p").setAttribute("data-no-i18n", "");
    body.appendChild(box);
    setFoot([
      button(esc(t("Close")), "", () => dlg.close(), "close"),
      button(esc(t("Choose another file")), "primary", () => drawFile(), "again"),
    ]);
    foot.querySelector('[data-action="again"]').focus();
    announce(`${t("The archive is refused. Nothing was written.")} ${text}`);
  }

  function checkRow(text) {
    const li = document.createElement("li");
    li.innerHTML = `${icon("check", 14)}<span></span>`;
    li.querySelector("span").textContent = text;
    li.querySelector("span").setAttribute("data-no-i18n", "");
    return li;
  }

  function drawReport() {
    step = 2;
    const r = report;
    const a = r.archive || {};
    body.innerHTML = "";
    body.appendChild(steps());
    const meta = document.createElement("p");
    meta.className = "rst-meta";
    meta.innerHTML = `${icon("archive", 16)}<span data-no-i18n></span>`;
    meta.querySelector("span").textContent = [a.name, formatBytes(a.bytes), a.app_version ? `${t("from LocalMesh")} ${a.app_version}` : ""].filter(Boolean).join(" · ");
    body.appendChild(meta);
    const checks = document.createElement("ul");
    checks.className = "rst-checks";
    checks.setAttribute("aria-label", t("Checks"));
    checks.appendChild(checkRow(t(`Compatible format (archive v${a.format_version || 1})`)));
    checks.appendChild(checkRow(a.files === 1 ? t("1 file, its SHA-256 fingerprint matches") : t(`${num(a.files)} files, every SHA-256 fingerprint matches`)));
    checks.appendChild(checkRow(t("No credentials in the archive")));
    body.appendChild(checks);

    const baseAdds = r.base?.adds || r.adds || {};
    const adds = countsText(baseAdds);
    const add = document.createElement("section");
    add.className = "rst-card";
    add.setAttribute("aria-labelledby", "rstAddTitle");
    add.innerHTML = `<h3 id="rstAddTitle">${icon("plus", 16)}<span></span></h3><p data-no-i18n></p>`;
    add.querySelector("h3 span").textContent = t("To add");
    add.querySelector("p").textContent = adds
      ? `${adds}.${baseAdds.sources ? ` ${t("The sources are read again after the restore.")}` : ""}`
      : (r.conflicts || []).length ? t("Nothing new outside the choices below.") : t("Nothing new: everything in the archive is already here.");
    body.appendChild(add);

    (r.conflicts || []).forEach((c, i) => {
      const fs = document.createElement("fieldset");
      fs.className = "rst-conflict";
      fs.innerHTML = `<legend>${icon("alert", 16)}<span data-no-i18n></span></legend><div class="pdlg-choices"></div>`;
      fs.querySelector("legend span").textContent = conflictText(c);
      const box = fs.querySelector(".pdlg-choices");
      c.choices.forEach((ch) => {
        const [label, detail] = choiceText(c, ch, suffix);
        const lab = document.createElement("label");
        lab.className = "pdlg-choice";
        lab.innerHTML = `<input type="radio" name="rstC${i}" /><span><strong></strong><small data-no-i18n></small></span>`;
        const input = lab.querySelector("input");
        input.value = ch;
        input.checked = (decisions[c.id] || c.default) === ch;
        input.dataset.conflict = c.id;
        lab.querySelector("strong").textContent = label;
        lab.querySelector("small").textContent = detail;
        input.addEventListener("change", () => {
          if (!input.checked) return;
          decisions[c.id] = ch;
          updateTotal();
        });
        box.appendChild(lab);
      });
      const note = document.createElement("p");
      note.className = "rst-noreplace";
      note.textContent = t("There is no «Replace»: a restore never deletes what you have.");
      fs.appendChild(note);
      body.appendChild(fs);
    });

    const same = countsText({ ...r.same, attachments: 0 });
    if (same) {
      const p = document.createElement("p");
      p.className = "rst-same";
      p.innerHTML = `${icon("check", 14)}<span data-no-i18n></span>`;
      p.querySelector("span").textContent = `${t("Already here and identical, skipped:")} ${same}`;
      body.appendChild(p);
    }
    (r.notes || []).forEach((n) => {
      const text = {
        missing_files: n.count === 1 ? t("1 file was missing when the archive was made.") : t(`${num(n.count)} files were missing when the archive was made.`),
        folders: t("Linked folders come back by name only: link them again on this node."),
        memory_unavailable: t("The personal memory in the archive is not restored: this node has no personal memory."),
        library_full: n.count === 1
          ? t("1 library item is not restored: the library is full (nothing you have is removed to make room).")
          : t(`${num(n.count)} library items are not restored: the library is full (nothing you have is removed to make room).`),
        bad_sessions: n.count === 1
          ? t("1 chat is not restored: its id cannot be used on this node.")
          : t(`${num(n.count)} chats are not restored: their ids cannot be used on this node.`),
      }[n.id];
      if (!text) return;
      const p = document.createElement("p");
      p.className = "rst-same rst-note";
      p.innerHTML = `${icon("alert", 14)}<span data-no-i18n></span>`;
      p.querySelector("span").textContent = text;
      body.appendChild(p);
    });
    const dry = document.createElement("p");
    dry.className = "exp-note rst-dry";
    dry.innerHTML = `${icon("lock", 16)}<span></span>`;
    dry.querySelector("span").textContent = t("This is a dry run: nothing has been written yet.");
    body.appendChild(dry);
    const err = document.createElement("p");
    err.className = "pdlg-error";
    err.setAttribute("role", "alert");
    err.hidden = true;
    body.appendChild(err);
    setFoot([
      button(esc(t("Cancel")), "", () => dlg.close(), "cancel"),
      button("", "primary", start, "restore"),
    ]);
    updateTotal();
    const go = foot.querySelector('[data-action="restore"]');
    (go.disabled ? foot.querySelector('[data-action="cancel"]') : go).focus();
    const total = restoreTotal(r, decisions);
    announce(total ? t(`Check passed: ${num(total)} items can be restored`) : t("Everything in the archive is already here."));
  }

  function updateTotal() {
    const go = foot.querySelector('[data-action="restore"]');
    if (!go || !report) return;
    const n = restoreTotal(report, decisions);
    go.disabled = n <= 0;
    go.textContent = n <= 0 ? t("Nothing to restore") : n === 1 ? t("Restore 1 item") : t(`Restore ${num(n)} items`);
  }

  async function start() {
    const go = foot.querySelector('[data-action="restore"]');
    if (go) go.disabled = true;
    try {
      const res = await apiFetch("/api/restore/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ inspect_id: report.inspect_id, decisions, suffix }),
      });
      if (!res.ok) throw new Error(await errorMessage(res));
      const data = await res.json();
      jobId = data.job_id;
      job = data.job;
      step = 3;
      drawProgress();
      poll();
    } catch (exc) {
      if (go) go.disabled = false;
      const err = body.querySelector(".pdlg-error");
      if (err) {
        err.textContent = `${t("Could not start the restore:")} ${exc.message || ""}`;
        err.hidden = false;
      }
    }
  }

  function drawProgress() {
    const phase = job?.phase ? t(PHASE_TEXT[job.phase] || job.phase) : t("Starting the restore");
    let box = body.querySelector(".exp-progress");
    if (!box) {
      body.innerHTML = "";
      body.appendChild(steps());
      box = document.createElement("div");
      box.className = "exp-progress";
      box.innerHTML = `<span class="exp-spin" aria-hidden="true">${icon("loader", 18)}</span><div><strong></strong><p class="pdlg-sub"></p></div>`;
      box.querySelector(".pdlg-sub").textContent = t("You can close this window: Activity shows the restore.");
      body.appendChild(box);
      setFoot([button(esc(t("Stop")), "", stop, "stop")]);
      foot.querySelector('[data-action="stop"]').focus();
    }
    const strong = box.querySelector("strong");
    if (strong.textContent !== phase) {
      strong.textContent = phase;
      announce(phase);
    }
  }

  function drawDone() {
    const res = job.result || {};
    body.innerHTML = "";
    step = 4;
    const done = document.createElement("div");
    done.className = "exp-done";
    done.innerHTML = `<p class="exp-done-title">${icon("check", 18)}<strong></strong></p><p class="pdlg-sub" data-no-i18n></p>`;
    const head = res.total === 1 ? t("Restored: 1 item") : t(`Restored: ${num(res.total || 0)} items`);
    done.querySelector("strong").textContent = head;
    done.querySelector(".pdlg-sub").textContent = countsText(res.adds) || t("Nothing new was needed.");
    body.appendChild(done);
    setFoot([button(esc(t("Close")), "primary", () => dlg.close(), "close")]);
    foot.querySelector('[data-action="close"]').focus();
    announce(head);
    toast(head);
    window.dispatchEvent(new Event("lm:sessions-changed")); // the chat list shows the restored chats
    try { onDone(res); } catch (_) {}
  }

  function drawFailed(text) {
    step = 2; // the check is still on the node: back to it, with the decisions kept
    body.innerHTML = "";
    body.appendChild(steps());
    const p = document.createElement("p");
    p.className = "pdlg-error";
    p.setAttribute("role", "alert");
    p.textContent = text;
    body.appendChild(p);
    setFoot([
      button(esc(t("Close")), "", () => dlg.close(), "close"),
      button(esc(t("Back to the check")), "primary", () => drawReport(), "again"),
    ]);
    foot.querySelector('[data-action="again"]').focus();
    announce(text);
  }

  async function poll() {
    if (closed || !jobId) return;
    try {
      const res = await apiFetch(`/api/restore/job/${encodeURIComponent(jobId)}`);
      if (res.ok) job = await res.json();
    } catch (_) {}
    if (closed) return;
    if (job?.status === "completed") { drawDone(); return; }
    if (job?.status === "failed") {
      const why = REFUSED[job.error_code] ? t(REFUSED[job.error_code]) : job.error || "";
      drawFailed(`${t("The restore failed: nothing was changed.")} ${why}`);
      return;
    }
    if (job?.status === "cancelled") { drawFailed(t("The restore was stopped: nothing was changed.")); return; }
    drawProgress();
    pollTimer = setTimeout(poll, POLL_MS);
  }

  async function stop() {
    try {
      await apiFetch(`/api/restore/job/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    } catch (_) {}
  }

  drawFile();
  return dlg;
}
