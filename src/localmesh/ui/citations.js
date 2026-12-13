// Citations and Context used (#153, 0.10.0 step 7; docs/design/0.10.0.md, "Chat in a project, with citations").
//
// * The server numbers the excerpts it gives the model; an answer's `[n]` becomes a 24x24 button only when n is one of
//   them. Anything else stays text, so a model cannot invent a source. Code blocks and links are never touched.
// * Under the answer, a row of source chips lists every excerpt given, cited or not.
// * The excerpt viewer and the Context used panel: a bottom sheet below 1024 px (role=dialog, focus on ×, Esc or a
//   swipe down closes it, the focus goes back to its opener), a 440 px side panel in the Canvas slot on desktop.
//   Both read what was saved with the answer (GET /api/sessions/{sid}/messages/{mid}/context), never a fresh search.
// * The three retrieval outcomes (no_results, unreachable, unreadable) are notices of their own above the answer.
import { apiFetch, errorMessage } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce, isDesktop, onLayoutChange, trapFocus } from "/assets/layout.js";

// a [n] on its own: not inside a word ("matrix[1]"), not a markdown link "[1](...)"
const CITE_RE = /(?<![\w\]])\[(\d{1,3})\](?!\()/g;
// where a [n] is never turned into a button: code, links, controls, thinking, Canvas cards
const SKIP = "pre, code, kbd, a, button, .think-body, .code-wrap, .artifact-card, .md-table-wrap thead";

/** "docs/preventivo.pdf p. 2" -> { name, page }, "conti.xlsx · Cucina" -> { name, sheet } (KnowledgeContext.label). */
export function parseLabel(label) {
  const s = String(label || "");
  let m = s.match(/^(.*) p\. (\d+)$/);
  if (m) return { name: m[1], page: Number(m[2]), sheet: null };
  m = s.match(/^(.*) · (.+)$/);
  if (m) return { name: m[1], page: null, sheet: m[2] };
  return { name: s, page: null, sheet: null };
}

/** The accessible name of a citation: "Fonte 1: preventivo.pdf, pagina 2". */
function spokenSource(n, label) {
  const { name, page, sheet } = parseLabel(label);
  const where = page ? `, ${t(`page ${page}`)}` : sheet ? `, ${t(`sheet ${sheet}`)}` : "";
  return `${t(`Source ${n}`)}: ${name}${where}`;
}

// why a source could not be read (project_sources.UNREADABLE_REASONS), as the server says it
const REASONS = {
  "a scanned PDF with no text": () => t("a scanned PDF with no text"),
  "an encrypted file": () => t("an encrypted file"),
  "the file has no text": () => t("the file has no text"),
  "the file is too large": () => t("the file is too large"),
  "a file type that is not read": () => t("a file type that is not read"),
  "the file could not be parsed": () => t("the file could not be parsed"),
  "it could not be read": () => t("it could not be read"),
};
const UNREACHABLE = {
  index_locked: () => t("The index is busy with another operation."),
  index_error: () => t("The index could not be read."),
  peer_offline: () => t("The node that holds them does not answer."),
  kb_unavailable: () => t("The knowledge base is not available on this node."),
};

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

/**
 * Turn `[n]` into citation buttons inside a rendered answer, only for the numbers in `cites`. Text nodes are split
 * with DOM calls (no innerHTML), so the answer's text cannot inject markup. Returns how many buttons were made.
 */
export function linkCitations(root, cites, onOpen) {
  const byN = new Map(cites.map((c) => [Number(c.n), c]));
  if (!root || !byN.size) return 0;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(n) {
      const p = n.parentElement;
      if (!p || p.closest(SKIP)) return NodeFilter.FILTER_REJECT;
      CITE_RE.lastIndex = 0;
      return CITE_RE.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
    },
  });
  const nodes = [];
  for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n);
  let made = 0;
  for (const node of nodes) {
    const text = node.nodeValue;
    const frag = document.createDocumentFragment();
    let last = 0;
    let linked = false;
    CITE_RE.lastIndex = 0;
    for (let m = CITE_RE.exec(text); m; m = CITE_RE.exec(text)) {
      const c = byN.get(Number(m[1]));
      if (!c) continue; // a number that was never given stays text
      if (m.index > last) frag.appendChild(document.createTextNode(text.slice(last, m.index)));
      const b = el("button", "cite-num", String(c.n));
      b.type = "button";
      b.dataset.n = String(c.n);
      b.setAttribute("aria-label", spokenSource(c.n, c.label));
      b.addEventListener("click", () => onOpen(c.n, b));
      frag.appendChild(b);
      last = m.index + m[0].length;
      linked = true;
      made += 1;
    }
    if (!linked) continue;
    if (last < text.length) frag.appendChild(document.createTextNode(text.slice(last)));
    node.replaceWith(frag);
  }
  return made;
}

/** The time an answer was given, for "Answer of 14:12" (the card's data-ts, else now). */
function answerTime(botEl) {
  const ts = Number(botEl?.dataset.ts || 0);
  const d = ts ? new Date(ts * 1000) : new Date();
  try {
    return d.toLocaleTimeString(currentLang() === "it" ? "it-IT" : undefined, { hour: "2-digit", minute: "2-digit" });
  } catch (_) {
    return d.toTimeString().slice(0, 5);
  }
}

const fmtInt = (n) => {
  try { return Number(n).toLocaleString(currentLang() === "it" ? "it-IT" : "en-US"); } catch (_) { return String(n); }
};

/**
 * appShell: the page's grid; getProjectId(): the open chat's project; openSources(pid): the project's Sources tab;
 * closeCanvas(): the Canvas shares the slot, so it closes when the panel opens.
 */
export function initCitations({ appShell, getProjectId, openSources, closeCanvas }) {
  const entries = new WeakMap(); // message card -> { sid, messageId, context, botEl, saved }
  const saved = new Map(); // `${sid}:${mid}` -> Promise of the saved context (read once per answer)

  // ---- the panel (one, for the excerpt and for Context used) ----
  const pane = el("section", "cite-pane");
  pane.id = "citePane";
  pane.hidden = true;
  pane.tabIndex = -1;
  const grab = el("div", "cite-grab");
  grab.setAttribute("aria-hidden", "true");
  const head = el("div", "cite-head");
  const headIco = el("span", "cite-head-ico");
  const headText = el("div", "cite-head-text");
  const title = el("strong", "cite-title");
  title.id = "citeTitle";
  title.setAttribute("data-no-i18n", "");
  const sub = el("span", "cite-sub");
  sub.setAttribute("data-no-i18n", "");
  headText.append(title, sub);
  const closeBtn = el("button", "btn-ghost btn-icon cite-close");
  closeBtn.type = "button";
  closeBtn.innerHTML = icon("x", 16);
  closeBtn.setAttribute("aria-label", t("Close"));
  closeBtn.title = t("Close");
  head.append(headIco, headText, closeBtn);
  const body = el("div", "cite-body");
  body.setAttribute("data-no-i18n", "");
  pane.append(grab, head, body);
  pane.setAttribute("aria-labelledby", "citeTitle");
  appShell.appendChild(pane);

  let opener = null; // the control that opened the panel: the focus goes back to it
  let release = null; // the focus trap of the sheet
  let current = null; // { mode: "excerpt" | "context", entry, n }

  const isOpen = () => !pane.hidden;

  function close({ restore = true } = {}) {
    if (!isOpen()) return;
    pane.hidden = true;
    appShell.classList.remove("cite-open");
    const back = opener;
    opener = null;
    current = null;
    if (release) {
      release(restore);
      release = null;
    } else if (restore && back && back.isConnected && back.getClientRects().length) {
      const active = document.activeElement;
      if (!active || active === document.body || pane.contains(active)) back.focus({ preventScroll: true });
    }
  }

  function show(newOpener) {
    if (appShell.classList.contains("canvas-open")) closeCanvas();
    if (newOpener && !pane.contains(newOpener)) opener = newOpener;
    const sheet = !isDesktop();
    pane.setAttribute("role", sheet ? "dialog" : "region");
    if (sheet) pane.setAttribute("aria-modal", "true");
    else pane.removeAttribute("aria-modal");
    pane.hidden = false;
    appShell.classList.add("cite-open");
    if (sheet) {
      if (release) release(false);
      release = trapFocus(pane, { initial: () => closeBtn, returnTo: opener });
    } else if (!pane.contains(document.activeElement)) {
      setTimeout(() => closeBtn.focus({ preventScroll: true }), 0);
    }
  }

  closeBtn.addEventListener("click", () => close());
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !isOpen() || e.defaultPrevented) return;
    // a sheet is modal; the desktop panel closes when the focus is in it
    if (!isDesktop() || pane.contains(document.activeElement)) {
      e.preventDefault();
      close();
    }
  });
  // swipe the sheet down by its grab bar or header to close it
  let startY = null;
  pane.addEventListener("touchstart", (e) => {
    const zone = e.target.closest?.(".cite-grab, .cite-head");
    startY = !isDesktop() && zone && e.touches.length === 1 ? e.touches[0].clientY : null;
  }, { passive: true });
  pane.addEventListener("touchend", (e) => {
    if (startY === null) return;
    const dy = (e.changedTouches[0]?.clientY ?? startY) - startY;
    startY = null;
    if (dy > 80) close();
  }, { passive: true });
  // crossing 1024 px changes what the panel is (sheet or side panel): it closes, the focus goes back
  onLayoutChange(() => close());
  // the Canvas takes the slot back
  new MutationObserver(() => {
    if (isOpen() && appShell.classList.contains("canvas-open")) close({ restore: false });
  }).observe(appShell, { attributes: true, attributeFilter: ["class"] });

  // ---- the saved context of an answer ----
  function loadSaved(entry) {
    const key = `${entry.sid}:${entry.messageId}`;
    const hit = saved.get(key);
    // the saved excerpts never change, but whether the file changed since does: read again after a short while
    if (hit && Date.now() - hit.at > 15000) saved.delete(key);
    if (!saved.has(key)) {
      const p = apiFetch(`/api/sessions/${encodeURIComponent(entry.sid)}/messages/${encodeURIComponent(entry.messageId)}/context`)
        .then(async (r) => {
          if (!r.ok) throw new Error(await errorMessage(r));
          return r.json();
        });
      p.catch(() => saved.delete(key)); // a failure is tried again next time
      saved.set(key, { p, at: Date.now() });
    }
    return saved.get(key).p;
  }

  function setHead(kind, titleText, subText) {
    headIco.innerHTML = icon(kind === "context" ? "layers" : "file", 18);
    title.textContent = titleText;
    sub.textContent = subText || "";
  }

  function loading() {
    body.replaceChildren(el("p", "cite-note", t("Loading…")));
  }

  function failed(msg) {
    const p = el("p", "cite-note cite-err", t("Could not load the saved context."));
    if (msg) p.title = msg;
    body.replaceChildren(p);
  }

  // ---- the excerpt viewer ----
  async function openExcerpt(entry, n, from) {
    const cites = entry.context?.citations || [];
    const c = cites.find((x) => Number(x.n) === Number(n));
    if (!c) return;
    current = { mode: "excerpt", entry, n: Number(n) };
    const { name, page, sheet } = parseLabel(c.label);
    setHead("excerpt", name, page ? t(`Page ${page} · excerpt used`) : sheet ? t(`Sheet ${sheet} · excerpt used`) : t("Excerpt used"));
    pane.setAttribute("aria-label", t("Source excerpt"));
    pane.removeAttribute("aria-labelledby");
    loading();
    show(from);
    let data;
    try {
      data = await loadSaved(entry);
    } catch (exc) {
      if (current?.entry === entry && current.n === Number(n)) failed(exc.message);
      return;
    }
    if (!(current?.mode === "excerpt" && current.entry === entry && current.n === Number(n))) return;
    renderExcerpt(entry, Number(n), data);
  }

  function renderExcerpt(entry, n, data) {
    const cites = entry.context?.citations || [];
    const idx = cites.findIndex((x) => Number(x.n) === n);
    const row = (data.rows || []).find((r) => r.kind === "kb" && Number(r.cite_n) === n) || null;
    const cited = !!entry.botEl.querySelector(`.answer .cite-num[data-n="${n}"]`);
    const frag = document.createDocumentFragment();

    const nav = el("div", "cite-nav");
    const prev = el("button", "btn-ghost btn-icon cite-step");
    prev.type = "button";
    prev.innerHTML = icon("chevron-left", 16);
    prev.setAttribute("aria-label", t("Previous source"));
    prev.disabled = idx <= 0;
    const next = el("button", "btn-ghost btn-icon cite-step");
    next.type = "button";
    next.innerHTML = icon("chevron-right", 16);
    next.setAttribute("aria-label", t("Next source"));
    next.disabled = idx < 0 || idx >= cites.length - 1;
    const pos = el("p", "cite-pos");
    const strong = el("strong", "", t(`Source ${idx + 1} of ${cites.length}`));
    pos.append(strong, document.createTextNode(` · ${cited ? t("cited in the answer") : t("not cited in the answer")}`));
    announce(pos.textContent); // the one polite live region (design: Accessibility)
    prev.addEventListener("click", () => { if (idx > 0) stepTo(entry, cites[idx - 1].n, prev); });
    next.addEventListener("click", () => { if (idx < cites.length - 1) stepTo(entry, cites[idx + 1].n, next); });
    nav.append(prev, pos, next);
    frag.appendChild(nav);

    const box = el("div", "cite-excerpt");
    if (row && row.excerpt) {
      // the parser's page/sheet markers are not part of the text people read
      const text = String(row.excerpt).replace(/^--- (Page \d+|Sheet: .{1,120}?) ---\s*$/gm, "").trim();
      const mark = el("mark", "", text);
      box.appendChild(mark);
    } else {
      box.appendChild(el("p", "cite-note", t("The saved excerpt is not available.")));
    }
    frag.appendChild(box);

    const state = row?.current || "unknown";
    const faith = el("p", `cite-faith cite-faith-${state}`);
    const faithIco = { unchanged: "check", changed: "alert", removed: "file-x", unknown: "info" }[state] || "info";
    const faithText = {
      unchanged: () => t("The file has not changed since the answer read it."),
      changed: () => t("The file changed after this answer: the excerpt shows the version read then."),
      removed: () => t("File removed; the saved excerpt remains."),
    }[state];
    faith.innerHTML = icon(faithIco, 15);
    faith.appendChild(el("span", "", faithText ? faithText() : t("Could not check whether the file changed.")));
    frag.appendChild(faith);

    if (row && Number.isInteger(row.chunk_index)) {
      const where = el("p", "cite-where");
      where.innerHTML = icon("info", 15);
      const parts = [t(`Passage ${row.chunk_index + 1} of the file`)];
      const { page, sheet } = parseLabel(row.label);
      if (page) parts.push(t(`page ${page}`));
      else if (sheet) parts.push(t(`sheet ${sheet}`));
      where.appendChild(el("span", "", parts.join(" · ")));
      frag.appendChild(where);
    }
    body.replaceChildren(frag);
    body.scrollTop = 0;
  }

  function stepTo(entry, n, from) {
    const c = (entry.context?.citations || []).find((x) => Number(x.n) === Number(n));
    if (!c) return;
    const { name, page, sheet } = parseLabel(c.label);
    setHead("excerpt", name, page ? t(`Page ${page} · excerpt used`) : sheet ? t(`Sheet ${sheet} · excerpt used`) : t("Excerpt used"));
    current = { mode: "excerpt", entry, n: Number(n) };
    loadSaved(entry).then((data) => {
      if (current?.entry !== entry || current.n !== Number(n)) return;
      renderExcerpt(entry, Number(n), data);
      // keep the focus on the arrow used (it is drawn again), or on the other one at the end of the list
      const steps = body.querySelectorAll(".cite-step");
      const again = from.getAttribute("aria-label") === t("Previous source") ? steps[0] : steps[1];
      (again && !again.disabled ? again : [...steps].find((s) => !s.disabled) || closeBtn).focus({ preventScroll: true });
    }, (exc) => failed(exc.message));
  }

  // ---- Context used ----
  async function openContext(entry, from) {
    current = { mode: "context", entry };
    setHead("context", t("Context used"), t(`Answer of ${answerTime(entry.botEl)}`));
    pane.setAttribute("aria-labelledby", "citeTitle");
    pane.removeAttribute("aria-label");
    loading();
    show(from);
    let data;
    try {
      data = await loadSaved(entry);
    } catch (exc) {
      if (current?.entry === entry && current.mode === "context") failed(exc.message);
      return;
    }
    if (!(current?.mode === "context" && current.entry === entry)) return;
    renderContext(entry, data);
  }

  function ctxRow(ico, name, detail, tokens, extraCls = "") {
    const row = el("div", `ctx-row ${extraCls}`.trim());
    const i = el("span", "ctx-ico");
    i.innerHTML = icon(ico, 16);
    const text = el("div", "ctx-text");
    text.appendChild(el("strong", "ctx-name", name));
    if (detail) text.appendChild(el("span", "ctx-detail", detail));
    row.append(i, text);
    if (tokens) row.appendChild(el("span", "ctx-tok", `${fmtInt(tokens)} tok`));
    return row;
  }

  function renderContext(entry, data) {
    const rows = data.rows || [];
    const frag = document.createDocumentFragment();
    const instr = rows.filter((r) => r.kind === "instructions");
    const kbStatus = rows.find((r) => r.kind === "kb" && r.cite_n == null) || null;
    const excerpts = rows.filter((r) => r.kind === "kb" && r.cite_n != null);
    const others = rows.filter((r) => r.kind !== "instructions" && r.kind !== "kb");
    const detail = kbStatus && typeof kbStatus.detail === "object" && kbStatus.detail ? kbStatus.detail : {};

    // the token bar: what the saved parts weigh (the conversation and attachments are not saved per answer)
    const tokInstr = instr.reduce((s, r) => s + (r.tokens || 0), 0);
    const tokSrc = (kbStatus?.tokens || 0) + excerpts.reduce((s, r) => s + (r.tokens || 0), 0);
    const tokOther = others.reduce((s, r) => s + (r.tokens || 0), 0);
    const total = tokInstr + tokSrc + tokOther;
    if (total > 0) {
      const bar = el("div", "ctx-bar-wrap");
      bar.appendChild(el("p", "ctx-total", t(`${fmtInt(total)} tokens of saved context`)));
      const track = el("div", "ctx-bar");
      track.setAttribute("aria-hidden", "true");
      const legend = el("p", "ctx-legend");
      for (const [cls, n, label] of [["ctx-seg-instr", tokInstr, t("Instructions")], ["ctx-seg-src", tokSrc, t("Sources")], ["ctx-seg-other", tokOther, t("Other")]]) {
        if (!n) continue;
        const seg = el("span", `ctx-seg ${cls}`);
        seg.style.width = `${Math.max(2, (n / total) * 100)}%`;
        track.appendChild(seg);
        const item = el("span", `ctx-key ${cls}`, label);
        legend.appendChild(item);
      }
      bar.append(track, legend);
      frag.appendChild(bar);
    }

    const list = el("div", "ctx-list");
    for (const r of instr) {
      const lines = String(r.excerpt || "").split("\n").filter((x) => x.trim()).length;
      const bits = [r.label || "", lines === 1 ? t("1 line") : t(`${lines} lines`)];
      if (r.status === "truncated") bits.push(t("cut at the length limit"));
      list.appendChild(ctxRow("edit", t("Project instructions"), bits.filter(Boolean).join(" · "), r.tokens));
    }
    for (const r of others) {
      // a part saved by a later step (e.g. personal memory): its label and weight, as saved
      list.appendChild(ctxRow("book", r.label || r.kind, "", r.tokens));
    }
    if (kbStatus) {
      const project = (detail.scope || kbStatus.label) === "project";
      const name = project ? t("Project sources") : t("Knowledge base");
      const files = new Set(excerpts.map((r) => parseLabel(r.label).name)).size;
      const bits = [];
      if (kbStatus.status === "unreachable") bits.push(t("Not reachable"));
      else if (!excerpts.length) bits.push(t("No passage found"));
      else bits.push(`${excerpts.length === 1 ? t("1 passage") : t(`${excerpts.length} passages`)} · ${files === 1 ? t("1 file") : t(`${files} files`)}`);
      if (Number.isInteger(detail.searched)) bits.push(detail.searched === 1 ? t("1 source searched") : t(`${detail.searched} sources searched`));
      const srcRow = ctxRow(kbStatus.status === "unreachable" ? "wifi-off" : "file", name, bits.join(" · "), tokSrc,
        kbStatus.status === "unreachable" ? "ctx-warn" : "");
      if (excerpts.length) {
        const ul = el("ul", "ctx-excerpts");
        for (const r of excerpts) {
          const li = el("li");
          const b = el("button", "ctx-excerpt");
          b.type = "button";
          b.setAttribute("aria-label", spokenSource(r.cite_n, r.label));
          b.append(el("span", "cite-chip-n", String(r.cite_n)), el("span", "ctx-excerpt-name", r.label));
          b.addEventListener("click", () => openExcerpt(entry, r.cite_n, opener));
          li.appendChild(b);
          ul.appendChild(li);
        }
        srcRow.querySelector(".ctx-text").appendChild(ul);
      }
      list.appendChild(srcRow);
      for (const u of Array.isArray(detail.unreadable) ? detail.unreadable : []) {
        const why = REASONS[u.reason] ? REASONS[u.reason]() : (u.reason || "");
        const row = ctxRow("file-x", `${t("Excluded")}: ${u.name || ""}`, `${t("Not readable")}${why ? `: ${why}` : ""}`, 0, "ctx-err");
        const pid = getProjectId();
        if (pid) {
          const see = el("button", "ctx-link", t("See sources"));
          see.type = "button";
          see.addEventListener("click", () => { close({ restore: false }); openSources(pid); });
          row.querySelector(".ctx-detail").append(" ", see);
        }
        list.appendChild(row);
      }
    }
    if (data.web_search != null) {
      list.appendChild(ctxRow("globe", t("Web search"),
        data.web_search ? t("Sent to the web search · external service") : t("Not used"), 0, data.web_search ? "ctx-warn" : ""));
    }
    frag.appendChild(list);

    if (data.web_search != null) { // not recorded (older answers): say nothing rather than guess
      const foot = el("p", `ctx-privacy${data.web_search ? " ctx-privacy-out" : ""}`);
      foot.innerHTML = icon("shield", 16);
      foot.appendChild(el("span", "", data.web_search
        ? t("The question was sent to the web search, an external service.")
        : t("The model saw only this. No data left your nodes.")));
      frag.appendChild(foot);
    }
    body.replaceChildren(frag);
    body.scrollTop = 0;
  }

  // ---- in the chat ----
  function notice(ctx, botEl) {
    const st = ctx.status;
    if (st !== "no_results" && st !== "unreachable" && st !== "unreadable") return null;
    const box = el("div", `kb-notice kb-notice-${st}`);
    box.setAttribute("role", "note");
    const ico = el("span", "kb-notice-ico");
    ico.innerHTML = icon({ no_results: "search-x", unreachable: "wifi-off", unreadable: "file-x" }[st], 16);
    const text = el("div", "kb-notice-text");
    const p = el("p");
    if (st === "no_results") {
      p.append(el("strong", "", t("No passage found.")), " ",
        Number.isInteger(ctx.searched)
          ? t(`I searched ${ctx.searched} sources of the project: none covers this question. The answer does not use your files.`)
          : t("I searched the project's sources: none covers this question. The answer does not use your files."));
      text.appendChild(p);
    } else if (st === "unreachable") {
      const why = UNREACHABLE[ctx.reason] ? UNREACHABLE[ctx.reason]() : "";
      p.append(el("strong", "", t("Sources unreachable.")), " ", why ? `${why} ` : "", t("Answer without sources."));
      text.appendChild(p);
      const retry = el("button", "btn-ghost kb-notice-btn");
      retry.type = "button";
      retry.innerHTML = icon("refresh", 14);
      retry.appendChild(el("span", "", t("Retry with the sources")));
      retry.addEventListener("click", () => botEl.querySelector(".regen-msg-btn")?.click());
      text.appendChild(retry);
    } else {
      const names = (ctx.unreadable || []).filter(Boolean);
      const many = names.length > 1;
      p.append(el("strong", "", many ? t(`${names.length} files are not readable:`) : t("A file is not readable:")), " ");
      if (names.length) {
        p.append(el("span", "kb-notice-names", names.slice(0, 4).join(", ") + (names.length > 4 ? "…" : "")), ". ");
      }
      p.append(ctx.searched === 0 ? t("Nothing else was searched.") : t("I searched the other sources."));
      text.appendChild(p);
      const pid = getProjectId();
      if (pid) {
        const see = el("button", "btn-ghost kb-notice-btn", t("See sources"));
        see.type = "button";
        see.addEventListener("click", () => openSources(pid));
        text.appendChild(see);
      }
    }
    box.append(ico, text);
    return box;
  }

  function chips(entry) {
    const cites = entry.context.citations || [];
    const row = el("div", "cite-chips");
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", t("Sources of this answer"));
    for (const c of cites) {
      const { name, page, sheet } = parseLabel(c.label);
      const b = el("button", "cite-chip");
      b.type = "button";
      b.dataset.n = String(c.n);
      b.setAttribute("aria-label", spokenSource(c.n, c.label));
      b.append(el("span", "cite-chip-n", String(c.n)), el("span", "cite-chip-name", name));
      if (page || sheet) b.appendChild(el("span", "cite-chip-where", page ? `p. ${page}` : sheet));
      b.addEventListener("click", () => openExcerpt(entry, c.n, b));
      row.appendChild(b);
    }
    return row;
  }

  /**
   * Draw an answer's citations, source chips, retrieval notice and Context used button. `info`: { sid, messageId,
   * context (the done event's or the history's), hasContext }. Called again on the same card, it redraws.
   */
  function decorate(card, info) {
    const { botEl, answerEl } = card;
    if (!botEl || !answerEl) return;
    botEl.querySelectorAll(":scope > .kb-notice, :scope > .cite-chips, .msg-actions .ctx-btn").forEach((e) => e.remove());
    const ctx = info && info.context && typeof info.context === "object" ? info.context : null;
    const messageId = info && Number.isInteger(info.messageId) ? info.messageId : null;
    if (!messageId || !info.sid) return; // nothing saved to read back
    const entry = { sid: info.sid, messageId, context: ctx, botEl };
    entries.set(botEl, entry);
    botEl.dataset.messageId = String(messageId);
    if (ctx) {
      const n = notice(ctx, botEl);
      if (n) answerEl.before(n);
      const cites = (ctx.citations || []).filter((c) => Number.isInteger(Number(c.n)));
      if (cites.length) {
        linkCitations(answerEl, cites, (num, from) => openExcerpt(entry, num, from));
        answerEl.after(chips(entry));
      }
    }
    if (info.hasContext || ctx) {
      const actions = botEl.querySelector(".msg-actions");
      if (actions) {
        const b = el("button", "msg-act-btn ctx-btn");
        b.type = "button";
        b.setAttribute("aria-label", t("Context used"));
        b.title = t("What the model saw for this answer");
        b.innerHTML = icon("layers", 12);
        b.append(el("span", "ctx-long", t("Context used")), el("span", "ctx-short", t("Context")));
        b.addEventListener("click", () => openContext(entry, b));
        actions.prepend(b);
      }
    }
  }

  return { decorate, close, isOpen };
}
