// Projects (D9, #152 step 2): a named container of chats.
//
// * The "Projects" section at the top of the drawer / sidebar (pinned and recent projects, up to 4, the current
//   one expanded to its 3 latest chats, "All projects"), above "Chats without a project" (sessions.js).
// * The Projects page (search, cards, archived) and the project home (header, its chats, the composer below with
//   the project chip): both live in the feed, in place of Home.
// * Dialogs: new project / rename (name and colour), move a chat to a project, delete a project (keep its chats
//   by default). On phones they are bottom sheets, elsewhere centred dialogs; Esc closes and the focus goes back.
// * The composer's project chip: the next message of a new chat starts it inside the project; removing the chip
//   starts a chat with no project. The top bar shows the open chat's project as a breadcrumb.
// * Step 4: the project home's tabs (Chat · Media · Results, a side column of Media and Results cards on desktop).
//   Media and Canvas work made in a project chat are derived on the server (they follow the chat); items made
//   elsewhere are filed with "Add to project" in the Library viewer; Results lists the Canvas work and the code agent
//   runs filed in the project (kept across restarts). "Make a variant" copies a chat into its project.
// * Step 9 (#154): "Export…" in a project's ⋯ menu and "Export" in its header (desktop) open export-dialog.js.
// * Step 10 (#154): the Projects page's ⋯ → "Restore from archive…" opens restore-dialog.js.
import { apiFetch, errorMessage, getToken } from "/assets/api.js";
import { libFileUrl, libThumbUrl } from "/assets/library-media.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { icon } from "/assets/icons.js";
import { state } from "/assets/state.js";
import { announce, trapFocus } from "/assets/layout.js";
import { createProjectSources } from "/assets/project-sources.js";
import { openExportDialog } from "/assets/export-dialog.js";
import { openRestoreDialog } from "/assets/restore-dialog.js";

/** The colours a project can have (storage/db.py PROJECT_COLORS), with their names for screen readers. */
export const PROJECT_COLORS = [
  ["em", "Emerald"],
  ["cy", "Cyan"],
  ["am", "Amber"],
  ["vi", "Violet"],
  ["ro", "Rose"],
];
const NAV_MAX = 4;
const NAV_CHATS = 3;
const NAME_MAX = 80;
const SIDE_THUMBS = 4;
const MEDIA_KIND_ICON = { image: "image", video: "film", music: "music", part: "cube" };
const MEDIA_KIND_LABEL = { image: "Image", video: "Video", music: "Music", part: "Printable part" };

/** The initial shown in a project's tile: the first letter or digit of its name. */
export function projectInitial(name, fallback = "#") {
  const m = String(name || "").match(/[\p{L}\p{N}]/u);
  return m ? m[0].toLocaleUpperCase() : fallback;
}

function colorClass(color) {
  return PROJECT_COLORS.some(([c]) => c === color) ? `pc-${color}` : "pc-em";
}

/** A project's square tile (initial on its colour). Decorative: the name is always next to it. */
function tile(p, extra = "") {
  return `<span class="proj-tile ${colorClass(p.color)} ${extra}" aria-hidden="true">${escapeHtml(projectInitial(p.name))}</span>`;
}

function chatCount(n) {
  const v = Number(n) || 0;
  return v === 1 ? t("1 chat") : t(`${v} chats`);
}

function updatedLabel(iso) {
  const d = new Date(iso || "");
  if (Number.isNaN(d.getTime())) return "";
  const now = new Date();
  const lang = document.documentElement.lang || undefined;
  if (d.toDateString() === now.toDateString()) return t("Updated today");
  const y = new Date(now);
  y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return t("Updated yesterday");
  return `${t("Updated")} ${d.toLocaleDateString(lang, { day: "numeric", month: "short" })}`;
}

// ---- a dialog (a bottom sheet below 600 px) ----------------------------------------------------------------
let dialogSeq = 0;
/**
 * Open a modal dialog. `build(body)` fills it; `actions` are the footer buttons ({label, kind, run}): `run` may
 * return false (or a promise of false) to keep the dialog open. Esc, × and the backdrop close it; the focus goes
 * back to `returnTo` (or what was focused before). Returns { close, el }.
 */
export function openDialog({ title, build, actions = [], returnTo = null, initial = null, className = "" }) {
  const id = `pdlgTitle${++dialogSeq}`;
  const back = document.createElement("div");
  back.className = "pdlg-backdrop";
  back.innerHTML = `
    <div class="pdlg ${className}" role="dialog" aria-modal="true" aria-labelledby="${id}">
      <div class="pdlg-grab" aria-hidden="true"></div>
      <header class="pdlg-head"><h2 id="${id}" class="pdlg-title"></h2>
        <button class="btn-ghost btn-icon pdlg-x" type="button">${icon("x", 16)}</button></header>
      <div class="pdlg-body"></div>
      <footer class="pdlg-foot"></footer>
    </div>`;
  const dlg = back.querySelector(".pdlg");
  dlg.querySelector(".pdlg-title").textContent = title;
  const x = dlg.querySelector(".pdlg-x");
  x.setAttribute("aria-label", t("Close"));
  x.title = t("Close");
  const body = dlg.querySelector(".pdlg-body");
  const foot = dlg.querySelector(".pdlg-foot");
  let release = null;
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    document.removeEventListener("keydown", onKey, true);
    back.remove();
    release?.();
  };
  const onKey = (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    }
  };
  let busy = false;
  actions.forEach((a) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = a.kind === "primary" ? "pdlg-btn primary" : a.kind === "danger" ? "pdlg-btn danger" : "pdlg-btn";
    b.textContent = a.label;
    if (a.id) b.dataset.action = a.id;
    b.addEventListener("click", async () => {
      if (busy) return;
      if (!a.run) { close(); return; }
      busy = true;
      try {
        const keep = await a.run(b);
        if (keep !== false) close();
      } finally {
        busy = false;
      }
    });
    foot.appendChild(b);
  });
  build?.(body, { close });
  x.addEventListener("click", close);
  back.addEventListener("pointerdown", (e) => { if (e.target === back) close(); });
  document.addEventListener("keydown", onKey, true);
  document.body.appendChild(back);
  release = trapFocus(dlg, { initial, returnTo });
  return { close, el: dlg };
}

// ---- a small ⋯ menu (same look and keys as the chat menu) -------------------------------------------------
let openMenuState = null;
function closePopupMenu(returnFocus = true) {
  if (!openMenuState) return;
  const { el, btn } = openMenuState;
  openMenuState = null;
  el.remove();
  btn.setAttribute("aria-expanded", "false");
  document.removeEventListener("pointerdown", onMenuOutside, true);
  window.removeEventListener("resize", onMenuResize);
  if (returnFocus && btn.isConnected) btn.focus();
}
const onMenuOutside = (e) => {
  if (openMenuState && !openMenuState.el.contains(e.target) && !openMenuState.btn.contains(e.target)) closePopupMenu(false);
};
const onMenuResize = () => closePopupMenu(false);

/** A role="menu" popover next to `btn` with items [{ico, label, run, danger, divider}]. */
export function popupMenu(btn, items) {
  if (openMenuState && openMenuState.btn === btn) { closePopupMenu(); return; }
  closePopupMenu(false);
  const el = document.createElement("div");
  el.className = "session-menu";
  el.setAttribute("role", "menu");
  items.forEach((it) => {
    if (it.divider) {
      const d = document.createElement("div");
      d.className = "session-menu-sep";
      d.setAttribute("role", "separator");
      el.appendChild(d);
      return;
    }
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "menuitem");
    b.tabIndex = -1;
    b.className = "session-menu-item" + (it.danger ? " danger" : "");
    if (it.id) b.dataset.action = it.id;
    b.innerHTML = `${icon(it.ico, 14)}<span></span>`;
    b.querySelector("span").textContent = it.label;
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      closePopupMenu(!it.keepFocus);
      it.run();
    });
    el.appendChild(b);
  });
  el.addEventListener("keydown", (e) => {
    const btns = [...el.querySelectorAll(".session-menu-item")];
    const i = btns.indexOf(document.activeElement);
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closePopupMenu(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); btns[(i + 1) % btns.length].focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); btns[(i - 1 + btns.length) % btns.length].focus(); }
    else if (e.key === "Home") { e.preventDefault(); btns[0].focus(); }
    else if (e.key === "End") { e.preventDefault(); btns[btns.length - 1].focus(); }
    else if (e.key === "Tab") closePopupMenu(false);
  });
  document.body.appendChild(el);
  const r = btn.getBoundingClientRect();
  const mw = el.offsetWidth;
  const mh = el.offsetHeight;
  el.style.left = `${Math.max(8, Math.min(r.right - mw, window.innerWidth - mw - 8))}px`;
  el.style.top = `${r.bottom + 4 + mh > window.innerHeight - 8 ? Math.max(8, r.top - mh - 4) : r.bottom + 4}px`;
  btn.setAttribute("aria-expanded", "true");
  openMenuState = { el, btn };
  document.addEventListener("pointerdown", onMenuOutside, true);
  window.addEventListener("resize", onMenuResize);
  el.querySelector(".session-menu-item")?.focus();
}

// ---- the module ------------------------------------------------------------------------------------------
/**
 * `appShell`: the shell (view classes go on it). `newChat({projectId})`: start a new chat (the project home is
 * the empty state of a new chat in a project); returns false when a running answer keeps the page where it is.
 * `openSession(sid)`, `toast(text)`, `focusPrompt()`, `renderTopbar()`; `getSessionList()` gives sessions.js.
 * `onChatProject()` is called when the composer's chat may have moved in or out of a project (chatProject()).
 */
export function initProjects({ appShell, newChat, openSession, toast, focusPrompt, renderTopbar, getSessionList,
  onChatProject, openLibraryItem = null }) {
  const homeEl = document.getElementById("projectHome");
  const pageEl = document.getElementById("projectsPage");
  const chipBox = document.getElementById("projectChip");
  const promptInput = document.getElementById("promptInput");
  const crumbBtn = document.getElementById("topbarCrumb");

  state.projects = [];
  state.view = "chat"; // "chat" | "projects" | "project"
  state.viewProjectId = null; // the project whose home is shown
  state.chatProjectId = null; // the open chat's project (an existing chat), or null
  state.newChatProject = null; // { sid, projectId }: the composer chip of a new chat

  let archived = [];
  let archivedOpen = false;
  let pageQuery = "";
  let navChats = { pid: null, items: [] }; // the expanded project's latest chats in the sidebar
  let homeChats = { pid: null, items: [], loading: false, error: "" };
  let loadSeq = 0;
  // the home's tabs (#152 step 4): what each one holds for the project shown
  let homeTab = "chat"; // "chat" | "media" | "results" | "sources" (#153)
  const emptyItems = () => ({ items: [], total: 0, loading: true, error: "" });
  let homeItems = { pid: null, media: emptyItems(), results: emptyItems() };
  let itemsSeq = 0;
  const thumbs = new Map(); // library id -> thumbnail URL (object URLs with a token: revoked when the project changes)
  const sources = createProjectSources({
    toast, openDialog, popupMenu,
    onChange: (pid) => {
      // the tab's count follows the sources
      if (state.view !== "project" || state.viewProjectId !== pid) return;
      const n = homeEl?.querySelector('.ph-tab[data-tab="sources"] .ph-tab-n');
      if (n) n.textContent = String(sources.total(pid) ?? "");
    },
  });
  const placeholder = promptInput?.getAttribute("placeholder") || "Ask anything...";

  const byId = (pid) => state.projects.find((p) => p.project_id === pid) || archived.find((p) => p.project_id === pid) || null;

  // ---- data ----
  async function fetchProjects() {
    const [a, b] = await Promise.all([
      apiFetch("/api/projects").then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status))))),
      apiFetch("/api/projects?archived=1").then((r) => (r.ok ? r.json() : { projects: [] })).catch(() => ({ projects: [] })),
    ]);
    state.projects = a.projects || [];
    archived = b.projects || [];
  }

  async function fetchChats(pid, limit) {
    const res = await apiFetch(`/api/sessions?${new URLSearchParams({ project: pid, limit: String(limit) })}`);
    if (!res.ok) throw new Error(await errorMessage(res));
    return (await res.json()).sessions || [];
  }

  /** The project expanded in the sidebar: the one whose home is open, else the open chat's. */
  const currentPid = () => (state.view === "project" ? state.viewProjectId : state.chatProjectId) || null;

  /** Re-read the projects (and the chats of the current one), then redraw what shows them. */
  async function refresh() {
    const mine = ++loadSeq;
    try {
      await fetchProjects();
      const pid = currentPid();
      const want = [];
      if (pid && byId(pid)) want.push(fetchChats(pid, NAV_CHATS).then((items) => { navChats = { pid, items }; }));
      else navChats = { pid: null, items: [] };
      if (state.view === "project" && state.viewProjectId) {
        want.push(loadHomeChats(state.viewProjectId, false), loadHomeItems(state.viewProjectId, false));
      }
      await Promise.all(want.map((p) => p.catch(() => {})));
    } catch (_) {
      return;
    }
    if (mine !== loadSeq) return;
    getSessionList()?.renderWhenIdle();
    renderChip();
    renderCrumb();
    if (state.view === "projects") renderPage();
    if (state.view === "project") renderHome();
  }

  async function loadHomeChats(pid, draw = true) {
    homeChats = { ...homeChats, pid, loading: homeChats.pid !== pid || !homeChats.items.length, error: "" };
    if (draw) renderHome();
    try {
      const items = await fetchChats(pid, 200);
      if (homeChats.pid === pid) homeChats = { pid, items, loading: false, error: "" };
    } catch (exc) {
      if (homeChats.pid === pid) homeChats = { pid, items: [], loading: false, error: exc.message || "" };
    }
    if (draw && state.view === "project") renderHome();
  }

  async function fetchItems(pid, kind) {
    const res = await apiFetch(`/api/projects/${encodeURIComponent(pid)}/items?${new URLSearchParams({ kind, limit: "200" })}`);
    if (!res.ok) throw new Error(await errorMessage(res));
    return res.json();
  }

  function dropThumbs() {
    thumbs.forEach((u) => { if (u && u.startsWith("blob:")) URL.revokeObjectURL(u); });
    thumbs.clear();
  }

  /** A project's media and results (Canvas work + code agent runs, newest first). */
  async function loadHomeItems(pid, draw = true) {
    const mine = ++itemsSeq;
    if (homeItems.pid !== pid) {
      dropThumbs();
      homeItems = { pid, media: emptyItems(), results: emptyItems() };
      if (draw) renderHome();
    }
    const [media, canvas, agent] = await Promise.allSettled([fetchItems(pid, "media"), fetchItems(pid, "canvas"), fetchItems(pid, "agent")]);
    if (mine !== itemsSeq || homeItems.pid !== pid) return;
    const fail = (r) => (r.status === "rejected" ? r.reason?.message || "error" : "");
    homeItems.media = media.status === "fulfilled"
      ? { items: media.value.items || [], total: media.value.total || 0, loading: false, error: "" }
      : { items: [], total: 0, loading: false, error: fail(media) };
    const res = [canvas, agent].filter((r) => r.status === "fulfilled").flatMap((r) => r.value.items || []);
    const when = (i) => Date.parse(i.created_at || "") || 0;
    res.sort((a, b) => when(b) - when(a));
    homeItems.results = {
      items: res,
      total: [canvas, agent].reduce((n, r) => n + (r.status === "fulfilled" ? r.value.total || 0 : 0), 0),
      loading: false,
      error: canvas.status === "rejected" ? fail(canvas) : "",
    };
    if (draw && state.view === "project" && state.viewProjectId === pid) renderHome();
  }

  // ---- views ----
  function setView(view, pid = null) {
    state.view = view;
    state.viewProjectId = view === "project" ? pid : null;
    appShell.classList.toggle("view-projects", view === "projects");
    appShell.classList.toggle("view-project", view === "project");
    renderTopbar();
  }

  /** The Projects page. */
  async function openList({ focus = true } = {}) {
    if ((await newChat({ projectId: null })) === false) return;
    setView("projects");
    pageQuery = "";
    renderPage();
    appShell.classList.remove("mobile-drawer-open");
    if (focus) requestAnimationFrame(() => pageEl.querySelector("h1")?.focus({ preventScroll: true }));
    refresh();
  }

  /** A project's home: a new chat inside it, with its chats listed above the composer. */
  /** `tab`: the home's tab to show ("sources": "See sources" in a chat's unreadable notice, #153). */
  async function openProject(pid, { focus = true, tab = null } = {}) {
    const p = byId(pid);
    if ((await newChat({ projectId: pid })) === false) return;
    setView("project", pid);
    if (!p) await refresh();
    homeChats = { pid, items: homeChats.pid === pid ? homeChats.items : [], loading: true, error: "" };
    if (tab) homeTab = tab;
    else if (homeItems.pid !== pid) homeTab = "chat";
    renderHome();
    sources.load(pid);
    loadHomeItems(pid);
    appShell.classList.remove("mobile-drawer-open");
    if (focus) requestAnimationFrame(() => homeEl.querySelector("h1")?.focus({ preventScroll: true }));
    await loadHomeChats(pid);
    refresh();
  }

  /** app.js: a new chat started (with or without a project chip), or a chat was opened. */
  function onNewChat(sid, projectId) {
    state.newChatProject = projectId ? { sid, projectId } : null;
    state.chatProjectId = projectId || null;
    if (state.view !== "chat") setView("chat");
    renderChip();
    renderCrumb();
    getSessionList()?.renderWhenIdle();
  }
  function onChatOpened(data) {
    state.newChatProject = null;
    state.chatProjectId = data && data.project_id && byId(data.project_id) ? data.project_id : null;
    if (!state.chatProjectId && data?.project_id) state.chatProjectId = data.project_id; // listed after the next refresh
    setView("chat");
    renderChip();
    renderCrumb();
    if (state.chatProjectId && navChats.pid !== state.chatProjectId) refresh();
  }
  /** app.js: the empty state went away (a message was sent) or came back. */
  function onEmptyState(home) {
    if (!home && state.view !== "chat") setView("chat");
    // the first message of a chat with a chip: the breadcrumb shows its project while the answer is written
    if (!home && pendingProject(state.sessionId)) state.chatProjectId = pendingProject(state.sessionId);
    renderChip();
    renderCrumb();
  }

  /** The project a request for `sid` should create its chat in (the chip), or null. An archived project is never
   * applied (its new chat would vanish from the sidebar; the server refuses it too). */
  function pendingProject(sid) {
    const np = state.newChatProject;
    if (!np || np.sid !== sid) return null;
    return archived.some((p) => p.project_id === np.projectId) ? null : np.projectId;
  }
  /** The first turn of chat `sid`, sent with the chip `sentPid`, was saved and the server says the chat is in
   * `actual` (its real project, null for none: a project deleted or archived meanwhile is not applied). The
   * breadcrumb shows what the chat really is; the chip is cleared only if it is still the one that was sent. */
  function settled(sid, actual, sentPid) {
    const np = state.newChatProject;
    if (np && np.sid === sid && np.projectId === sentPid) state.newChatProject = null;
    if (state.sessionId === sid && !pendingProject(sid)) state.chatProjectId = actual || null;
    renderChip();
    renderCrumb();
    refresh();
  }
  /** A chat made by a media request (images, video, music, parts): the server created it in the project the request
   * carried; read where it really is (keyed by the sid and project captured at send, never the live chip). */
  async function confirm(sid, sentPid) {
    const res = await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`).catch(() => null);
    if (!res || !res.ok) return;
    const data = await res.json().catch(() => null);
    if (data) settled(sid, data.project_id || null, sentPid);
  }

  // ---- the composer chip ----
  function renderChip() {
    if (!chipBox) return;
    const pid = pendingProject(state.sessionId);
    const p = pid ? byId(pid) : null;
    const isNew = !appShell.classList.contains("has-messages");
    const hadFocus = chipBox.contains(document.activeElement);
    chipBox.innerHTML = "";
    if (p && isNew) {
      const chip = document.createElement("span");
      chip.className = `mode-chip proj-chip ${colorClass(p.color)}`;
      chip.innerHTML = `${icon("folder", 14)}<span class="proj-chip-name" data-no-i18n></span><button class="chip-x" type="button">${icon("x", 14)}</button>`;
      chip.querySelector(".proj-chip-name").textContent = p.name;
      const x = chip.querySelector(".chip-x");
      x.setAttribute("aria-label", `${t("Remove the project")}: ${p.name}`);
      x.title = t("Start a chat with no project");
      x.addEventListener("click", () => {
        state.newChatProject = null;
        state.chatProjectId = null;
        renderChip();
        renderCrumb();
        announce(t("The next message starts a chat with no project."));
        focusPrompt();
      });
      chipBox.appendChild(chip);
      promptInput?.setAttribute("placeholder", `${t("New chat in")} ${p.name}…`);
    } else {
      promptInput?.setAttribute("placeholder", t(placeholder));
    }
    if (hadFocus && !chipBox.contains(document.activeElement)) focusPrompt();
    onChatProject?.();
  }

  /** The project the composer's chat is in, or will be created in (the chip): its chats search only the
   * project's sources, so the Knowledge base switch does not apply there. */
  function chatProject() {
    return pendingProject(state.sessionId) || state.chatProjectId || null;
  }

  // ---- the top bar breadcrumb ----
  function renderCrumb() {
    if (!crumbBtn) return;
    const hasMessages = appShell.classList.contains("has-messages");
    const p = hasMessages && state.view === "chat" && state.chatProjectId ? byId(state.chatProjectId) : null;
    crumbBtn.hidden = !p;
    appShell.classList.toggle("has-crumb", Boolean(p));
    onChatProject?.();
    if (!p) return;
    crumbBtn.querySelector(".topbar-crumb-name").textContent = p.name;
    crumbBtn.setAttribute("aria-label", `${t("Project")}: ${p.name}. ${t("Open the project")}`);
    crumbBtn.title = t("Open the project");
  }
  crumbBtn?.addEventListener("click", () => { if (state.chatProjectId) openProject(state.chatProjectId); });

  /** The top bar title for the project views (null: app.js decides). */
  function topbarTitle() {
    if (state.view === "projects") return t("Projects");
    if (state.view === "project") return byId(state.viewProjectId)?.name || t("Project");
    return null;
  }

  // ---- the sidebar / drawer section ----
  function projectRow(p, { active }) {
    const row = document.createElement("div");
    row.className = "proj-row" + (active ? " active" : "");
    row.dataset.pid = p.project_id;
    row.innerHTML = `<button class="proj-open" type="button">${tile(p)}<span class="proj-name" data-no-i18n></span>
      ${p.pinned ? `<span class="session-pin">${icon("pin", 12)}</span>` : ""}<span class="proj-count"></span></button>`;
    row.querySelector(".proj-name").textContent = p.name;
    row.querySelector(".proj-count").textContent = chatCount(p.chat_count);
    const open = row.querySelector(".proj-open");
    open.setAttribute("aria-label", `${p.name}, ${chatCount(p.chat_count)}${p.pinned ? `, ${t("Pinned")}` : ""}`);
    if (active) open.setAttribute("aria-current", "page");
    open.addEventListener("click", () => openProject(p.project_id));
    return row;
  }

  /** Called by sessions.js at the top of the chat list (not while searching). */
  function renderNav(listEl) {
    const wrap = document.createElement("div");
    wrap.className = "proj-nav";
    const head = document.createElement("div");
    head.className = "side-section-head";
    head.innerHTML = `<span class="side-section-title" id="projNavTitle">${icon("folder", 13)}<span></span></span>
      <button class="side-section-add" type="button">${icon("plus", 16)}</button>`;
    head.querySelector(".side-section-title span").textContent = t("Projects");
    const add = head.querySelector(".side-section-add");
    add.setAttribute("aria-label", t("New project"));
    add.title = t("New project");
    add.addEventListener("click", () => newProjectDialog({ returnTo: add }));
    wrap.appendChild(head);

    const list = document.createElement("div");
    list.className = "proj-nav-list";
    list.setAttribute("role", "group");
    list.setAttribute("aria-labelledby", "projNavTitle");
    const cur = currentPid();
    let shown = state.projects.slice(0, NAV_MAX);
    const curP = cur ? state.projects.find((p) => p.project_id === cur) : null;
    if (curP && !shown.includes(curP)) shown = [...shown.slice(0, NAV_MAX - 1), curP];
    shown.forEach((p) => {
      const active = p.project_id === cur;
      list.appendChild(projectRow(p, { active }));
      if (active && navChats.pid === p.project_id && navChats.items.length) {
        const sub = document.createElement("div");
        sub.className = "proj-sub";
        navChats.items.forEach((s) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "proj-sub-chat" + (s.session_id === state.sessionId ? " active" : "");
          b.dataset.sid = s.session_id;
          b.innerHTML = `<span class="session-title"></span>`;
          b.querySelector(".session-title").textContent = s.title;
          if (s.session_id === state.sessionId) b.setAttribute("aria-current", "page");
          b.addEventListener("click", () => openSession(s.session_id));
          sub.appendChild(b);
        });
        list.appendChild(sub);
      }
    });
    if (!state.projects.length) {
      const empty = document.createElement("div");
      empty.className = "session-note";
      empty.textContent = t("Group chats by topic: create a project.");
      list.appendChild(empty);
    }
    const all = document.createElement("button");
    all.type = "button";
    all.className = "proj-all" + (state.view === "projects" ? " active" : "");
    all.innerHTML = `${icon("grid", 15)}<span></span><span class="proj-count"></span>`;
    all.querySelector("span").textContent = t("All projects");
    all.querySelector(".proj-count").textContent = String(state.projects.length + archived.length);
    if (state.view === "projects") all.setAttribute("aria-current", "page");
    all.addEventListener("click", () => openList());
    list.appendChild(all);
    wrap.appendChild(list);

    const chats = document.createElement("div");
    chats.className = "side-section-head";
    chats.innerHTML = `<span class="side-section-title">${icon("chat", 13)}<span></span></span>`;
    chats.querySelector(".side-section-title span").textContent = t("Chats without a project");
    wrap.appendChild(chats);
    listEl.appendChild(wrap);
  }

  // ---- the Projects page ----
  function card(p) {
    const el = document.createElement("article");
    el.className = "pcard";
    el.dataset.pid = p.project_id;
    el.innerHTML = `
      <div class="pcard-top">${tile(p, "proj-tile-md")}
        <button class="pcard-open" type="button"><span class="pcard-name" data-no-i18n></span><span class="pcard-when"></span></button>
        <button class="session-more pcard-more" type="button" aria-haspopup="menu" aria-expanded="false">${icon("more", 16)}</button>
      </div>
      <p class="pcard-ins" data-no-i18n hidden></p>
      <div class="pcard-meta">${icon("chat", 13)}<span></span>${p.pinned ? `<span class="pcard-pin">${icon("pin", 12)}<span></span></span>` : ""}</div>`;
    el.querySelector(".pcard-name").textContent = p.name;
    el.querySelector(".pcard-when").textContent = updatedLabel(p.updated_at);
    el.querySelector(".pcard-meta > span").textContent = chatCount(p.chat_count);
    if (p.pinned) el.querySelector(".pcard-pin span").textContent = t("Pinned");
    if (p.instructions) {
      const ins = el.querySelector(".pcard-ins");
      ins.textContent = p.instructions;
      ins.hidden = false;
    }
    el.querySelector(".pcard-open").addEventListener("click", () => openProject(p.project_id));
    const more = el.querySelector(".pcard-more");
    more.setAttribute("aria-label", `${t("Project options")}: ${p.name}`);
    more.title = t("Project options");
    more.addEventListener("click", (e) => { e.stopPropagation(); projectMenu(more, p); });
    return el;
  }

  function renderPage() {
    if (!pageEl) return;
    const hadSearch = document.activeElement?.id === "projectsSearch";
    const hadHead = document.activeElement?.tagName === "H1" && pageEl.contains(document.activeElement);
    const q = pageQuery.toLocaleLowerCase();
    const match = (p) => !q || p.name.toLocaleLowerCase().includes(q);
    const items = state.projects.filter(match);
    pageEl.innerHTML = `
      <header class="pp-head">
        <div class="pp-head-text"><h1 tabindex="-1"></h1><p class="pp-sub"></p></div>
        <div class="pp-head-actions">
          <button class="pp-new btn-new-chat" type="button">${icon("plus", 15)}<span></span></button>
          <button class="btn-ghost btn-icon pp-more" type="button" aria-haspopup="menu" aria-expanded="false">${icon("more", 18)}</button>
        </div>
      </header>
      <input id="projectsSearch" class="search-input pp-search" type="search" />
      <div class="pp-grid"></div>
      <div class="pp-archived"></div>`;
    pageEl.querySelector("h1").textContent = t("Projects");
    const n = state.projects.length;
    pageEl.querySelector(".pp-sub").textContent = `${n === 1 ? t("1 project") : t(`${n} projects`)}${archived.length ? ` · ${archived.length} ${t("archived")}` : ""}`;
    const newBtn = pageEl.querySelector(".pp-new");
    newBtn.querySelector("span").textContent = t("New project");
    newBtn.addEventListener("click", () => newProjectDialog({ returnTo: newBtn }));
    const more = pageEl.querySelector(".pp-more");
    more.setAttribute("aria-label", t("More project actions"));
    more.title = t("More project actions");
    more.addEventListener("click", () => popupMenu(more, [
      { id: "restore", ico: "upload", label: t("Restore from archive…"), keepFocus: true,
        run: () => openRestoreDialog({ returnTo: more, openDialog, toast, onDone: () => refresh() }) },
    ]));
    const search = pageEl.querySelector(".pp-search");
    search.placeholder = t("Search projects");
    search.setAttribute("aria-label", t("Search projects"));
    search.value = pageQuery;
    search.addEventListener("input", () => { pageQuery = search.value.trim(); renderPage(); });
    if (hadSearch) { search.focus(); search.setSelectionRange(search.value.length, search.value.length); }
    if (hadHead) pageEl.querySelector("h1")?.focus({ preventScroll: true });
    const grid = pageEl.querySelector(".pp-grid");
    items.forEach((p) => grid.appendChild(card(p)));
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "pp-empty";
      empty.textContent = q ? t("No projects match your search.") : t("No projects yet. A project keeps related chats together.");
      grid.appendChild(empty);
    }
    const dashed = document.createElement("button");
    dashed.type = "button";
    dashed.className = "pcard pcard-new";
    dashed.innerHTML = `${icon("plus", 20)}<span></span>`;
    dashed.querySelector("span").textContent = t("New project");
    dashed.addEventListener("click", () => newProjectDialog({ returnTo: dashed }));
    grid.appendChild(dashed);

    const arch = pageEl.querySelector(".pp-archived");
    const archItems = archived.filter(match);
    if (archived.length) {
      const tg = document.createElement("button");
      tg.type = "button";
      tg.className = "session-archive-toggle pp-archived-toggle";
      tg.setAttribute("aria-expanded", String(archivedOpen));
      tg.innerHTML = `${icon("archive", 14)}<span></span><span class="session-chevron">${archivedOpen ? "▾" : "▸"}</span>`;
      tg.querySelector("span").textContent = `${t("Archived")} (${archived.length})`;
      tg.addEventListener("click", () => {
        archivedOpen = !archivedOpen;
        renderPage();
        pageEl.querySelector(".pp-archived-toggle")?.focus();
      });
      arch.appendChild(tg);
      if (archivedOpen) {
        const g = document.createElement("div");
        g.className = "pp-grid";
        archItems.forEach((p) => g.appendChild(card(p)));
        arch.appendChild(g);
      }
    }
  }

  // ---- the project home ----
  function renderHome() {
    if (!homeEl) return;
    const pid = state.viewProjectId;
    const p = byId(pid);
    const keepFocus = homeEl.contains(document.activeElement) ? document.activeElement : null;
    const focusSid = keepFocus?.closest?.(".session-item")?.dataset.sid || null;
    const focusMore = keepFocus?.classList?.contains("session-more");
    const focusHead = keepFocus?.tagName === "H1";
    const focusOpts = keepFocus?.classList?.contains("ph-more");
    const srcPanel = homeEl.querySelector(".ph-panel-sources");
    if (srcPanel && keepFocus && srcPanel.contains(keepFocus) && homeTab === "sources" && homeEl.querySelector("h1")?.textContent === p?.name) {
      // the Sources panel redraws itself; the rest of the home stays as it is so the focus is not lost
      updateTabCounts(p);
      return;
    }
    homeEl.innerHTML = "";
    if (!p) {
      homeEl.innerHTML = `<p class="pp-empty"></p>`;
      homeEl.querySelector("p").textContent = t("This project no longer exists.");
      return;
    }
    const head = document.createElement("header");
    head.className = "ph-head";
    head.innerHTML = `${tile(p, "proj-tile-lg")}<div class="ph-head-text"><h1 tabindex="-1" data-no-i18n></h1><p class="ph-sub"></p></div>
      <button class="btn-ghost ph-export" type="button">${icon("download", 16)}<span></span></button>
      <button class="btn-ghost btn-icon ph-more" type="button" aria-haspopup="menu" aria-expanded="false">${icon("more", 18)}</button>`;
    head.querySelector("h1").textContent = p.name;
    const sub = [chatCount(p.chat_count), updatedLabel(p.updated_at)].filter(Boolean);
    if (p.archived) sub.unshift(t("Archived"));
    head.querySelector(".ph-sub").textContent = sub.join(" · ");
    const more = head.querySelector(".ph-more");
    more.setAttribute("aria-label", `${t("Project options")}: ${p.name}`);
    more.title = t("Project options");
    more.addEventListener("click", (e) => { e.stopPropagation(); projectMenu(more, p); });
    const exp = head.querySelector(".ph-export");
    exp.querySelector("span").textContent = t("Export");
    exp.addEventListener("click", () => exportProject(p, exp));
    homeEl.appendChild(head);

    const focusTab = keepFocus?.getAttribute?.("role") === "tab" ? keepFocus.dataset.tab : null;
    const focusKey = keepFocus?.dataset?.focusKey || null;

    const grid = document.createElement("div");
    grid.className = "ph-grid";
    const main = document.createElement("div");
    main.className = "ph-main";
    grid.appendChild(main);

    // tabs (WAI-ARIA tabs: arrows move between them, the panel follows)
    const counts = { chat: Number(p.chat_count) || 0, media: homeItems.pid === pid ? homeItems.media.total : 0,
      results: homeItems.pid === pid ? homeItems.results.total : 0, sources: sources.total(pid) ?? "" };
    const tabs = [["chat", t("Chat")], ["media", t("Media")], ["results", t("Results")], ["sources", t("Sources")]];
    const tablist = document.createElement("div");
    tablist.className = "ph-tabs";
    tablist.setAttribute("role", "tablist");
    tablist.setAttribute("aria-label", t("Project sections"));
    tabs.forEach(([key, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ph-tab";
      b.id = `phTab-${key}`;
      b.dataset.tab = key;
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(homeTab === key));
      b.setAttribute("aria-controls", "phPanel");
      b.tabIndex = homeTab === key ? 0 : -1;
      b.innerHTML = `<span></span><span class="ph-tab-n"></span>`;
      b.firstChild.textContent = label;
      b.querySelector(".ph-tab-n").textContent = String(counts[key]);
      b.addEventListener("click", () => selectTab(key, true));
      tablist.appendChild(b);
    });
    tablist.addEventListener("keydown", (e) => {
      const keys = tabs.map(([k]) => k);
      const i = keys.indexOf(homeTab);
      let next = null;
      if (e.key === "ArrowRight") next = keys[(i + 1) % keys.length];
      else if (e.key === "ArrowLeft") next = keys[(i - 1 + keys.length) % keys.length];
      else if (e.key === "Home") next = keys[0];
      else if (e.key === "End") next = keys[keys.length - 1];
      if (next) { e.preventDefault(); selectTab(next, true); }
    });
    main.appendChild(tablist);

    const panel = document.createElement("section");
    panel.className = `ph-panel ph-panel-${homeTab}`;
    panel.id = "phPanel";
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", `phTab-${homeTab}`);
    main.appendChild(panel);
    if (homeTab === "media") renderMediaPanel(panel, pid, p);
    else if (homeTab === "results") renderResultsPanel(panel, pid, p);
    else if (homeTab === "sources") panel.classList.add("ph-sources"); // drawn once in the page (below)
    else renderChatPanel(panel, pid);

    grid.appendChild(sideColumn(pid, p));
    homeEl.appendChild(grid);
    if (homeTab === "sources") sources.render(panel, pid); // it draws only into a panel that is in the page
    if (focusTab) homeEl.querySelector(`.ph-tab[data-tab="${focusTab}"]`)?.focus({ preventScroll: true });
    if (focusKey) homeEl.querySelector(`[data-focus-key="${CSS.escape(focusKey)}"]`)?.focus({ preventScroll: true });
    if (focusHead) homeEl.querySelector("h1")?.focus({ preventScroll: true });
    if (focusOpts) homeEl.querySelector(".ph-more")?.focus({ preventScroll: true });
    if (focusSid) {
      const row = homeEl.querySelector(`.session-item[data-sid="${CSS.escape(focusSid)}"]`);
      (focusMore ? row?.querySelector(".session-more") : row?.querySelector(".session-open"))?.focus({ preventScroll: true });
    }
  }

  function selectTab(key, focus = false) {
    homeTab = key;
    renderHome();
    if (focus) homeEl.querySelector(`.ph-tab[data-tab="${key}"]`)?.focus({ preventScroll: true });
  }

  function renderChatPanel(panel, pid) {
    const list = document.createElement("div");
    list.className = "ph-list";
    panel.appendChild(list);
    if (homeChats.pid === pid && homeChats.loading && !homeChats.items.length) {
      list.setAttribute("aria-busy", "true");
      for (let i = 0; i < 3; i++) list.insertAdjacentHTML("beforeend", `<div class="ph-skel" aria-hidden="true"></div>`);
    } else if (homeChats.error) {
      list.innerHTML = `<p class="session-note"></p>`;
      list.querySelector("p").textContent = `${t("Could not load the chats:")} ${homeChats.error}`;
    } else if (!homeChats.items.length) {
      list.appendChild(emptyBox("chat", t("No chats yet"),
        t("Write below: the chat starts inside the project. Existing chats move in from their ⋯ menu.")));
    } else {
      const sl = getSessionList();
      // keyed by the home itself (it stays in the page): sessions.js redraws it with the chat list
      homeChats.items.forEach((s) => list.appendChild(sl.row(s, { container: homeEl, rerender: renderHome })));
    }
  }

  function emptyBox(ico, title, text) {
    const empty = document.createElement("div");
    empty.className = "ph-empty";
    empty.innerHTML = `<span class="ph-empty-ico">${icon(ico, 20)}</span><strong></strong><p></p>`;
    empty.querySelector("strong").textContent = title;
    empty.querySelector("p").textContent = text;
    return empty;
  }

  function skeletons(box, n, cls = "ph-skel") {
    box.setAttribute("aria-busy", "true");
    for (let i = 0; i < n; i++) box.insertAdjacentHTML("beforeend", `<div class="${cls}" aria-hidden="true"></div>`);
  }

  /** The thumbnail of a library image: the server's small WebP, or the original without one. With a token every
   * file goes through apiFetch (the token is only ever sent in a header). */
  function fillThumb(img, item) {
    const cached = thumbs.get(item.id);
    if (cached) { img.src = cached; return; }
    if (!getToken()) {
      img.addEventListener("error", function once() { img.removeEventListener("error", once); img.src = libFileUrl(item, "image.png"); });
      img.src = libThumbUrl(item);
      thumbs.set(item.id, img.src);
      return;
    }
    const pid = homeItems.pid;
    const get = (url) => apiFetch(url).then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))));
    get(libThumbUrl(item)).catch(() => get(libFileUrl(item, "image.png"))).then((blob) => {
      const u = URL.createObjectURL(blob);
      if (homeItems.pid !== pid) { URL.revokeObjectURL(u); return; }
      thumbs.set(item.id, u);
      img.src = u;
    }).catch(() => {});
  }

  /** A media tile: the thumbnail (or the kind's icon) opens the Library viewer. */
  function mediaThumb(entry, { small = false } = {}) {
    const item = entry.item;
    const b = document.createElement("button");
    b.type = "button";
    b.className = `ph-thumb kind-${item.kind}${small ? " ph-thumb-sm" : ""}`;
    b.dataset.focusKey = `${small ? "side" : "media"}:${item.id}`;
    const label = item.prompt || t(MEDIA_KIND_LABEL[item.kind] || item.kind);
    b.setAttribute("aria-label", `${t("Open")}: ${label}`);
    b.innerHTML = `<span class="ph-thumb-ico" aria-hidden="true">${icon(MEDIA_KIND_ICON[item.kind] || "file", small ? 18 : 24)}</span>`;
    if (item.kind === "image" && (item.files || []).includes("image.png")) {
      const img = document.createElement("img");
      img.alt = "";
      img.decoding = "async";
      img.loading = "lazy";
      img.addEventListener("load", () => b.querySelector(".ph-thumb-ico")?.remove(), { once: true });
      b.prepend(img);
      fillThumb(img, item);
    }
    b.addEventListener("click", () => {
      if (openLibraryItem) openLibraryItem(item, b);
    });
    return b;
  }

  function renderMediaPanel(panel, pid, p) {
    const data = homeItems.pid === pid ? homeItems.media : emptyItems();
    const grid = document.createElement("div");
    grid.className = "ph-media";
    panel.appendChild(grid);
    if (data.loading && !data.items.length) { skeletons(grid, 4, "ph-skel ph-skel-tile"); return; }
    if (data.error) {
      grid.outerHTML = `<p class="session-note"></p>`;
      panel.querySelector("p").textContent = `${t("Could not load the media:")} ${data.error}`;
      return;
    }
    if (!data.items.length) {
      grid.replaceWith(emptyBox("image", t("No media yet"),
        t("Images, videos, music and parts made in this project's chats appear here. Add others from the Library with “Add to project”.")));
      return;
    }
    data.items.forEach((entry) => {
      const item = entry.item;
      const tile = document.createElement("div");
      tile.className = "ph-media-tile";
      tile.appendChild(mediaThumb(entry));
      const cap = document.createElement("div");
      cap.className = "ph-media-cap";
      cap.innerHTML = `<span class="ph-media-title" data-no-i18n></span><span class="ph-media-meta"></span>`;
      cap.querySelector(".ph-media-title").textContent = item.prompt || item.id;
      const meta = [t(MEDIA_KIND_LABEL[item.kind] || item.kind)];
      if (!entry.derived) meta.push(t("Added to the project"));
      cap.querySelector(".ph-media-meta").textContent = meta.join(" · ");
      tile.appendChild(cap);
      if (!entry.derived && entry.item_ref) tile.appendChild(unfileButton(pid, p, entry, item.prompt || item.id));
      grid.appendChild(tile);
    });
  }

  function unfileButton(pid, p, entry, label) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn-ghost btn-icon ph-unfile";
    b.dataset.focusKey = `unfile:${entry.item_ref}`;
    b.innerHTML = icon("x", 16);
    b.setAttribute("aria-label", `${t("Remove from the project")}: ${label}`);
    b.title = t("Remove from the project");
    b.addEventListener("click", async () => {
      try {
        const res = await apiFetch(`/api/projects/${encodeURIComponent(pid)}/items/${encodeURIComponent(entry.item_ref)}`, { method: "DELETE" });
        if (!res.ok) throw new Error(await errorMessage(res));
        toast(`${t("Removed from")} ${p.name}`);
        await loadHomeItems(pid);
        homeEl.querySelector(`.ph-tab[data-tab="${homeTab}"]`)?.focus({ preventScroll: true });
      } catch (exc) {
        toast(`${t("Could not remove it:")} ${exc.message || ""}`);
      }
    });
    return b;
  }

  const AGENT_STATUS = { done: "Done", failed: "Failed", cancelled: "Cancelled", applied: "Applied", discarded: "Discarded" };

  function agentLine(entry) {
    const d = entry.data || {};
    const n = (d.changed || []).length;
    return [n === 1 ? t("1 file changed") : t(`${n} files changed`), t(AGENT_STATUS[d.status] || d.status || "")].filter(Boolean).join(" · ");
  }

  function renderResultsPanel(panel, pid, p) {
    const bar = document.createElement("div");
    bar.className = "ph-results-bar";
    const run = document.createElement("button");
    run.type = "button";
    run.className = "btn-ghost ph-newrun";
    run.dataset.focusKey = "newrun";
    run.innerHTML = `${icon("terminal", 15)}<span></span>`;
    run.querySelector("span").textContent = t("New code agent run");
    run.disabled = Boolean(p.archived);
    run.addEventListener("click", () => window.dispatchEvent(new CustomEvent("lm:open-code-agent", { detail: { projectId: pid } })));
    bar.appendChild(run);
    panel.appendChild(bar);
    const list = document.createElement("div");
    list.className = "ph-results";
    panel.appendChild(list);
    const data = homeItems.pid === pid ? homeItems.results : emptyItems();
    if (data.loading && !data.items.length) { skeletons(list, 2); return; }
    if (data.error) {
      list.innerHTML = `<p class="session-note"></p>`;
      list.querySelector("p").textContent = `${t("Could not load the results:")} ${data.error}`;
      return;
    }
    if (!data.items.length) {
      list.appendChild(emptyBox("layout", t("No results yet"),
        t("Canvas work made in this project's chats and the code agent runs filed here appear here.")));
      return;
    }
    data.items.forEach((entry) => list.appendChild(entry.kind === "agent" ? agentRow(pid, p, entry) : canvasRow(pid, p, entry)));
  }

  function canvasRow(pid, p, entry) {
    const row = document.createElement("div");
    row.className = "ph-result";
    row.innerHTML = `<span class="ph-result-ico" aria-hidden="true">${icon("layout", 16)}</span>
      <button type="button" class="ph-result-open"><span class="ph-result-title"></span><span class="ph-result-meta"></span></button>`;
    const open = row.querySelector(".ph-result-open");
    open.dataset.focusKey = `canvas:${entry.ref}`;
    row.querySelector(".ph-result-title").textContent = `${t("Canvas")} · ${entry.title || t("Untitled")}`;
    row.querySelector(".ph-result-meta").textContent = `${t("In the chat")} ${entry.session_title || ""}${entry.derived ? "" : ` · ${t("Added to the project")}`}`;
    open.setAttribute("aria-label", `${t("Open the chat of")} ${entry.title || t("Untitled")}`);
    open.addEventListener("click", () => openSession(entry.session_id));
    if (!entry.derived && entry.item_ref) row.appendChild(unfileButton(pid, p, entry, entry.title || ""));
    return row;
  }

  function agentRow(pid, p, entry) {
    const d = entry.data || {};
    const row = document.createElement("div");
    row.className = "ph-result ph-result-agent";
    const det = document.createElement("details");
    det.className = "ph-result-det";
    det.innerHTML = `<summary data-focus-key="agent:${escapeHtml(entry.item_ref || entry.ref)}"><span class="ph-result-ico" aria-hidden="true">${icon("terminal", 16)}</span>
      <span class="ph-result-text"><span class="ph-result-title"></span><span class="ph-result-meta"></span></span></summary>
      <div class="ph-result-body"><p class="ph-result-sum"></p><ul class="ph-result-files"></ul><pre class="agent-diff"></pre></div>`;
    det.querySelector(".ph-result-title").textContent = `${t("Code agent")} · «${entry.title || d.task || ""}»`;
    det.querySelector(".ph-result-meta").textContent = agentLine(entry);
    det.querySelector(".ph-result-sum").textContent = d.summary || d.error || "";
    const ul = det.querySelector(".ph-result-files");
    (d.changed || []).slice(0, 50).forEach((f) => {
      const li = document.createElement("li");
      li.textContent = `${f.path} (${t(f.kind || "")})`;
      ul.appendChild(li);
    });
    if (!ul.children.length) ul.remove();
    const pre = det.querySelector("pre");
    pre.textContent = d.diff ? d.diff + (d.diff_truncated ? `\n… ${t("diff cut here")}` : "") : "";
    if (!d.diff) pre.remove();
    row.appendChild(det);
    if (entry.item_ref) row.appendChild(unfileButton(pid, p, entry, entry.title || ""));
    return row;
  }

  /** Desktop: the Media and Results cards beside the chats (CSS shows them from 1024 px). */
  function sideColumn(pid, p) {
    const side = document.createElement("aside");
    side.className = "ph-side";
    side.setAttribute("aria-label", t("Project summary"));
    const media = homeItems.pid === pid ? homeItems.media : emptyItems();
    const results = homeItems.pid === pid ? homeItems.results : emptyItems();
    const card = (key, ico, title, n) => {
      const c = document.createElement("section");
      c.className = `ph-card ph-card-${key}`;
      c.innerHTML = `<div class="ph-card-head"><h2>${icon(ico, 15)}<span></span></h2><button type="button" class="ph-card-all"></button></div><div class="ph-card-body"></div>`;
      c.querySelector("h2 span").textContent = title;
      const all = c.querySelector(".ph-card-all");
      all.dataset.focusKey = `all:${key}`;
      all.textContent = `${t("All")} (${n})`;
      all.setAttribute("aria-label", `${t("All")} ${title} (${n})`);
      all.addEventListener("click", () => selectTab(key, true));
      return c;
    };
    const mc = card("media", "image", t("Media"), media.total);
    const mb = mc.querySelector(".ph-card-body");
    if (media.loading && !media.items.length) skeletons(mb, 1);
    else if (!media.items.length) mb.innerHTML = `<p class="ph-card-empty"></p>`, mb.querySelector("p").textContent = t("No media yet");
    else {
      const row = document.createElement("div");
      row.className = "ph-card-thumbs";
      media.items.slice(0, SIDE_THUMBS).forEach((e) => row.appendChild(mediaThumb(e, { small: true })));
      mb.appendChild(row);
    }
    side.appendChild(mc);
    const rc = card("results", "terminal", t("Results"), results.total);
    const rb = rc.querySelector(".ph-card-body");
    if (results.loading && !results.items.length) skeletons(rb, 1);
    else if (!results.items.length) rb.innerHTML = `<p class="ph-card-empty"></p>`, rb.querySelector("p").textContent = t("No results yet");
    else {
      results.items.slice(0, 3).forEach((e) => {
        const line = document.createElement("p");
        line.className = "ph-card-line";
        line.textContent = e.kind === "agent"
          ? `${t("Code agent")} · «${e.title || ""}» · ${agentLine(e)}`
          : `${t("Canvas")} · ${e.title || t("Untitled")}`;
        rb.appendChild(line);
      });
    }
    side.appendChild(rc);
    return side;
  }

  // ---- variants ----
  /** "Make a variant" (a chat's ⋯ menu): the chat copied into the same project, linked to the original, opened. */
  async function makeVariant(s) {
    try {
      const res = await apiFetch(`/api/sessions/${encodeURIComponent(s.session_id)}/variant`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: `${s.title} (${t("variant")})`.slice(0, 64) }),
      });
      if (res.status === 413) throw new Error(t("The chat's attached files are over 200 MB: too large to copy."));
      if (res.status === 507) throw new Error(t("Not enough space to copy the chat's attached files."));
      if (!res.ok) throw new Error(await errorMessage(res));
      const v = (await res.json()).session;
      await openSession(v.session_id);
      toast(`${t("Variant created:")} ${v.title}`);
      await getSessionList()?.load();
    } catch (exc) {
      toast(`${t("Could not make the variant:")} ${exc.message || ""}`);
    }
  }

  function updateTabCounts(p) {
    const c = homeEl.querySelector('.ph-tab[data-tab="chat"] .ph-tab-n');
    if (c) c.textContent = String(Number(p.chat_count) || 0);
    const n = homeEl.querySelector('.ph-tab[data-tab="sources"] .ph-tab-n');
    if (n) n.textContent = String(sources.total(p.project_id) ?? "");
  }

  // ---- project actions ----
  async function patchProject(p, body, okText) {
    try {
      const res = await apiFetch(`/api/projects/${encodeURIComponent(p.project_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await errorMessage(res));
      toast(okText);
      await refresh();
      return true;
    } catch (exc) {
      toast(`${t("Could not update the project:")} ${exc.message || ""}`);
      return false;
    }
  }

  /** Archive a project: the composer chip leaves it (a next chat is never created in an archived project), and its
   * home, if open, gives way to the Projects page. */
  async function archiveProject(p) {
    const wasHome = state.view === "project" && state.viewProjectId === p.project_id;
    const np = state.newChatProject;
    if (!(await patchProject(p, { archived: true }, t("Project archived")))) return false;
    if (np && state.newChatProject === np && np.projectId === p.project_id) state.newChatProject = null;
    if (wasHome && state.view === "project" && state.viewProjectId === p.project_id) await openList({ focus: true });
    renderChip();
    renderCrumb();
    return true;
  }

  /** The export dialog of one project (#154). */
  function exportProject(p, returnTo) {
    return openExportDialog({ scope: `project:${p.project_id}`, name: p.name, returnTo, openDialog, toast, openSession });
  }

  function projectMenu(btn, p) {
    popupMenu(btn, [
      { id: "rename", ico: "edit", label: t("Rename"), run: () => newProjectDialog({ project: p, returnTo: btn }), keepFocus: true },
      { id: "pin", ico: "pin", label: p.pinned ? t("Unpin") : t("Pin to top"),
        run: () => patchProject(p, { pinned: !p.pinned }, p.pinned ? t("Project unpinned") : t("Project pinned")) },
      { id: "archive", ico: "archive", label: p.archived ? t("Unarchive") : t("Archive"),
        run: () => (p.archived ? patchProject(p, { archived: false }, t("Project moved back to the list")) : archiveProject(p)) },
      { id: "export", ico: "download", label: t("Export…"), run: () => exportProject(p, btn), keepFocus: true },
      { divider: true },
      { id: "delete", ico: "trash", label: t("Delete…"), danger: true, run: () => deleteDialog(p, btn), keepFocus: true },
    ]);
  }

  /** New project, or rename / recolour one (`project`). */
  function newProjectDialog({ project = null, returnTo = null } = {}) {
    let color = project?.color || "em";
    let nameInput = null;
    let errEl = null;
    const editing = Boolean(project);
    const submit = async () => {
      const name = nameInput.value.replace(/\s+/g, " ").trim();
      if (!name) {
        errEl.textContent = t("Give the project a name.");
        errEl.hidden = false;
        nameInput.setAttribute("aria-invalid", "true");
        nameInput.focus();
        return false;
      }
      try {
        const res = await apiFetch(editing ? `/api/projects/${encodeURIComponent(project.project_id)}` : "/api/projects", {
          method: editing ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, color }),
        });
        if (!res.ok) throw new Error(await errorMessage(res));
        const saved = (await res.json()).project;
        if (editing) {
          toast(t("Project renamed"));
          await refresh();
        } else {
          toast(`${t("Project created")}: ${saved.name}`);
          await refresh();
          dlg.close();
          openProject(saved.project_id);
        }
        return true;
      } catch (exc) {
        errEl.textContent = `${t(editing ? "Could not update the project:" : "Could not create the project:")} ${exc.message || ""}`;
        errEl.hidden = false;
        return false;
      }
    };
    const dlg = openDialog({
      title: editing ? t("Rename the project") : t("New project"),
      returnTo,
      initial: () => nameInput,
      className: "pdlg-project",
      build: (body) => {
        body.innerHTML = `
          <label class="pdlg-label" for="projNameInput"></label>
          <input id="projNameInput" class="pdlg-input" type="text" maxlength="${NAME_MAX}" autocomplete="off" />
          <div class="pdlg-label" id="projColorLabel"></div>
          <div class="proj-swatches" role="group" aria-labelledby="projColorLabel"></div>
          <p class="pdlg-error" role="alert" hidden></p>
          ${editing ? "" : `<p class="pdlg-note">${icon("chat", 14)}<span></span></p>`}`;
        body.querySelector("label").textContent = t("Name");
        body.querySelector("#projColorLabel").textContent = t("Colour and initial");
        nameInput = body.querySelector("input");
        nameInput.value = project?.name || "";
        nameInput.placeholder = t("For example: New kitchen");
        errEl = body.querySelector(".pdlg-error");
        if (!editing) body.querySelector(".pdlg-note span").textContent = t("Existing chats are added later, from their ⋯ menu: Move to project…");
        const sw = body.querySelector(".proj-swatches");
        const drawSwatches = () => {
          const letter = projectInitial(nameInput.value || project?.name || "", "");
          sw.innerHTML = "";
          PROJECT_COLORS.forEach(([c, label]) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = `proj-tile proj-swatch pc-${c}` + (c === color ? " on" : "");
            b.dataset.color = c;
            b.textContent = letter;
            b.setAttribute("aria-pressed", String(c === color));
            b.setAttribute("aria-label", t(label));
            b.title = t(label);
            b.addEventListener("click", () => {
              color = c;
              sw.querySelectorAll(".proj-swatch").forEach((x) => {
                x.classList.toggle("on", x.dataset.color === c);
                x.setAttribute("aria-pressed", String(x.dataset.color === c));
              });
            });
            sw.appendChild(b);
          });
        };
        drawSwatches();
        nameInput.addEventListener("input", () => {
          nameInput.removeAttribute("aria-invalid");
          errEl.hidden = true;
          const letter = projectInitial(nameInput.value, "");
          sw.querySelectorAll(".proj-swatch").forEach((x) => { x.textContent = letter; });
        });
        nameInput.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            dlg.el.querySelector('[data-action="save"]')?.click();
          }
        });
      },
      actions: [
        { id: "cancel", label: t("Cancel") },
        { id: "save", label: editing ? t("Save") : t("Create project"), kind: "primary", run: async () => {
          const ok = await submit();
          return editing ? ok : false; // a new project closes itself before opening its home
        } },
      ],
    });
    return dlg;
  }

  function deleteDialog(p, returnTo) {
    let alsoChats = false;
    const n = Number(p.chat_count) || 0;
    openDialog({
      title: `${t("Delete the project")} «${p.name}»?`,
      returnTo,
      className: "pdlg-delete",
      build: (body) => {
        body.innerHTML = `
          <fieldset class="pdlg-choices"><legend class="pdlg-label"></legend>
            <label class="pdlg-choice"><input type="radio" name="projDelChats" value="keep" checked />
              <span><strong></strong><small></small></span></label>
            <label class="pdlg-choice danger"><input type="radio" name="projDelChats" value="delete" />
              <span><strong></strong><small></small></span></label>
          </fieldset>`;
        body.querySelector("legend").textContent = t("What happens to its chats?");
        const [keep, del] = body.querySelectorAll(".pdlg-choice");
        keep.querySelector("strong").textContent = n === 1 ? t("Keep its chat") : t(`Keep its ${n} chats`);
        keep.querySelector("small").textContent = t("They go back to Chats without a project.");
        del.querySelector("strong").textContent = n === 1 ? t("Also delete its chat") : t(`Also delete its ${n} chats`);
        del.querySelector("small").textContent = t("This cannot be undone.");
        body.querySelectorAll('input[name="projDelChats"]').forEach((r) => r.addEventListener("change", () => {
          alsoChats = r.value === "delete" && r.checked;
        }));
        if (!n) body.querySelector("fieldset").hidden = true;
      },
      // no chats: the choice is hidden, so focus goes to the dialog's first control instead
      initial: () => (n ? document.querySelector('.pdlg input[name="projDelChats"][value="keep"]') : null),
      actions: [
        { id: "cancel", label: t("Cancel") },
        { id: "delete", label: t("Delete"), kind: "danger", run: async () => {
          try {
            const res = await apiFetch(`/api/projects/${encodeURIComponent(p.project_id)}?chats=${alsoChats ? "delete" : "keep"}`, { method: "DELETE" });
            if (!res.ok) throw new Error(await errorMessage(res));
            const data = await res.json();
            const gone = new Set(data.deleted_sessions || []);
            toast(alsoChats ? t("Project and its chats deleted") : t("Project deleted: its chats are kept"));
            const wasHome = state.view === "project" && state.viewProjectId === p.project_id;
            if (state.chatProjectId === p.project_id) state.chatProjectId = null;
            if (pendingProject(state.sessionId) === p.project_id) state.newChatProject = null;
            renderChip();
            if (gone.has(state.sessionId)) await newChat({ projectId: null, force: true });
            if (wasHome) await openList({ focus: true });
            await getSessionList()?.load();
            await refresh();
            return true;
          } catch (exc) {
            toast(`${t("Could not delete the project:")} ${exc.message || ""}`);
            return false;
          }
        } },
      ],
    });
  }

  // ---- move a chat ----
  /** "Move to project…" from a chat's ⋯ menu: a list of projects with "No project" first. */
  function moveChat(s, { returnTo = null } = {}) {
    let target = s.project_id && byId(s.project_id) ? s.project_id : "";
    const options = [["", t("No project"), null], ...state.projects.map((p) => [p.project_id, p.name, p])];
    if (s.project_id && !state.projects.some((p) => p.project_id === s.project_id) && byId(s.project_id)) {
      const p = byId(s.project_id);
      options.push([p.project_id, `${p.name} (${t("archived")})`, p]);
    }
    openDialog({
      title: t("Move to project"),
      returnTo,
      className: "pdlg-move",
      initial: () => document.querySelector(".pdlg-move input:checked"),
      build: (body) => {
        body.innerHTML = `<p class="pdlg-sub" data-no-i18n></p><fieldset class="pdlg-choices"><legend class="sr-only"></legend></fieldset>`;
        body.querySelector(".pdlg-sub").textContent = s.title;
        body.querySelector("legend").textContent = t("Project");
        const fs = body.querySelector("fieldset");
        options.forEach(([pid, label, p]) => {
          const row = document.createElement("label");
          row.className = "pdlg-choice";
          row.innerHTML = `<input type="radio" name="moveProj" />${p ? tile(p) : `<span class="proj-tile pc-none" aria-hidden="true">${icon("chat", 14)}</span>`}<span class="pdlg-choice-name" ${p ? "data-no-i18n" : ""}></span>`;
          const input = row.querySelector("input");
          input.value = pid;
          input.checked = pid === target;
          input.addEventListener("change", () => { if (input.checked) target = pid; });
          row.querySelector(".pdlg-choice-name").textContent = label;
          fs.appendChild(row);
        });
        if (!state.projects.length) {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "pdlg-link";
          b.textContent = t("New project…");
          b.addEventListener("click", () => {
            document.querySelector(".pdlg-move")?.closest(".pdlg-backdrop")?.querySelector(".pdlg-x")?.click();
            newProjectDialog({ returnTo });
          });
          body.appendChild(b);
        }
      },
      actions: [
        { id: "cancel", label: t("Cancel") },
        { id: "move", label: t("Move"), kind: "primary", run: async () => {
          const from = s.project_id && byId(s.project_id) ? s.project_id : "";
          if (target === from) return true;
          try {
            const res = await apiFetch(`/api/sessions/${encodeURIComponent(s.session_id)}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ project_id: target || null }),
            });
            if (!res.ok) throw new Error(await errorMessage(res));
            const name = target ? byId(target)?.name || "" : "";
            toast(target ? `${t("Chat moved to")} ${name}` : t("Chat moved out of the project"));
            if (s.session_id === state.sessionId) state.chatProjectId = target || null;
            s.project_id = target || null;
            await getSessionList()?.load();
            await refresh();
            renderCrumb();
            // the row it was in may be gone: the focus goes to where the chat is now listed
            setTimeout(() => {
              const sid = CSS.escape(s.session_id);
              const there = document.querySelector(`.session-item[data-sid="${sid}"] .session-more`)
                || document.querySelector(`.proj-sub-chat[data-sid="${sid}"]`)
                || (target && document.querySelector(`.proj-row[data-pid="${CSS.escape(target)}"] .proj-open`));
              if (there && there.getClientRects().length) there.focus({ preventScroll: false });
            }, 0);
            return true;
          } catch (exc) {
            toast(`${t("Could not move the chat:")} ${exc.message || ""}`);
            return false;
          }
        } },
      ],
    });
  }

  window.addEventListener("lm:projects-changed", () => refresh());
  // "Add to project" in the Library viewer, a code agent run filed: the open home re-reads its items
  window.addEventListener("lm:project-items-changed", (e) => {
    const pid = e.detail?.projectId;
    if (state.view === "project" && state.viewProjectId && (!pid || pid === state.viewProjectId)) loadHomeItems(state.viewProjectId);
  });

  return {
    refresh, renderNav, openList, openProject, moveChat, newProjectDialog, makeVariant,
    onNewChat, onChatOpened, onEmptyState, pendingProject, settled, confirm, exportProject,
    topbarTitle, renderChip, renderCrumb, byId, chatProject,
  };
}
