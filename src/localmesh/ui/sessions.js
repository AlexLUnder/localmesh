// The chat list in the sidebar: pages of chats (pinned first, more on scroll), full-text search over every
// chat on the server (titles and messages, with snippets), an "Archived" section at the bottom, and a ⋯ menu
// on each chat (rename, pin, move to project, make a variant, archive, delete).
//
// Projects (#152): the list shows the chats with no project, under the Projects section that projects.js draws
// at its top (`renderTop`). Search and the archive still list every chat, with the project as a tag. The project
// home draws its own chats with `row()`, so they get the same ⋯ menu and inline rename.
import { apiFetch, errorMessage } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { icon } from "/assets/icons.js";
import { state } from "/assets/state.js";

const PAGE = 50;
const SEARCH_DEBOUNCE_MS = 250;
// snippet markers sent by the server (storage/db.py MARK_OPEN / MARK_CLOSE): <mark> once the text is escaped
const MARK_OPEN = "";
const MARK_CLOSE = "";

/** Escaped text with the server's match markers turned into <mark> (unpaired markers dropped). */
export function markedHtml(text) {
  const parts = String(text || "").split(/([])/);
  let open = false;
  let out = "";
  for (const p of parts) {
    if (p === MARK_OPEN) {
      if (!open) out += "<mark>";
      open = true;
    } else if (p === MARK_CLOSE) {
      if (open) out += "</mark>";
      open = false;
    } else out += escapeHtml(p);
  }
  return open ? out + "</mark>" : out;
}

function shortDate(iso) {
  const d = new Date(iso || "");
  if (Number.isNaN(d.getTime())) return "";
  const sameYear = d.getFullYear() === new Date().getFullYear();
  return d.toLocaleDateString([], sameYear ? { day: "numeric", month: "short" } : { day: "numeric", month: "short", year: "numeric" });
}

export function initSessionList({ listEl, searchEl, openSession, deleteSession, toast, renderTop = null, moveSession = null, variantSession = null, onLoaded = null }) {
  const lists = {
    main: { items: [], cursor: null, loading: false },
    archived: { items: [], cursor: null, loading: false },
  };
  let showArchived = false;
  let query = "";
  let results = null; // search results, null when not searching
  let searchTimer = 0;
  let searchSeq = 0;
  let renaming = null; // session_id being renamed
  let menu = null; // { el, btn, s, root }
  // other places that draw chat rows with row() (the project home): redrawn with the list
  const views = new Map(); // container -> rerender()
  // the list is reloaded after every turn (loadSessions): while a rename or the ⋯ menu is open the rebuild waits
  // until it closes, so the text being typed, the half-done rename and the focus are not lost
  let pendingRender = false;

  function renderWhenIdle() {
    if (renaming || menu) {
      pendingRender = true;
      return;
    }
    pendingRender = false;
    render();
  }

  function focusMore(sid, root = listEl) {
    const sel = `.session-item[data-sid="${CSS.escape(sid)}"] .session-more`;
    (root.isConnected ? root.querySelector(sel) : null)?.focus() ?? listEl.querySelector(sel)?.focus();
  }

  const observer = "IntersectionObserver" in window
    ? new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) loadMore(e.target.dataset.list); });
    }, { root: listEl, rootMargin: "120px" })
    : null;

  async function fetchPage(which, before, limit = PAGE) {
    const params = new URLSearchParams({ limit: String(limit), archived: which === "archived" ? "1" : "0" });
    if (which === "main") params.set("project", "none"); // the chats in a project are listed under it
    if (before) params.set("before", before);
    const res = await apiFetch(`/api/sessions?${params}`);
    if (!res.ok) throw new Error(await errorMessage(res));
    return res.json();
  }

  /** Reload the first page(s) of the list: as many chats as are shown now, so a refresh does not drop pages. */
  async function load() {
    try {
      const want = (l) => Math.min(200, Math.max(PAGE, l.items.length));
      const [data, recent] = await Promise.all([
        fetchPage("main", null, want(lists.main)),
        // the latest chats of any project: Home "Recent" and the open chat's title follow them too
        apiFetch(`/api/sessions?limit=12`).then((r) => (r.ok ? r.json() : { sessions: [] })).catch(() => ({ sessions: [] })),
      ]);
      lists.main.items = data.sessions || [];
      lists.main.cursor = data.next_cursor || null;
      state.recentSessions = recent.sessions || [];
      if (showArchived) {
        const arch = await fetchPage("archived", null, want(lists.archived));
        lists.archived.items = arch.sessions || [];
        lists.archived.cursor = arch.next_cursor || null;
      }
      syncAll();
      if (query) runSearch(query); // open search results follow too (a chat deleted, renamed, a new turn)
      else renderWhenIdle();
      onLoaded?.();
    } catch (_) {}
  }

  /** state.allSessions: the listed chats with no project plus the latest chats of any project. */
  function syncAll() {
    const seen = new Set();
    state.allSessions = [...lists.main.items, ...(state.recentSessions || [])].filter((s) => {
      if (seen.has(s.session_id)) return false;
      seen.add(s.session_id);
      return true;
    });
  }

  async function loadMore(which) {
    const l = lists[which];
    if (!l || l.loading || !l.cursor || results) return;
    l.loading = true;
    try {
      const data = await fetchPage(which, l.cursor);
      const seen = new Set(l.items.map((s) => s.session_id));
      l.items = l.items.concat((data.sessions || []).filter((s) => !seen.has(s.session_id)));
      l.cursor = data.next_cursor || null;
      if (which === "main") syncAll();
      renderWhenIdle();
    } catch (_) {
      // the button stays: the next scroll or click tries again
    } finally {
      l.loading = false;
    }
  }

  // ---- search: debounced, on the server ----
  async function runSearch(q) {
    const seq = ++searchSeq;
    try {
      const res = await apiFetch(`/api/sessions/search?${new URLSearchParams({ q, limit: "30" })}`);
      if (!res.ok) throw new Error(await errorMessage(res));
      const data = await res.json();
      if (seq !== searchSeq || q !== query) return; // a newer search went out
      results = data.results || [];
    } catch (exc) {
      if (seq !== searchSeq) return;
      results = [];
      if (renaming || menu) return;
      listEl.innerHTML = `<div class="session-note">${escapeHtml(t("Search failed:"))} ${escapeHtml(exc.message || "")}</div>`;
      return;
    }
    renderWhenIdle();
  }

  searchEl.addEventListener("input", () => {
    clearTimeout(searchTimer);
    query = searchEl.value.trim();
    if (!query) {
      searchSeq++;
      results = null;
      render();
      return;
    }
    searchTimer = setTimeout(() => runSearch(query), SEARCH_DEBOUNCE_MS);
  });
  searchEl.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && searchEl.value) {
      e.preventDefault();
      searchEl.value = "";
      searchEl.dispatchEvent(new Event("input"));
    }
  });

  // ---- rendering ----
  function note(text) {
    const el = document.createElement("div");
    el.className = "session-note";
    el.textContent = text;
    return el;
  }

  function sessionRow(s, { root = listEl } = {}) {
    const row = document.createElement("div");
    row.className = "session-item" + (s.session_id === state.sessionId ? " active" : "") + (s.pinned ? " pinned" : "");
    row.dataset.sid = s.session_id;
    if (renaming === s.session_id) {
      row.classList.add("renaming");
      row.innerHTML = `<input class="session-rename" type="text" maxlength="64" />`;
      const input = row.querySelector("input");
      input.value = s.title;
      input.setAttribute("aria-label", t("Chat title"));
      let done = false;
      const finish = async (save) => {
        if (done) return;
        done = true;
        renaming = null;
        const title = input.value.trim();
        if (save && title && title !== s.title) await patch(s, { title }, t("Chat renamed"), root);
        else render(); // redraws the other containers (the project home) too
        focusMore(s.session_id, root);
      };
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); finish(true); }
        else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); finish(false); }
      });
      input.addEventListener("blur", () => finish(true));
      input.addEventListener("click", (e) => e.stopPropagation());
      requestAnimationFrame(() => { input.focus(); input.select(); });
      return row;
    }
    row.innerHTML = `
      <button class="session-open" type="button">
        ${s.pinned ? `<span class="session-pin">${icon("pin", 12)}</span>` : ""}
        <span class="session-title"></span>
      </button>
      ${root === listEl ? `<span class="session-count">${Number(s.message_count) || 0}</span>` : `<span class="session-date">${escapeHtml(shortDate(s.updated_at))}</span>`}
      <button class="session-more" type="button" aria-haspopup="menu" aria-expanded="false">${icon("more", 15)}</button>
    `;
    const title = row.querySelector(".session-title");
    title.textContent = s.title;
    title.title = s.title;
    if (s.pinned) row.querySelector(".session-pin").setAttribute("aria-label", t("Pinned"));
    row.querySelector(".session-more").setAttribute("aria-label", `${t("Chat options")}: ${s.title}`);
    row.querySelector(".session-more").title = t("Chat options");
    row.addEventListener("click", () => openSession(s.session_id));
    row.querySelector(".session-more").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleMenu(e.currentTarget, s, root);
    });
    return row;
  }

  function resultRow(r) {
    const row = document.createElement("div");
    row.className = "session-item search-hit" + (r.session_id === state.sessionId ? " active" : "");
    row.dataset.sid = r.session_id;
    row.innerHTML = `
      <button class="session-open" type="button">
        <span class="session-hit-top">
          <span class="session-title">${markedHtml(r.title_marked || r.title)}</span>
          <span class="session-date">${escapeHtml(shortDate(r.updated_at))}</span>
        </span>
        ${r.snippet ? `<span class="session-snippet" data-no-i18n>${markedHtml(r.snippet)}</span>` : ""}
      </button>
    `;
    if (r.project_name) {
      const tag = document.createElement("span");
      tag.className = "session-badge session-proj";
      tag.setAttribute("data-no-i18n", "");
      tag.textContent = r.project_name;
      tag.title = `${t("Project")}: ${r.project_name}`;
      row.querySelector(".session-hit-top").appendChild(tag);
    }
    if (r.archived) row.querySelector(".session-hit-top").insertAdjacentHTML("beforeend", `<span class="session-badge">${escapeHtml(t("Archived"))}</span>`);
    row.addEventListener("click", () => openSession(r.session_id, { messageIndex: r.message_index }));
    return row;
  }

  function moreButton(which) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "session-load-more";
    btn.dataset.list = which;
    btn.textContent = t("Load more");
    btn.addEventListener("click", () => loadMore(which));
    observer?.observe(btn);
    return btn;
  }

  function render() {
    pendingRender = false;
    closeMenu(false);
    observer?.disconnect();
    const keepScroll = listEl.scrollTop;
    listEl.innerHTML = "";
    if (results) {
      if (!results.length) listEl.appendChild(note(t("No chats match your search.")));
      results.forEach((r) => listEl.appendChild(resultRow(r)));
      return;
    }
    renderTop?.(listEl);
    const main = lists.main;
    if (!main.items.length) listEl.appendChild(note(renderTop ? t("No chats without a project.") : t("No conversations yet.")));
    main.items.forEach((s) => listEl.appendChild(sessionRow(s)));
    if (main.cursor) listEl.appendChild(moreButton("main"));

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "session-archive-toggle";
    toggle.setAttribute("aria-expanded", String(showArchived));
    toggle.innerHTML = `${icon("archive", 14)}<span></span><span class="session-chevron">${showArchived ? "▾" : "▸"}</span>`;
    toggle.querySelector("span").textContent = t("Archived");
    toggle.addEventListener("click", async () => {
      showArchived = !showArchived;
      if (showArchived) {
        try {
          const data = await fetchPage("archived", null);
          lists.archived.items = data.sessions || [];
          lists.archived.cursor = data.next_cursor || null;
        } catch (_) {}
      }
      render();
      const tgl = listEl.querySelector(".session-archive-toggle");
      tgl?.focus();
      if (showArchived) tgl?.nextElementSibling?.scrollIntoView({ block: "nearest" }); // show what opened
    });
    listEl.appendChild(toggle);
    if (showArchived) {
      const arch = lists.archived;
      if (!arch.items.length) listEl.appendChild(note(t("No archived chats.")));
      arch.items.forEach((s) => listEl.appendChild(sessionRow(s)));
      if (arch.cursor) listEl.appendChild(moreButton("archived"));
    }
    listEl.scrollTop = keepScroll;
    // a snapshot: a redraw registers its container again (a Map visits entries added while it is iterated)
    [...views].forEach(([root, redraw]) => { if (root.isConnected) redraw(); else views.delete(root); });
  }

  // ---- changes ----
  async function patch(s, body, okText, root = listEl) {
    try {
      const res = await apiFetch(`/api/sessions/${encodeURIComponent(s.session_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await errorMessage(res));
      announce(okText);
    } catch (exc) {
      announce(`${t("Could not update the chat:")} ${exc.message || ""}`);
    }
    await load();
    if (!document.activeElement || document.activeElement === document.body) focusMore(s.session_id, root);
  }

  function announce(text) {
    toast(text); // the toast area is the page's polite live region
  }

  // ---- the ⋯ menu ----
  function closeMenu(returnFocus = true) {
    if (!menu) return;
    const { el, btn, root } = menu;
    menu = null;
    el.remove();
    btn.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onOutside, true);
    window.removeEventListener("resize", onResize);
    listEl.removeEventListener("scroll", onResize);
    const sid = btn.closest(".session-item")?.dataset.sid || "";
    if (pendingRender && !renaming) renderWhenIdle(); // a reload came while the menu was open
    if (returnFocus) {
      if (btn.isConnected) btn.focus();
      else if (sid) focusMore(sid, root);
    }
  }
  const onOutside = (e) => { if (menu && !menu.el.contains(e.target) && e.target.closest(".session-more") !== menu.btn) closeMenu(false); };
  const onResize = () => closeMenu(false);

  function toggleMenu(btn, s, root = listEl) {
    if (menu && menu.btn === btn) { closeMenu(); return; }
    closeMenu(false);
    const el = document.createElement("div");
    el.className = "session-menu";
    el.setAttribute("role", "menu");
    const items = [
      ["edit", t("Rename"), () => { renaming = s.session_id; render(); }],
      ["pin", s.pinned ? t("Unpin") : t("Pin"), () => patch(s, { pinned: !s.pinned }, s.pinned ? t("Chat unpinned") : t("Chat pinned"), root)],
      ...(moveSession ? [["folder", t("Move to project…"), () => moveSession(s, { returnTo: btn.isConnected ? btn : null })]] : []),
      ...(variantSession ? [["copy", t("Make a variant"), () => variantSession(s)]] : []),
      ["archive", s.archived ? t("Unarchive") : t("Archive"), () => patch(s, { archived: !s.archived }, s.archived ? t("Chat moved back to the list") : t("Chat archived"), root)],
      ["trash", t("Delete"), () => deleteSession(s)],
    ];
    items.forEach(([ico, label, run], idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "menuitem");
      b.tabIndex = idx === 0 ? 0 : -1;
      b.className = "session-menu-item" + (ico === "trash" ? " danger" : "");
      b.dataset.action = ico;
      b.innerHTML = `${icon(ico, 14)}<span></span>`;
      b.querySelector("span").textContent = label;
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        closeMenu(ico !== "edit" && ico !== "folder");
        run();
      });
      el.appendChild(b);
    });
    el.addEventListener("keydown", (e) => {
      const btns = [...el.querySelectorAll(".session-menu-item")];
      const i = btns.indexOf(document.activeElement);
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeMenu(); }
      else if (e.key === "ArrowDown") { e.preventDefault(); btns[(i + 1) % btns.length].focus(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); btns[(i - 1 + btns.length) % btns.length].focus(); }
      else if (e.key === "Home") { e.preventDefault(); btns[0].focus(); }
      else if (e.key === "End") { e.preventDefault(); btns[btns.length - 1].focus(); }
      else if (e.key === "Tab") closeMenu(false);
    });
    document.body.appendChild(el);
    // fixed position next to the button, flipped up near the bottom of the screen and kept on screen
    const r = btn.getBoundingClientRect();
    const mw = el.offsetWidth;
    const mh = el.offsetHeight;
    const left = Math.max(8, Math.min(r.right - mw, window.innerWidth - mw - 8));
    const top = r.bottom + 4 + mh > window.innerHeight - 8 ? Math.max(8, r.top - mh - 4) : r.bottom + 4;
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
    btn.setAttribute("aria-expanded", "true");
    menu = { el, btn, s, root };
    document.addEventListener("pointerdown", onOutside, true);
    window.addEventListener("resize", onResize);
    listEl.addEventListener("scroll", onResize);
    el.querySelector(".session-menu-item").focus();
  }

  // other parts of the page (and tests) can ask for a reload without holding this module
  window.addEventListener("lm:sessions-changed", () => load());

  /** A chat row with the ⋯ menu for another container (the project home); `rerender` redraws that container. */
  function row(s, { container, rerender }) {
    if (container && rerender) views.set(container, rerender);
    return sessionRow(s, { root: container || listEl });
  }

  // renderWhenIdle: a redraw that waits while the ⋯ menu or a rename is open (projects.js after its reload)
  return { load, render, renderWhenIdle, closeMenu, row, focusMore };
}
