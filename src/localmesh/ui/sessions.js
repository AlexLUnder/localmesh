// The chat list in the sidebar: pages of chats (pinned first, more on scroll), full-text search over every
// chat on the server (titles and messages, with snippets), an "Archived" section at the bottom, and a ⋯ menu
// on each chat (rename, pin, archive, delete).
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

export function initSessionList({ listEl, searchEl, openSession, deleteSession, toast }) {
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
  let menu = null; // { el, btn, s }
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

  function focusMore(sid) {
    listEl.querySelector(`.session-item[data-sid="${CSS.escape(sid)}"] .session-more`)?.focus();
  }

  const observer = "IntersectionObserver" in window
    ? new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) loadMore(e.target.dataset.list); });
    }, { root: listEl, rootMargin: "120px" })
    : null;

  async function fetchPage(which, before, limit = PAGE) {
    const params = new URLSearchParams({ limit: String(limit), archived: which === "archived" ? "1" : "0" });
    if (before) params.set("before", before);
    const res = await apiFetch(`/api/sessions?${params}`);
    if (!res.ok) throw new Error(await errorMessage(res));
    return res.json();
  }

  /** Reload the first page(s) of the list: as many chats as are shown now, so a refresh does not drop pages. */
  async function load() {
    try {
      const want = (l) => Math.min(200, Math.max(PAGE, l.items.length));
      const data = await fetchPage("main", null, want(lists.main));
      lists.main.items = data.sessions || [];
      lists.main.cursor = data.next_cursor || null;
      if (showArchived) {
        const arch = await fetchPage("archived", null, want(lists.archived));
        lists.archived.items = arch.sessions || [];
        lists.archived.cursor = arch.next_cursor || null;
      }
      state.allSessions = lists.main.items;
      if (query) runSearch(query); // open search results follow too (a chat deleted, renamed, a new turn)
      else renderWhenIdle();
    } catch (_) {}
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
      if (which === "main") state.allSessions = l.items;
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

  function sessionRow(s) {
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
        if (save && title && title !== s.title) await patch(s, { title }, t("Chat renamed"));
        else render();
        focusMore(s.session_id);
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
      <span class="session-count">${Number(s.message_count) || 0}</span>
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
      toggleMenu(e.currentTarget, s);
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
    const main = lists.main;
    if (!main.items.length) listEl.appendChild(note(t("No conversations yet.")));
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
  }

  // ---- changes ----
  async function patch(s, body, okText) {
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
    if (!document.activeElement || document.activeElement === document.body) focusMore(s.session_id);
  }

  function announce(text) {
    toast(text); // the toast area is the page's polite live region
  }

  // ---- the ⋯ menu ----
  function closeMenu(returnFocus = true) {
    if (!menu) return;
    const { el, btn } = menu;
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
      else if (sid) focusMore(sid);
    }
  }
  const onOutside = (e) => { if (menu && !menu.el.contains(e.target) && e.target.closest(".session-more") !== menu.btn) closeMenu(false); };
  const onResize = () => closeMenu(false);

  function toggleMenu(btn, s) {
    if (menu && menu.btn === btn) { closeMenu(); return; }
    closeMenu(false);
    const el = document.createElement("div");
    el.className = "session-menu";
    el.setAttribute("role", "menu");
    const items = [
      ["edit", t("Rename"), () => { renaming = s.session_id; render(); }],
      ["pin", s.pinned ? t("Unpin") : t("Pin"), () => patch(s, { pinned: !s.pinned }, s.pinned ? t("Chat unpinned") : t("Chat pinned"))],
      ["archive", s.archived ? t("Unarchive") : t("Archive"), () => patch(s, { archived: !s.archived }, s.archived ? t("Chat moved back to the list") : t("Chat archived"))],
      ["trash", t("Delete"), () => deleteSession(s)],
    ];
    items.forEach(([ico, label, run], idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "menuitem");
      b.tabIndex = idx === 0 ? 0 : -1;
      b.className = "session-menu-item" + (ico === "trash" ? " danger" : "");
      b.innerHTML = `${icon(ico, 14)}<span></span>`;
      b.querySelector("span").textContent = label;
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        closeMenu(ico !== "edit");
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
    menu = { el, btn, s };
    document.addEventListener("pointerdown", onOutside, true);
    window.addEventListener("resize", onResize);
    listEl.addEventListener("scroll", onResize);
    el.querySelector(".session-menu-item").focus();
  }

  // other parts of the page (and tests) can ask for a reload without holding this module
  window.addEventListener("lm:sessions-changed", () => load());

  return { load, render, closeMenu };
}
