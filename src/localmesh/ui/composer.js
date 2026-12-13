// The composer's building blocks (#141): a keyboard-accessible menu button and the per-chat draft.
//
// bindMenu: a button with aria-expanded opens a role="menu" popover; arrow keys / Home / End move between the
// visible menu items, Esc (or Tab, or a click outside) closes it and Esc gives the focus back to the button.
// Drafts: the text typed in a chat is kept in localStorage["lm_draft:<sessionId>"] (debounced) and comes back when
// that chat is opened again; sending clears it. localStorage can be full or blocked (private mode): every access is
// guarded and a failure only means the draft is not kept.

const ITEM_SELECTOR = '[role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]';

/** Wire a menu button to its popover. Returns { open, close, isOpen }. */
export function bindMenu(btn, menu, { onOpen, onClose } = {}) {
  const items = () => [...menu.querySelectorAll(ITEM_SELECTOR)].filter((el) => el.offsetParent !== null && !el.disabled);
  const isOpen = () => menu.classList.contains("open");
  const focusAt = (i) => {
    const list = items();
    if (!list.length) return;
    list[(i + list.length) % list.length].focus();
  };
  function open(focusFirst = true) {
    if (isOpen()) return;
    onOpen?.();
    menu.classList.add("open");
    btn.setAttribute("aria-expanded", "true");
    btn.classList.add("active");
    items().forEach((el) => { el.tabIndex = -1; });
    if (focusFirst) focusAt(0);
  }
  function close(returnFocus = false) {
    if (!isOpen()) return;
    menu.classList.remove("open");
    btn.setAttribute("aria-expanded", "false");
    btn.classList.remove("active");
    onClose?.();
    if (returnFocus) btn.focus();
  }
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (isOpen()) close(false);
    // a pointer click opens without moving the focus ring into the menu; the keyboard (Enter/Space) does
    else open(e.detail === 0);
  });
  btn.addEventListener("keydown", (e) => {
    // opened with a pointer, the focus stayed on the button: Esc closes from here too
    if (e.key === "Escape" && isOpen()) {
      e.preventDefault();
      e.stopPropagation();
      close(true);
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      open(false);
      focusAt(e.key === "ArrowDown" ? 0 : -1);
    }
  });
  menu.addEventListener("keydown", (e) => {
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); focusAt(i + 1); }
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); focusAt(i < 0 ? -1 : i - 1); }
    else if (e.key === "Home") { e.preventDefault(); focusAt(0); }
    else if (e.key === "End") { e.preventDefault(); focusAt(-1); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
    else if (e.key === "Tab") close(false);
  });
  document.addEventListener("click", (e) => {
    if (isOpen() && !menu.contains(e.target) && !btn.contains(e.target)) close(false);
  });
  return { open, close, isOpen };
}

const DRAFT_PREFIX = "lm_draft:";
const MAX_DRAFTS = 40;

function readDraft(sid) {
  try {
    const raw = localStorage.getItem(DRAFT_PREFIX + sid);
    if (!raw) return "";
    const v = JSON.parse(raw);
    return typeof v?.text === "string" ? v.text : "";
  } catch (_) {
    return "";
  }
}

function writeDraft(sid, text) {
  try {
    if (!text.trim()) {
      localStorage.removeItem(DRAFT_PREFIX + sid);
      return;
    }
    localStorage.setItem(DRAFT_PREFIX + sid, JSON.stringify({ text, at: Date.now() }));
    pruneDrafts();
  } catch (_) {
    // storage full or blocked: the draft is simply not kept
  }
}

/** Keep the newest MAX_DRAFTS drafts: a chat that was never sent (a new chat left behind) must not pile up. */
function pruneDrafts() {
  const all = [];
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (!k || !k.startsWith(DRAFT_PREFIX)) continue;
    let at = 0;
    try { at = Number(JSON.parse(localStorage.getItem(k))?.at) || 0; } catch (_) { /* unreadable: oldest */ }
    all.push([k, at]);
  }
  if (all.length <= MAX_DRAFTS) return;
  all.sort((a, b) => a[1] - b[1]).slice(0, all.length - MAX_DRAFTS).forEach(([k]) => localStorage.removeItem(k));
}

/**
 * Per-chat drafts for one textarea. `switchTo(sid)` saves the text under the chat it was typed in and shows the
 * draft of `sid` (with `keepTyped`, text already in the box stays and moves to `sid`: what was typed while the page
 * was still opening the last chat); `clear()` forgets the open chat's draft (after a send); `forget(sid)` drops a
 * deleted chat's draft without saving the box first; `has(sid)` tells whether a chat has one.
 */
export function createDrafts(input, initialSid, { delay = 400, onRestore, onType } = {}) {
  let sid = initialSid;
  let timer = null;
  const flush = () => {
    clearTimeout(timer);
    timer = null;
    if (sid) writeDraft(sid, input.value);
  };
  input.addEventListener("input", () => {
    onType?.(sid, input.value);
    clearTimeout(timer);
    timer = setTimeout(flush, delay);
  });
  window.addEventListener("pagehide", flush);
  return {
    flush,
    switchTo(next, { keepTyped = false } = {}) {
      if (next === sid) return;
      flush();
      const typed = input.value;
      if (keepTyped && typed.trim()) {
        if (sid) writeDraft(sid, "");
        sid = next;
        writeDraft(sid, typed);
        return;
      }
      sid = next;
      input.value = readDraft(sid);
      onRestore?.();
    },
    forget(target) {
      if (!target) return;
      if (target === sid) {
        clearTimeout(timer);
        timer = null;
        input.value = "";
        onRestore?.();
      }
      writeDraft(target, "");
    },
    has(target) {
      return Boolean(target && readDraft(target).trim());
    },
    clear() {
      clearTimeout(timer);
      timer = null;
      if (sid) writeDraft(sid, "");
    },
    get sessionId() { return sid; },
  };
}
