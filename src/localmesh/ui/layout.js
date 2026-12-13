// Layout and accessibility helpers shared by the shell (D7, issues #142 / #143).
//
// * Breakpoints: cover < 600 px, opened 600-1023 px (bottom navigation, Canvas as a sheet), desktop >= 1024 px.
// * trapFocus(): dialogs, the chat drawer and the Canvas sheet keep Tab inside and give the focus back on close.
// * announce(): the one polite live region (#liveRegion) for status changes.
// * initSplit(): the desktop chat/Canvas split handle (drag, arrow keys, double click resets; kept per device).

export const DESKTOP_MIN = 1024;
export const COVER_MAX = 599;
const desktopMq = window.matchMedia(`(min-width: ${DESKTOP_MIN}px)`);

/** True from 1024 px up: sidebar + chat, Canvas side by side. */
export function isDesktop() {
  return desktopMq.matches;
}

/** Runs fn(isDesktop) whenever the layout crosses 1024 px. */
export function onLayoutChange(fn) {
  const cb = () => fn(desktopMq.matches);
  if (desktopMq.addEventListener) desktopMq.addEventListener("change", cb);
  else if (desktopMq.addListener) desktopMq.addListener(cb);
}

// ---- the one polite live region --------------------------------------------------------------------
let liveTimer = 0;
/** Announce a status change to screen readers (polite). Repeated text is announced again. */
export function announce(text) {
  const region = document.getElementById("liveRegion");
  if (!region || !text) return;
  clearTimeout(liveTimer);
  region.textContent = "";
  // a short delay so the same message twice in a row is still read
  liveTimer = setTimeout(() => { region.textContent = String(text); }, 60);
}

/**
 * Elements marked data-announce (progress lines in Settings: benchmark, project agent, GPU notes) are not live
 * regions themselves: their text changes are read through the one live region.
 */
export function watchAnnounce(root = document) {
  root.querySelectorAll("[data-announce]").forEach((el) => {
    let timer = 0;
    new MutationObserver(() => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const text = el.textContent.replace(/\s+/g, " ").trim();
        if (text && !el.hidden && el.getClientRects().length) announce(text);
      }, 250);
    }).observe(el, { childList: true, characterData: true, subtree: true });
  });
}

// ---- focus trap ---------------------------------------------------------------------------------------
const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), '
  + 'textarea:not([disabled]), iframe, [tabindex]:not([tabindex="-1"])';

/** The focusable, visible elements inside root, in DOM order. */
export function focusables(root) {
  return [...root.querySelectorAll(FOCUSABLE)].filter((el) => {
    if (el.closest("[hidden], [inert]") || el.hasAttribute("data-trap-sentinel")) return false;
    const r = el.getClientRects();
    return r.length > 0 && getComputedStyle(el).visibility !== "hidden";
  });
}

const traps = []; // stack: only the topmost trap handles Tab

function onTrapKey(e) {
  if (e.key !== "Tab" || !traps.length) return;
  const { container } = traps[traps.length - 1];
  const list = focusables(container);
  if (!list.length) { e.preventDefault(); return; }
  const first = list[0];
  const last = list[list.length - 1];
  const active = document.activeElement;
  if (!container.contains(active)) { e.preventDefault(); (e.shiftKey ? last : first).focus(); }
  else if (e.shiftKey && active === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && active === last) { e.preventDefault(); first.focus(); }
}
document.addEventListener("keydown", onTrapKey, true);

// when the opener is gone or hidden on release (a breakpoint was crossed meanwhile), the focus goes to the
// first visible of these: the menu button, then the message box
const FALLBACK_IDS = ["sidebarToggleBtn", "promptInput"];
const visible = (el) => el && el.isConnected && typeof el.focus === "function" && el.getClientRects().length > 0
  && !el.closest("[hidden], [inert]");

/**
 * Keep Tab inside container until the returned release() is called; the focus moves to `initial` (or the
 * first control) now and back to `returnTo` (default: the element focused before) on release.
 * `moveFocus: false` keeps the focus where it is now (Tab still enters the layer).
 */
export function trapFocus(container, { initial = null, returnTo = null, moveFocus = true } = {}) {
  const opener = returnTo || document.activeElement;
  const entry = { container };
  traps.push(entry);
  if (moveFocus) setTimeout(() => {
    if (!traps.includes(entry) || container.contains(document.activeElement)) return;
    const target = (typeof initial === "function" ? initial() : initial) || focusables(container)[0];
    if (target) target.focus({ preventScroll: true });
  }, 0);
  let released = false;
  return function release(restore = true) {
    if (released) return;
    released = true;
    const i = traps.indexOf(entry);
    if (i >= 0) traps.splice(i, 1);
    // give the focus back only when it is still in the closed layer (or lost to <body>)
    const active = document.activeElement;
    const lost = !active || active === document.body || container.contains(active);
    if (!restore || !lost) return;
    const target = [opener, ...FALLBACK_IDS.map((id) => document.getElementById(id))]
      .find((el) => visible(el) && !container.contains(el));
    if (target) target.focus({ preventScroll: true });
  };
}

// ---- desktop split handle ---------------------------------------------------------------------------
const SPLIT_KEY = "lm_split";
const SPLIT_DEFAULT = 45;
const SPLIT_STEP = 4;
const RAIL = 56;
const HANDLE = 12;
const CHAT_MIN = 360;
const CANVAS_MIN = 420;

/** The chat/Canvas split on desktop: `--chat-w` on the shell, saved per device with prefSet("lm_split", …). */
export function initSplit({ shell, handle, prefGet, prefSet }) {
  if (!shell || !handle) return null;
  const bounds = () => {
    const w = shell.getBoundingClientRect().width || window.innerWidth;
    const lo = Math.max(20, (CHAT_MIN / w) * 100);
    const hi = Math.min(80, ((w - RAIL - HANDLE - CANVAS_MIN) / w) * 100);
    return [Math.min(lo, hi), Math.max(lo, hi)];
  };
  const clamp = (v) => {
    const [lo, hi] = bounds();
    return Math.min(hi, Math.max(lo, v));
  };
  const saved = Number(prefGet(SPLIT_KEY, ""));
  let pct = Number.isFinite(saved) && saved > 0 ? saved : SPLIT_DEFAULT;

  // pct is the user's choice; only what is shown is clamped to the window, so narrowing the window and widening
  // it again gives the same split back. Below 1024 px there is no split: nothing is clamped or changed.
  const apply = (save = false) => {
    if (!isDesktop()) return;
    const shown = clamp(pct);
    shell.style.setProperty("--chat-w", `${shown.toFixed(1)}%`);
    const [lo, hi] = bounds();
    handle.setAttribute("aria-valuemin", String(Math.round(lo)));
    handle.setAttribute("aria-valuemax", String(Math.round(hi)));
    handle.setAttribute("aria-valuenow", String(Math.round(shown)));
    if (save) prefSet(SPLIT_KEY, pct.toFixed(1));
  };
  // a move by the user starts from what is shown and is kept within the window
  const setPct = (v) => { pct = clamp(v); };

  handle.addEventListener("keydown", (e) => {
    const [lo, hi] = bounds();
    let next = null;
    const cur = clamp(pct);
    if (e.key === "ArrowLeft") next = cur - SPLIT_STEP;
    else if (e.key === "ArrowRight") next = cur + SPLIT_STEP;
    else if (e.key === "Home") next = lo;
    else if (e.key === "End") next = hi;
    else if (e.key === "Enter") next = SPLIT_DEFAULT;
    if (next === null) return;
    e.preventDefault();
    setPct(next);
    apply(true);
  });
  handle.addEventListener("dblclick", () => {
    pct = SPLIT_DEFAULT;
    apply(true);
  });
  handle.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    handle.setPointerCapture?.(e.pointerId);
    shell.classList.add("resizing");
    const rect = shell.getBoundingClientRect();
    const move = (ev) => {
      setPct(((ev.clientX - rect.left - RAIL - HANDLE / 2) / rect.width) * 100);
      apply(false);
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("pointercancel", up);
      shell.classList.remove("resizing");
      apply(true);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("pointercancel", up);
  });
  window.addEventListener("resize", () => apply(false));
  onLayoutChange(() => apply(false));
  apply(false);
  return { apply, value: () => pct };
}

// ---- on-screen keyboard ------------------------------------------------------------------------------
/**
 * Marks <html class="kb-open"> while a text field has the focus and the visible height shrank by more than a
 * fifth from the tallest seen at this width (the viewport meta resizes the layout with the keyboard: Android
 * Chrome / Samsung Internet). The CSS then gives the bottom navigation's height back to the conversation and the
 * composer, which a fixed height breakpoint alone misses on tall phones (the Fold cover with the keyboard open is
 * still ~550 px tall). A split-screen window shorter than the screen can count as "keyboard open" while typing:
 * the navigation is then hidden only until the field loses the focus.
 */
export function watchKeyboard() {
  if (!window.matchMedia("(hover: none), (pointer: coarse)").matches) return;
  const tallest = new Map(); // width -> tallest visible height seen
  const typing = () => {
    const el = document.activeElement;
    if (!el) return false;
    if (el.tagName === "TEXTAREA" || el.isContentEditable) return true;
    return el.tagName === "INPUT" && !/^(checkbox|radio|button|submit|range|color|file|image|reset)$/i.test(el.type);
  };
  const update = () => {
    const w = window.innerWidth;
    const h = window.visualViewport ? window.visualViewport.height : window.innerHeight;
    // a page first opened with the keyboard already up has no taller height to compare with: the screen is the
    // fallback (the browser's bars take ~15% of it)
    const screenH = window.screen && Math.abs(window.screen.width - w) < 2 ? window.screen.height * 0.85 : 0;
    const top = Math.max(tallest.get(w) || 0, h, screenH);
    tallest.set(w, top);
    document.documentElement.classList.toggle("kb-open", typing() && h < top * 0.8);
  };
  window.visualViewport?.addEventListener("resize", update);
  window.addEventListener("resize", update);
  // only a text field taking the focus updates at once: leaving one (a tap on a button) closes the keyboard, and
  // the resize that follows updates the class. Updating on that focus change would bring the navigation back and
  // move the composer under the finger between the tap's touchstart and its click.
  document.addEventListener("focusin", () => { if (typing()) update(); });
  // ...but a keyboard can also close without a resize (a pop-up or split window shorter than the screen): a late
  // check after the focus leaves, once the tap's click has landed, brings the navigation back
  document.addEventListener("focusout", () => setTimeout(update, 400));
  update();
}
