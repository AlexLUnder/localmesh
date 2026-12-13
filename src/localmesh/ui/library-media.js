// Media of the library, loaded on demand (shared by the Library grid and the restored chats).
//
// The API takes the access token only in a header (never ?token=, see api.py), so with a token every file is read
// with apiFetch into an object URL; those are tracked in a pool and revoked when the view goes away (another chat,
// another filter, the Library closed). Without a token (this machine, loopback) the elements point at the file
// URL directly, so the browser streams and caches them itself.
//
// * images: the small thumbnail (/thumb, made once by the server) when the element comes into view; the original
//   when there is no thumbnail (no Pillow on the node);
// * audio / video: preload="none" and nothing read until the user presses play (with a token: a "Play" button
//   that reads the file and then starts it).

import { apiFetch, getToken } from "/assets/api.js";
import { icon } from "/assets/icons.js";
import { t } from "/assets/i18n.js";

export const libFileUrl = (item, name) => `/api/library/${encodeURIComponent(item.id)}/files/${encodeURIComponent(name)}`;
export const libThumbUrl = (item) => `/api/library/${encodeURIComponent(item.id)}/thumb`;
export const needsAuth = () => Boolean(getToken());

/** Object URLs made for one view; release() revokes them all. */
export function createUrlPool() {
  const urls = new Set();
  return {
    async fetch(url) {
      const res = await apiFetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const u = URL.createObjectURL(await res.blob());
      urls.add(u);
      return u;
    },
    release() {
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
    },
    get size() { return urls.size; },
  };
}

// one observer per scroll root: an element is loaded once, the first time it comes near the screen
const observers = new WeakMap();
function whenVisible(el, root, fn) {
  if (typeof IntersectionObserver === "undefined") { fn(); return; }
  const key = root || document;
  let io = observers.get(key);
  if (!io) {
    io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        io.unobserve(e.target);
        const cb = e.target.__lmVisible;
        delete e.target.__lmVisible;
        cb && cb();
      }
    }, { root: root || null, rootMargin: "300px 0px" });
    observers.set(key, io);
  }
  el.__lmVisible = fn;
  io.observe(el);
}

/** Stop watching everything under `root` (the view was rebuilt: its old elements are gone). */
export function resetLazy(root) {
  const key = root || document;
  const io = observers.get(key);
  if (io) { io.disconnect(); observers.delete(key); }
}

/** Fill `img` with the item's thumbnail (or, without one, the original image), when it comes into view. */
export function lazyImage(img, item, pool, { root = null, original = "image.png", thumb = true } = {}) {
  img.decoding = "async";
  img.loading = "lazy";
  const fallback = () => (needsAuth() ? pool.fetch(libFileUrl(item, original)).then((u) => { img.src = u; }) : (img.src = libFileUrl(item, original)));
  whenVisible(img, root, () => {
    if (!thumb) { Promise.resolve(fallback()).catch(() => {}); return; }
    if (!needsAuth()) {
      img.addEventListener("error", function once() { img.removeEventListener("error", once); fallback(); });
      img.src = libThumbUrl(item);
      return;
    }
    pool.fetch(libThumbUrl(item)).then((u) => { img.src = u; }).catch(() => fallback()).catch(() => {});
  });
}

/** An audio or video element that reads nothing until played. Returns the node to insert. */
export function onDemandMedia(kind, item, name, pool, { className = "", autoplay = false } = {}) {
  const make = () => {
    const m = document.createElement(kind);
    m.controls = true;
    m.preload = "none";
    if (kind === "video") m.playsInline = true;
    if (className) m.className = className;
    return m;
  };
  if (!needsAuth()) {
    const m = make();
    m.src = libFileUrl(item, name);
    if (autoplay) m.autoplay = true;
    return m;
  }
  if (autoplay) { // opened on purpose (the viewer): read it now
    const m = make();
    m.autoplay = true;
    pool.fetch(libFileUrl(item, name)).then((u) => { m.src = u; }).catch(() => {});
    return m;
  }
  const b = document.createElement("button");
  b.type = "button";
  b.className = `lib-play ${kind === "video" ? "lib-play-video" : ""}`.trim();
  b.innerHTML = `${icon("play", 16)}<span></span>`;
  b.querySelector("span").textContent = kind === "video" ? t("Play video") : t("Play audio");
  b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const m = make();
      m.src = await pool.fetch(libFileUrl(item, name));
      b.replaceWith(m);
      m.focus();
      m.play().catch(() => {});
    } catch (_) {
      b.disabled = false;
      b.querySelector("span").textContent = t("Could not load the file. Try again");
    }
  });
  return b;
}

/** "3.2 GB" */
export function formatBytes(n) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = Number(n) || 0;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${i === 0 ? v : v.toFixed(v < 10 ? 1 : 0)} ${units[i]}`;
}
