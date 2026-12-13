// Command palette: Ctrl+K / Cmd+K (or the search button) opens one box to jump anywhere — a new chat, a settings
// section, Activity, Library, a recent chat. It drives the buttons that already exist, so it holds no app state.
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { trapFocus } from "/assets/layout.js";

const $ = (sel, root = document) => root.querySelector(sel);
const norm = (s) => (s || "").toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");

function click(sel) {
  const el = typeof sel === "string" ? $(sel) : sel;
  if (el) el.click();
}

function openSettings(tab) {
  if (!$("#systemModal")?.classList.contains("open")) click("#statusPillBtn");
  click(`.modal-tab-btn[data-tab="${tab}"]`);
}

/** Everything the palette can do right now, built from the live page (labels already translated). */
function commands(extra) {
  const out = [
    { group: t("Actions"), label: t("New chat"), ico: "plus", run: () => click("#newChatBtn"), keys: "new nuova chat" },
    { group: t("Actions"), label: t("Activity"), ico: "activity", run: () => click('[data-hub="activity"]'), keys: "jobs lavori" },
    { group: t("Actions"), label: t("Library"), ico: "grid", run: () => click('[data-hub="library"]'), keys: "images video immagini" },
  ];
  // the Canvas only when the chat has results (its top-bar button exists only then)
  if ($("#toggleCanvasBtn") && !$("#toggleCanvasBtn").hidden) {
    out.push({ group: t("Actions"), label: t("Canvas"), ico: "panel", run: () => click("#toggleCanvasBtn"), keys: "tela" });
  }
  out.push(...(extra ? extra() : []));
  const voiceBtn = $("#voiceModeBtn");
  if (voiceBtn && voiceBtn.style.display !== "none") {
    out.splice(1, 0, { group: t("Actions"), label: t("Voice conversation"), ico: "mic", run: () => voiceBtn.click(), keys: "voice voce parla talk" });
  }
  for (const b of document.querySelectorAll("#systemModal .modal-tab-btn[data-tab]")) {
    const label = b.textContent.trim();
    if (label) out.push({ group: t("Settings"), label, ico: "settings", run: () => openSettings(b.dataset.tab), keys: `settings impostazioni ${b.dataset.tab}` });
  }
  for (const row of [...document.querySelectorAll("#sessionList .session-item")].slice(0, 30)) {
    const title = row.querySelector(".session-title")?.textContent.trim();
    if (title) out.push({ group: t("Recent chats"), label: title, ico: "chat", run: () => row.click(), keys: "chat" });
  }
  return out;
}

function score(cmd, q) {
  if (!q) return 1;
  const hay = norm(`${cmd.label} ${cmd.keys || ""}`);
  const label = norm(cmd.label);
  if (label.startsWith(q)) return 3;
  if (label.includes(q)) return 2;
  return q.split(/\s+/).every((w) => hay.includes(w)) ? 1 : 0;
}

export function initPalette({ extraCommands = null } = {}) {
  const back = document.createElement("div");
  back.id = "paletteBackdrop";
  back.className = "palette-backdrop";
  back.setAttribute("data-no-i18n", ""); // labels are translated when the list is built (chat titles must not be)
  back.innerHTML = `
    <div class="palette" role="dialog" aria-modal="true" aria-label="${t("Go to")}">
      <div class="palette-search">${icon("search", 16)}<input id="paletteInput" type="text" autocomplete="off" spellcheck="false"
        placeholder="${t("Search: new chat, settings, library, a chat…")}" aria-controls="paletteList" /></div>
      <div id="paletteList" class="palette-list" role="listbox"></div>
    </div>`;
  document.body.appendChild(back);
  const input = $("#paletteInput", back);
  const list = $("#paletteList", back);
  let shown = [];
  let active = 0;

  const render = () => {
    const q = norm(input.value.trim());
    shown = commands(extraCommands).map((c) => [c, score(c, q)]).filter(([, s]) => s > 0)
      .sort((a, b) => b[1] - a[1]).map(([c]) => c).slice(0, 40);
    active = Math.min(active, Math.max(0, shown.length - 1));
    if (!shown.length) {
      list.innerHTML = `<div class="palette-empty">${t("Nothing found")}</div>`;
      return;
    }
    let html = "";
    let group = "";
    shown.forEach((c, i) => {
      if (c.group !== group) {
        group = c.group;
        html += `<div class="palette-group">${group}</div>`;
      }
      const esc = c.label.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);
      html += `<button type="button" class="palette-item${i === active ? " active" : ""}" role="option" aria-selected="${i === active}" data-i="${i}">${icon(c.ico, 15)}<span>${esc}</span></button>`;
    });
    list.innerHTML = html;
    list.querySelector(".palette-item.active")?.scrollIntoView({ block: "nearest" });
  };

  let release = null; // the focus trap: Tab stays in the palette, the focus goes back where it was on close
  const close = (restore = true) => {
    back.classList.remove("open");
    if (release) { release(restore); release = null; }
    else input.blur();
  };
  const open = () => {
    if (back.classList.contains("open")) return;
    input.value = "";
    input.placeholder = t("Search: new chat, settings, library, a chat…"); // the language may have changed
    active = 0;
    render();
    back.classList.add("open");
    release = trapFocus($(".palette", back), { initial: input });
  };
  const runActive = (i = active) => {
    const cmd = shown[i];
    if (!cmd) return;
    close(); // the focus goes back first, so a dialog the command opens returns it there too
    cmd.run();
  };

  input.addEventListener("input", () => { active = 0; render(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); active = (active + 1) % Math.max(1, shown.length); render(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); active = (active - 1 + shown.length) % Math.max(1, shown.length); render(); }
    else if (e.key === "Enter") { e.preventDefault(); runActive(); }
  });
  // Esc closes from anywhere inside, also once Tab has moved the focus onto a result
  $(".palette", back).addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
  });
  list.addEventListener("click", (e) => {
    const item = e.target.closest(".palette-item");
    if (item) runActive(Number(item.dataset.i));
  });
  back.addEventListener("click", (e) => { if (e.target === back) close(); });
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === "k") {
      e.preventDefault();
      back.classList.contains("open") ? close() : open();
    }
  }, true);
  // the top-bar search button (#paletteBtn) opens it on desktop: app.js wires that, since phones open the chat list
  return { open, close, isOpen: () => back.classList.contains("open") };
}
