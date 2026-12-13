// Home (empty chat): a greeting and up to four actions built from what this node can do (D7, issue #142).
//   Resume        the most recent chat (hidden when there is none)
//   Ask your files the knowledge base (only when it holds files)
//   Create        image / video / music / 3D part: only the media models that are available
//   Talk          voice mode (only when the node can listen and speak)
// Phones and the opened Fold also list the recent chats (desktop has the sidebar).
import { apiFetch } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { escapeHtml } from "/assets/canvas.js";
import { state } from "/assets/state.js";

/**
 * The Create modes this node offers, in the order the home and the composer show them.
 * `toggle` is the id of the composer's checkbox that turns the mode on for the next message.
 * The 3D part is written by the chat model: it needs one (`chatReady`). The composer's + menu uses the same list.
 */
export function createModes(media, { chatReady = true } = {}) {
  return [
    { key: "image", label: t("Image"), ico: "image", toggle: "imageModeToggle", ok: Boolean(media.images) },
    { key: "video", label: t("Video"), ico: "film", toggle: "videoModeToggle", ok: Boolean(media.video) },
    { key: "music", label: t("Music"), ico: "music", toggle: "musicModeToggle", ok: Boolean(media.music) },
    // without Node.js the part stays listed: the composer shows it disabled with what is missing (#172)
    { key: "part", label: t("3D part"), ico: "cube", toggle: "cadModeToggle", ok: Boolean(chatReady) },
  ].filter((m) => m.ok);
}

function greeting(now = new Date()) {
  const h = now.getHours();
  if (h >= 5 && h < 12) return t("Good morning");
  if (h >= 12 && h < 18) return t("Good afternoon");
  return t("Good evening");
}

function when(iso) {
  const d = new Date(iso || "");
  if (Number.isNaN(d.getTime())) return "";
  const now = new Date();
  const lang = document.documentElement.lang || undefined;
  if (d.toDateString() === now.toDateString()) return d.toLocaleTimeString(lang, { hour: "2-digit", minute: "2-digit" });
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  if (d.toDateString() === yesterday.toDateString()) return t("Yesterday");
  return d.toLocaleDateString(lang, { day: "numeric", month: "short" });
}

export function initHome({ media, openSession, startVoice, focusPrompt, chatReady = () => true }) {
  const root = document.getElementById("emptyState");
  const actionsEl = document.getElementById("homeActions");
  const createEl = document.getElementById("homeCreate");
  const recentEl = document.getElementById("homeRecent");
  const recentList = document.getElementById("homeRecentList");
  const greetEl = document.getElementById("homeGreeting");
  if (!root || !actionsEl) return { refresh() {}, render() {} };

  let recent = [];
  let kbFiles = 0;
  let seq = 0;

  function enableMode(toggleId) {
    const el = document.getElementById(toggleId);
    if (el && !el.checked) {
      el.checked = true;
      el.dispatchEvent(new Event("change", { bubbles: true }));
    }
    focusPrompt();
  }

  function card({ id, ico, title, sub, onClick, expanded }) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "home-card";
    b.dataset.action = id;
    b.innerHTML = `<span class="home-card-ico">${icon(ico, 18)}</span><span class="home-card-title"></span><span class="home-card-sub" data-no-i18n></span>`;
    b.querySelector(".home-card-title").textContent = title;
    b.querySelector(".home-card-sub").textContent = sub;
    if (expanded !== undefined) {
      b.setAttribute("aria-expanded", String(expanded));
      b.setAttribute("aria-controls", "homeCreate");
    }
    b.addEventListener("click", onClick);
    return b;
  }

  function render() {
    if (greetEl) greetEl.textContent = greeting();
    actionsEl.innerHTML = "";
    const last = recent.find((s) => s.session_id !== state.sessionId);
    if (last) {
      const stamp = when(last.updated_at);
      actionsEl.appendChild(card({
        id: "resume", ico: "history", title: t("Resume"), sub: stamp ? `${last.title} · ${stamp}` : last.title,
        onClick: () => openSession(last.session_id),
      }));
    }
    if (kbFiles > 0) {
      actionsEl.appendChild(card({
        id: "files", ico: "book", title: t("Ask your files"),
        sub: `${t("Knowledge base")} · ${kbFiles === 1 ? t("1 file") : t(`${kbFiles} files`)}`,
        onClick: () => enableMode("useKbToggle"),
      }));
    }
    const modes = createModes(media, { chatReady: chatReady() });
    if (modes.length) {
      const sub = modes.map((m) => m.label).join(" · ");
      const c = card({
        id: "create", ico: "sparkles", title: t("Create"), sub: sub.charAt(0).toUpperCase() + sub.slice(1),
        expanded: !createEl.hidden,
        onClick: () => {
          if (modes.length === 1) { enableMode(modes[0].toggle); return; }
          createEl.hidden = !createEl.hidden;
          c.setAttribute("aria-expanded", String(!createEl.hidden));
          if (!createEl.hidden) createEl.querySelector("button")?.focus();
        },
      });
      actionsEl.appendChild(c);
      createEl.innerHTML = "";
      modes.forEach((m) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "home-create-btn";
        b.dataset.mode = m.key;
        b.innerHTML = `${icon(m.ico, 16)}<span></span>`;
        b.querySelector("span").textContent = m.label;
        b.addEventListener("click", () => {
          createEl.hidden = true;
          c.setAttribute("aria-expanded", "false");
          enableMode(m.toggle);
        });
        createEl.appendChild(b);
      });
    } else {
      createEl.hidden = true;
    }
    if (media.voice) {
      actionsEl.appendChild(card({ id: "talk", ico: "waveform", title: t("Talk"), sub: t("Voice conversation"), onClick: startVoice }));
    }
    actionsEl.dataset.count = String(actionsEl.children.length);
    actionsEl.hidden = !actionsEl.children.length;

    // recent chats (shown below 1024 px by the stylesheet)
    recentList.innerHTML = "";
    recent.filter((s) => s.session_id !== state.sessionId).slice(0, 4).forEach((s) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "home-recent-row";
      // a chat in a project carries its project as a tag (#152): moving a chat never hides it from Recent
      const proj = s.project_id ? (state.projects || []).find((p) => p.project_id === s.project_id) : null;
      const tag = proj ? `<span class="home-recent-proj" data-no-i18n>${icon("folder", 12)}${escapeHtml(proj.name)}</span>` : "";
      row.innerHTML = `${icon("chat", 16)}<span class="home-recent-name" data-no-i18n>${escapeHtml(s.title)}</span>${tag}<span class="home-recent-when">${escapeHtml(when(s.updated_at))}</span>`;
      row.addEventListener("click", () => openSession(s.session_id));
      recentList.appendChild(row);
    });
    recentEl.hidden = !recentList.children.length;
  }

  /** Re-read the chat list (state.allSessions, kept by sessions.js) and the knowledge base, then render. */
  async function refresh() {
    const mine = ++seq;
    recent = [...(state.allSessions || [])]
      .filter((s) => Number(s.message_count) > 0)
      .sort((a, b) => String(b.updated_at || "").localeCompare(String(a.updated_at || "")));
    render();
    const kb = await apiFetch("/api/kb/status").then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (mine !== seq || !kb) return;
    const files = Number(kb.files) || 0;
    if (files !== kbFiles) {
      kbFiles = files;
      render();
    }
  }

  return { refresh, render };
}
