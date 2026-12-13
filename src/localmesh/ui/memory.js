// Personal memory (#152, 0.10.0 step 8): Settings → Memory, and the "Remember this?" card under an answer.
// Off by default. The page lists every item (text, scope, where it came from) with 44 px Edit and Delete, adds one,
// deletes all after a confirmation, and answers the model's proposals (saved only on that tap; "No" is never asked
// again). Every write is the owner's (the server refuses a device token).
import { apiFetch, errorMessage } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { announce } from "/assets/layout.js";
import { openDialog } from "/assets/projects.js";

let root = null;
let data = { enabled: false, items: [], proposals: [], text_max: 500 };
let projects = [];
let editing = null; // memory_id being edited, or "new"
let loadSeq = 0;

function fmtDate(iso) {
  const d = new Date(iso || "");
  if (Number.isNaN(d.getTime())) return "";
  const now = new Date();
  if (d.toDateString() === now.toDateString()) return t("today");
  const y = new Date(now);
  y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return t("yesterday");
  return d.toLocaleDateString(document.documentElement.lang || undefined, { day: "numeric", month: "short" });
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

async function failed(res, what) {
  const msg = `${what} ${await errorMessage(res)}`;
  const box = root?.querySelector(".mem-error");
  if (box) {
    box.textContent = msg; // role="alert": read out once
    box.hidden = false;
  } else {
    announce(msg);
  }
}

/** Settings → Memory opened: read the switch, the items and the proposals (and the projects, for the scope). */
export async function loadMemoryPanel() {
  root = document.getElementById("memoryPanel");
  if (!root) return;
  const seq = ++loadSeq;
  if (!root.dataset.ready) {
    root.dataset.ready = "1";
    root.innerHTML = `<div class="mem-loading">${t("Loading…")}</div>`;
  }
  try {
    const [mres, pres] = await Promise.all([apiFetch("/api/memory"), apiFetch("/api/projects")]);
    if (seq !== loadSeq) return;
    if (!mres.ok) {
      root.innerHTML = "";
      const err = el("div", "mem-error", `${t("Could not load the memory:")} ${await errorMessage(mres)}`);
      root.appendChild(err);
      return;
    }
    data = await mres.json();
    projects = pres.ok ? (await pres.json()).projects || [] : [];
  } catch (e) {
    root.innerHTML = "";
    root.appendChild(el("div", "mem-error", `${t("Could not load the memory:")} ${e.message || e}`));
    return;
  }
  render();
}

function countLabel(n) {
  return n === 1 ? t("1 memory item") : `${n} ${t("memory items")}`;
}

function scopeName(item) {
  return item.project_id ? item.project_name || t("Deleted project") : t("All chats");
}

function render(focusSel = null) {
  if (!root) return;
  const active = document.activeElement;
  const keepFocus = focusSel || (active && root.contains(active) && active.dataset.focusKey
    ? `[data-focus-key="${CSS.escape(active.dataset.focusKey)}"]` : null);
  root.innerHTML = "";

  const head = el("div", "mem-head");
  head.innerHTML = `<span class="mem-head-ico" aria-hidden="true">${icon("bookmark", 20)}</span>`;
  const htxt = el("div", "mem-head-text");
  htxt.appendChild(el("h3", "mem-title", t("Memory")));
  htxt.appendChild(el("div", "mem-sub", `${countLabel(data.items.length)} · ${t("stored on this node; sent with the chat when another of your nodes writes the answer")}`));
  head.appendChild(htxt);
  root.appendChild(head);

  // the switch (role="switch" on a native checkbox: Space toggles it, aria-checked follows `checked`)
  const sw = el("label", "mem-switch");
  const swText = el("span", "mem-switch-text");
  swText.appendChild(el("strong", "", t("Use personal memory")));
  swText.appendChild(el("span", "mem-switch-help", t("The model reads these items in every chat. Nothing is remembered without your confirmation.")));
  sw.appendChild(swText);
  const pill = el("span", "switch-pill");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.id = "memoryToggle";
  input.setAttribute("role", "switch");
  input.checked = !!data.enabled;
  input.setAttribute("aria-checked", String(!!data.enabled));
  input.dataset.focusKey = "toggle";
  pill.appendChild(input);
  pill.appendChild(el("span", "switch-track"));
  sw.appendChild(pill);
  input.addEventListener("change", () => setEnabled(input));
  root.appendChild(sw);

  const err = el("div", "mem-error");
  err.hidden = true;
  err.setAttribute("role", "alert");
  root.appendChild(err);

  (data.proposals || []).forEach((p) => root.appendChild(proposalCard(p, { inSettings: true })));

  const list = el("ul", "mem-list");
  list.setAttribute("aria-label", t("Memory items"));
  data.items.forEach((item) => list.appendChild(editing === item.memory_id ? editRow(item) : itemRow(item)));
  if (!data.items.length && editing !== "new") {
    const empty = el("li", "mem-empty");
    empty.appendChild(el("strong", "", t("Nothing remembered yet")));
    empty.appendChild(el("span", "", data.enabled
      ? t("Add what the model should always know, or accept a proposal from a chat.")
      : t("Turn on personal memory, then add what the model should always know.")));
    list.appendChild(empty);
  }
  if (editing === "new") list.appendChild(editRow(null));
  root.appendChild(list);

  if (editing !== "new") {
    const add = el("button", "mem-add");
    add.type = "button";
    add.id = "memoryAddBtn";
    add.dataset.focusKey = "add";
    add.innerHTML = `${icon("plus", 16)}<span></span>`;
    add.querySelector("span").textContent = t("Add an item…");
    add.addEventListener("click", () => {
      editing = "new";
      render('[data-focus-key="edit-text"]');
    });
    root.appendChild(add);
  }

  if (data.items.length) {
    const del = el("button", "mem-delete-all");
    del.type = "button";
    del.id = "memoryDeleteAllBtn";
    del.dataset.focusKey = "delete-all";
    del.innerHTML = `${icon("trash", 15)}<span></span>`;
    del.querySelector("span").textContent = t("Delete all memory…");
    del.addEventListener("click", () => confirmDeleteAll(del));
    root.appendChild(del);
  }

  if (keepFocus) {
    const target = root.querySelector(keepFocus) || root.querySelector('[data-focus-key="add"]');
    target?.focus();
  }
}

function itemRow(item) {
  const li = el("li", "mem-item");
  const body = el("div", "mem-item-body");
  body.appendChild(el("div", "mem-item-text", item.text));
  const meta = el("div", "mem-item-meta");
  const chip = el("span", item.project_id ? "mem-scope project" : "mem-scope", scopeName(item));
  meta.appendChild(chip);
  let origin;
  if (!item.origin) origin = t("written by you");
  else if (item.origin_title) origin = `${t("from")} «${item.origin_title}»`;
  else origin = t("from a deleted chat");
  const when = fmtDate(item.created_at);
  meta.appendChild(el("span", "mem-origin", when ? `${origin} · ${when}` : origin));
  body.appendChild(meta);
  li.appendChild(body);
  const actions = el("div", "mem-item-actions");
  const edit = el("button", "mem-icon-btn");
  edit.type = "button";
  edit.innerHTML = icon("edit", 16);
  edit.setAttribute("aria-label", `${t("Edit")}: ${item.text.slice(0, 60)}`);
  edit.title = t("Edit");
  edit.dataset.focusKey = `edit-${item.memory_id}`;
  edit.addEventListener("click", () => {
    editing = item.memory_id;
    render('[data-focus-key="edit-text"]');
  });
  const del = el("button", "mem-icon-btn danger");
  del.type = "button";
  del.innerHTML = icon("trash", 16);
  del.setAttribute("aria-label", `${t("Delete")}: ${item.text.slice(0, 60)}`);
  del.title = t("Delete");
  del.dataset.focusKey = `del-${item.memory_id}`;
  del.addEventListener("click", () => deleteItem(item, li));
  actions.append(edit, del);
  li.appendChild(actions);
  return li;
}

function editRow(item) {
  const li = el("li", "mem-item mem-editing");
  const form = el("form", "mem-form");
  const id = `memText${item ? item.memory_id : "New"}`;
  const label = el("label", "mem-form-label", item ? t("Edit the item") : t("New item"));
  label.htmlFor = id;
  const ta = document.createElement("textarea");
  ta.id = id;
  ta.className = "mem-textarea";
  ta.rows = 2;
  ta.maxLength = data.text_max || 500;
  ta.value = item ? item.text : "";
  ta.placeholder = t("e.g. I am vegetarian.");
  ta.dataset.focusKey = "edit-text";
  const scopeId = `${id}Scope`;
  const scopeLabel = el("label", "mem-form-label", t("Where it applies"));
  scopeLabel.htmlFor = scopeId;
  const sel = document.createElement("select");
  sel.id = scopeId;
  sel.className = "mem-select";
  const all = document.createElement("option");
  all.value = "";
  all.textContent = t("All chats");
  sel.appendChild(all);
  projects.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.project_id;
    o.textContent = `${t("Project")}: ${p.name}`;
    sel.appendChild(o);
  });
  if (item?.project_id && !projects.some((p) => p.project_id === item.project_id)) {
    const o = document.createElement("option");
    o.value = item.project_id;
    o.textContent = `${t("Project")}: ${item.project_name || item.project_id}`;
    sel.appendChild(o);
  }
  sel.value = item?.project_id || "";
  const btns = el("div", "mem-form-actions");
  const save = el("button", "pdlg-btn primary", t("Save"));
  save.type = "submit";
  const cancel = el("button", "pdlg-btn", t("Cancel"));
  cancel.type = "button";
  const back = item ? `[data-focus-key="edit-${item.memory_id}"]` : '[data-focus-key="add"]';
  cancel.addEventListener("click", () => {
    editing = null;
    render(back);
  });
  form.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      editing = null;
      render(back);
    }
  });
  btns.append(save, cancel);
  form.append(label, ta, scopeLabel, sel, btns);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = ta.value.trim();
    if (!text) {
      ta.focus();
      return;
    }
    save.disabled = true;
    const body = JSON.stringify({ text, project_id: sel.value || null });
    const res = item
      ? await apiFetch(`/api/memory/${encodeURIComponent(item.memory_id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body })
      : await apiFetch("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body });
    save.disabled = false;
    if (!res.ok) {
      await failed(res, t("Could not save:"));
      return;
    }
    const saved = (await res.json()).item;
    editing = null;
    announce(item ? t("Item saved") : t("Item added"));
    await loadMemoryPanel();
    render(`[data-focus-key="edit-${saved.memory_id}"]`);
  });
  li.appendChild(form);
  return li;
}

async function setEnabled(input) {
  const want = input.checked;
  input.disabled = true;
  const res = await apiFetch("/api/memory/settings", {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled: want }),
  });
  input.disabled = false;
  if (!res.ok) {
    input.checked = !want;
    input.setAttribute("aria-checked", String(!want));
    input.focus();
    await failed(res, t("Could not change the setting:"));
    return;
  }
  data.enabled = (await res.json()).enabled;
  input.setAttribute("aria-checked", String(data.enabled));
  announce(data.enabled ? t("Personal memory on") : t("Personal memory off"));
  render('[data-focus-key="toggle"]');
}

async function deleteItem(item, li) {
  const res = await apiFetch(`/api/memory/${encodeURIComponent(item.memory_id)}`, { method: "DELETE" });
  if (!res.ok && res.status !== 404) {
    await failed(res, t("Could not delete:"));
    return;
  }
  // the focus goes to the next row's Delete, else the previous one's, else Add
  const next = li.nextElementSibling?.querySelector?.(".mem-icon-btn.danger") || li.previousElementSibling?.querySelector?.(".mem-icon-btn.danger");
  const focusKey = next?.dataset.focusKey;
  data.items = data.items.filter((i) => i.memory_id !== item.memory_id);
  announce(t("Item deleted"));
  render(focusKey ? `[data-focus-key="${CSS.escape(focusKey)}"]` : '[data-focus-key="add"]');
}

function confirmDeleteAll(btn) {
  const n = data.items.length;
  openDialog({
    title: t("Delete all memory?"),
    returnTo: btn,
    className: "mem-dialog",
    build(body) {
      body.appendChild(el("p", "mem-dialog-text", `${t("Every item is deleted from this node:")} ${countLabel(n)}. ${t("Their words also leave past answers' Context used, and the declined proposals are forgotten. The model will not see them from the next message. This cannot be undone.")}`));
    },
    actions: [
      { label: t("Cancel"), id: "cancel" },
      {
        label: t("Delete all"), kind: "danger", id: "confirm",
        async run() {
          const res = await apiFetch("/api/memory?confirm=all", { method: "DELETE" });
          if (!res.ok) {
            await failed(res, t("Could not delete:"));
            return true;
          }
          data.items = [];
          data.proposals = [];
          announce(t("Memory deleted"));
          // the button is gone with the items: the dialog's focus return lands on Add instead
          setTimeout(() => { render('[data-focus-key="add"]'); }, 0);
          return true;
        },
      },
    ],
  });
}

/**
 * The "Remember this?" card: the proposal's text, "Remember in the project" (or "Remember") and "No". Saved only on
 * that tap. `inSettings`: the page's own copy (it re-renders the list after the answer).
 */
export function proposalCard(p, { inSettings = false } = {}) {
  const card = el("div", "mem-proposal");
  card.setAttribute("role", "group");
  card.setAttribute("aria-label", t("Remember this?"));
  const top = el("div", "mem-proposal-text");
  top.innerHTML = `<span class="mem-proposal-ico" aria-hidden="true">${icon("bookmark", 16)}</span>`;
  const words = el("span", "");
  words.appendChild(el("strong", "", t("Remember this?")));
  words.appendChild(document.createTextNode(` «${p.text}»`));
  if (inSettings && p.origin_title) words.appendChild(el("span", "mem-proposal-from", ` ${t("Proposed in the chat")} «${p.origin_title}».`));
  top.appendChild(words);
  card.appendChild(top);
  const actions = el("div", "mem-proposal-actions");
  const yes = el("button", "pdlg-btn primary", p.project_id ? t("Remember in the project") : t("Remember"));
  yes.type = "button";
  const no = el("button", "pdlg-btn", t("No"));
  no.type = "button";
  const answer = async (accept) => {
    yes.disabled = no.disabled = true;
    const url = `/api/memory/proposals/${encodeURIComponent(p.proposal_id)}/${accept ? "accept" : "dismiss"}`;
    const res = await apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (!res.ok && res.status !== 404) {
      yes.disabled = no.disabled = false;
      const msg = `${t("Could not save:")} ${await errorMessage(res)}`;
      announce(msg);
      return;
    }
    const said = accept ? t("Remembered") : t("Not remembered");
    announce(said);
    if (inSettings) {
      await loadMemoryPanel();
      render('[data-focus-key="add"]');
    } else {
      card.replaceChildren(el("div", "mem-proposal-done", said));
    }
  };
  yes.addEventListener("click", () => answer(true));
  no.addEventListener("click", () => answer(false));
  actions.append(yes, no);
  card.appendChild(actions);
  return card;
}

/** Under a chat answer: the card for the proposal the `done` event carried (only when memory is on). */
export function showMemoryProposal(container, proposal) {
  if (!container || !proposal || !proposal.proposal_id) return;
  container.appendChild(proposalCard(proposal));
}
