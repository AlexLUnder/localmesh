// The music studio (#156): the lyrics are shown and editable before a song is composed, two takes (A/B) of the same
// lyrics and style, "Same settings again", "Same lyrics, another style", and the parameters a song was made with.
// Used by the chat (app.js, media-jobs.js) and the Library viewer (hub.js).
import { apiFetch, errorMessage, submitJob } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { escapeHtml } from "/assets/canvas.js";
import { icon } from "/assets/icons.js";

let app = {};
/** { showToast, chatJobBody(fields), scrollFeedToBottom, setEmptyState, composeSong(start, label), pollMusic(job,
 * onTick), songUrl(job), musicStatus(job, secs) } from app.js. */
export function bindMusicStudio(helpers) {
  app = helpers;
}
const feedInner = document.getElementById("feedInner");

// the server's limits (GET /api/music/limits); these are only used when it cannot be asked
const FALLBACK_LIMITS = {
  max_lyrics_chars: 4096, max_caption_chars: 512, min_seconds: 10, max_seconds: 240, default_seconds: 60,
  seconds_per_line: 4, section_tags: ["Intro", "Verse", "Pre-Chorus", "Chorus", "Post-Chorus", "Bridge", "Hook",
    "Interlude", "Break", "Solo", "Outro", "Instrumental"],
};
const TAG_BUTTONS = ["Verse", "Chorus", "Bridge", "Intro", "Outro", "Pre-Chorus"];
let limitsCache = null;

async function musicLimits() {
  if (limitsCache) return limitsCache;
  try {
    const res = await apiFetch("/api/music/limits");
    if (res.ok) limitsCache = await res.json();
  } catch (_) { /* the fallback below */ }
  return limitsCache || FALLBACK_LIMITS;
}

let uid = 0;
const nextId = (p) => `${p}${++uid}`;

/** The same rules as the server's check_lyrics(): errors (only what the worker cannot use: too long, or no lyrics
 * when `required`) are refused when composing; everything else (odd or unknown tags, no tags, too many lines) is
 * advice, because the model sings it as written. */
export function checkLyrics(text, duration, limits = FALLBACK_LIMITS, required = false) {
  const lines = String(text || "").split(/\r?\n/).map((l) => l.trim());
  const knownTags = limits.section_tags.map((s) => s.toLowerCase());
  const isKnown = (n) => { const low = n.toLowerCase(); return knownTags.some((k) => low === k || low.startsWith(`${k} `)); };
  const sections = [];
  const errors = [];
  const warnings = [];
  const unknown = [];
  let sung = 0;
  lines.forEach((ln, i) => {
    if (!ln) return;
    const m = ln.match(/^\[([^[\]]*)\]$/);
    if (m) {
      const inner = m[1].trim();
      if (!inner) { warnings.push(`${t("Line")} ${i + 1}: ${t("the section tag is empty.")}`); return; }
      // its leading words in any script ("Pré-refrain"), before a number, a colon, " - " or any other suffix
      const name = ((inner.match(/^(\p{L}+(?:[ '’-]\p{L}+)*)(?![\p{L}\p{N}_])/u) || [])[1] || inner).trim();
      sections.push(name);
      if (!isKnown(name) && !unknown.includes(name)) unknown.push(name);
    } else if (ln.startsWith("[") || (ln.endsWith("]") && !ln.includes("["))) {
      warnings.push(`${t("Line")} ${i + 1}: ${t("a section tag is best alone on its line, like [Verse].")}`);
      sung += 1; // sung as written
    } else {
      sung += 1;
    }
  });
  const chars = String(text || "").length;
  if (required && !String(text || "").trim()) errors.push(t("Write the lyrics, or choose Instrumental."));
  if (chars > limits.max_lyrics_chars) errors.push(`${t("Too long:")} ${chars} / ${limits.max_lyrics_chars}`);
  const d = Number(duration) || 0;
  const maxLines = d > 0 ? Math.floor(d / (limits.seconds_per_line || 4)) : 0;
  const instrumental = sections.length === 1 && sections[0].toLowerCase() === "instrumental" && sung === 0;
  if (!instrumental && maxLines && sung > maxLines) warnings.push(`${sung} ${t("sung lines may not fit")} ${Math.round(d)} s (${t("about")} ${maxLines})`);
  if (sung && !sections.length) warnings.push(t("No section tags: add [Verse], [Chorus]… so the song has a shape."));
  unknown.forEach((n) => warnings.push(`[${n}] ${t("is not a tag the music model knows.")}`));
  return { chars, lines: sung, maxLines, sections, errors, warnings, instrumental, ok: !errors.length };
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function msButton(label, ico, cls = "") {
  const b = el("button", `ms-btn${cls ? " " + cls : ""}`);
  b.type = "button";
  b.innerHTML = `${ico ? icon(ico, 16) : ""}<span></span>`;
  b.querySelector("span").textContent = label;
  return b;
}

function field(form, label, input, hint) {
  const id = nextId("msf");
  const wrap = el("div", "ms-field");
  const lab = el("label", "ms-label", label);
  lab.htmlFor = id;
  input.id = id;
  wrap.append(lab, input);
  if (hint != null) {
    const h = el("div", "ms-hint", hint);
    h.id = nextId("msh");
    input.setAttribute("aria-describedby", h.id);
    wrap.appendChild(h);
  }
  form.appendChild(wrap);
  return wrap;
}

// -- 1. the lyrics editor ------------------------------------------------------------------------------------

/** Music mode in the chat: the request, then its lyrics in an editor; nothing is composed until the person says. */
export async function openLyricsEditor(text) {
  app.setEmptyState("none");
  const userEl = el("div", "msg user");
  userEl.innerHTML = `<div class="msg-label"><span>You</span></div><div class="user-text">${icon("music", 13)} ${escapeHtml(text)}</div>`;
  feedInner.appendChild(userEl);
  const botEl = el("div", "msg");
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div>
    <div class="status-ribbon"><div class="ribbon-row"><span class="spinner"></span><span class="ribbon-text"></span></div><div class="shimmer-bar"></div></div>
    <div class="answer"></div>`;
  botEl.querySelector(".ribbon-text").textContent = t("Writing the lyrics…");
  feedInner.appendChild(botEl);
  app.scrollFeedToBottom(true);
  const draft = await writeLyrics(text);
  botEl.querySelector(".status-ribbon").remove();
  mountEditor(botEl.querySelector(".answer"), text, draft, draft.limits || await musicLimits());
  app.scrollFeedToBottom(true);
}

async function writeLyrics(prompt) {
  try {
    const res = await apiFetch("/api/music/lyrics", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt }),
    });
    if (!res.ok) throw new Error(await errorMessage(res));
    return await res.json();
  } catch (err) {
    return { title: "", caption: prompt, lyrics: "", duration: 60, language: "", planned: false,
      notice: `${t("The lyrics could not be written: type them, or try again.")} (${err.message || err})` };
  }
}

function mountEditor(answer, prompt, draft, limits) {
  const form = el("form", "ms-editor");
  form.noValidate = true;
  form.setAttribute("aria-label", t("Lyrics editor"));
  const head = el("div", "ms-head");
  head.append(el("strong", "", t("Check the lyrics, then compose")));
  head.append(el("p", "ms-hint", t("Nothing is composed yet. Edit the words, the style and the length as you like.")));
  form.appendChild(head);
  const notice = el("div", "step-notice");
  notice.setAttribute("role", "status");
  notice.hidden = !draft.notice;
  notice.textContent = draft.notice ? t(draft.notice) : "";
  form.appendChild(notice);

  const title = el("input", "ms-input");
  title.type = "text";
  title.maxLength = 120;
  title.value = draft.title || "";
  title.autocomplete = "off";
  field(form, t("Title"), title);

  const style = el("textarea", "ms-input ms-style");
  style.rows = 2;
  style.maxLength = limits.max_caption_chars;
  style.value = draft.caption || "";
  const styleWrap = field(form, t("Style (genre, mood, instruments, voice)"), style, "");
  const styleCount = styleWrap.querySelector(".ms-hint");

  const instrumentalBox = el("label", "ms-check");
  const instrumental = el("input");
  instrumental.type = "checkbox";
  instrumental.checked = Boolean(draft.instrumental);
  instrumentalBox.append(instrumental, el("span", "", t("Instrumental (no words)")));
  form.appendChild(instrumentalBox);

  const lyrics = el("textarea", "ms-input ms-lyrics");
  lyrics.rows = 10;
  lyrics.spellcheck = true;
  lyrics.value = draft.instrumental ? "" : (draft.lyrics || "");
  const lyricsWrap = field(form, t("Lyrics"), lyrics);
  const tags = el("div", "ms-tags");
  tags.setAttribute("role", "group");
  tags.setAttribute("aria-label", t("Insert a section tag"));
  TAG_BUTTONS.forEach((name) => {
    const b = el("button", "ms-tag", `[${name}]`);
    b.type = "button";
    b.setAttribute("aria-label", `${t("Insert")} [${name}]`);
    b.addEventListener("click", () => insertTag(lyrics, name));
    tags.appendChild(b);
  });
  lyricsWrap.insertBefore(tags, lyrics);
  const meter = el("div", "ms-meter");
  meter.id = nextId("msm");
  meter.setAttribute("aria-live", "polite");
  const issues = el("ul", "ms-issues");
  issues.id = nextId("msi");
  const limitsLine = el("div", "ms-hint", `${t("Limits of the music model:")} ${limits.max_lyrics_chars} ${t("characters")} · ${limits.min_seconds}-${limits.max_seconds} s · ${t("about one sung line every")} ${limits.seconds_per_line} s`);
  limitsLine.id = nextId("msl");
  lyrics.setAttribute("aria-describedby", `${meter.id} ${issues.id} ${limitsLine.id}`);
  lyricsWrap.append(meter, issues, limitsLine);

  const row = el("div", "ms-row");
  form.appendChild(row);
  const duration = el("input", "ms-input");
  duration.type = "number";
  duration.inputMode = "numeric";
  duration.min = String(limits.min_seconds);
  duration.max = String(limits.max_seconds);
  duration.step = "5";
  duration.value = String(Math.round(draft.duration || limits.default_seconds));
  field(row, t("Length (seconds)"), duration);
  const language = el("input", "ms-input");
  language.type = "text";
  language.maxLength = 8;
  language.autocomplete = "off";
  language.value = draft.language && draft.language !== "unknown" ? draft.language : "";
  field(row, t("Language (it, en…)"), language);
  const more = el("details", "ms-more");
  more.appendChild(el("summary", "", t("More settings")));
  form.appendChild(more);
  const seed = el("input", "ms-input");
  seed.type = "number";
  seed.inputMode = "numeric";
  seed.min = "0";
  seed.placeholder = t("New each time");
  field(more, t("Seed (the same seed and settings give the same song)"), seed);

  const actions = el("div", "ms-actions");
  const compose = msButton(t("Compose"), "music", "primary");
  compose.type = "submit";
  const takes = msButton(t("Compose two takes (A/B)"), "copy");
  const rewrite = msButton(t("Write again"), "refresh");
  actions.append(compose, takes, rewrite);
  form.appendChild(actions);
  answer.appendChild(form);

  const edited = { dirty: false };
  const refresh = () => {
    const instr = instrumental.checked;
    lyrics.disabled = instr;
    tags.querySelectorAll("button").forEach((b) => { b.disabled = instr; });
    styleCount.textContent = `${style.value.length} / ${limits.max_caption_chars} ${t("characters")}`;
    const rep = checkLyrics(instr ? "[Instrumental]" : lyrics.value, duration.value, limits);
    meter.textContent = instr ? t("Instrumental: no lyrics are sung.")
      : `${rep.chars} / ${limits.max_lyrics_chars} ${t("characters")} · ${rep.lines} ${t("sung lines")}${rep.maxLines ? ` (${t("about")} ${rep.maxLines} ${t("fit in")} ${Math.round(duration.value)} s)` : ""}${rep.sections.length ? ` · ${rep.sections.join(", ")}` : ""}`;
    meter.classList.toggle("over", rep.chars > limits.max_lyrics_chars);
    issues.innerHTML = "";
    if (!instr) {
      rep.errors.forEach((m) => issues.appendChild(el("li", "ms-error", m)));
      rep.warnings.forEach((m) => issues.appendChild(el("li", "ms-warn", m)));
    }
    lyrics.setAttribute("aria-invalid", String(!instr && !rep.ok));
    return rep;
  };
  [style, lyrics, duration, instrumental].forEach((x) => x.addEventListener("input", () => { edited.dirty = true; refresh(); }));
  instrumental.addEventListener("change", refresh);
  refresh();
  // the on-screen keyboard: once the page has shrunk to it, the lyrics box comes back into view from its top
  lyrics.addEventListener("focus", () => setTimeout(() => {
    if (document.activeElement === lyrics) lyrics.scrollIntoView({ block: "nearest" });
  }, 350));

  const body = () => {
    const instr = instrumental.checked;
    const out = { prompt, caption: style.value.trim(), instrumental: instr, lyrics: instr ? "[Instrumental]" : lyrics.value };
    if (title.value.trim()) out.title = title.value.trim();
    if (language.value.trim()) out.language = language.value.trim().toLowerCase();
    const d = Number(duration.value);
    if (d) out.duration = d;
    if (seed.value !== "") out.seed = Number(seed.value);
    return app.chatJobBody(out);
  };
  const valid = () => {
    const rep = refresh();
    const d = Number(duration.value);
    if (!style.value.trim()) { showToastOrAlert(t("Describe the style first.")); style.focus(); return false; }
    if (!(d >= limits.min_seconds && d <= limits.max_seconds)) {
      showToastOrAlert(`${t("The length must be")} ${limits.min_seconds}-${limits.max_seconds} s`);
      duration.focus();
      return false;
    }
    if (!instrumental.checked && !lyrics.value.trim()) { showToastOrAlert(t("Write the lyrics, or choose Instrumental.")); lyrics.focus(); return false; }
    if (!instrumental.checked && !rep.ok) { lyrics.focus(); return false; }
    return true;
  };
  const lock = (how) => {
    form.querySelectorAll("input, textarea, button").forEach((x) => { x.disabled = true; });
    actions.replaceChildren(el("p", "ms-hint", how));
  };
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!valid()) return;
    const b = body();
    lock(t("Sent: composing the song below."));
    app.composeSong(() => submitJob("/api/music", b), t("Preparing the GPU and loading the music model…"));
  });
  takes.addEventListener("click", () => {
    if (!valid()) return;
    const b = body(); // two takes, two seeds: the server picks them (take A keeps a seed set here)
    lock(t("Sent: composing two takes below."));
    composeTakes(() => submitJob("/api/music/variants", b));
  });
  rewrite.addEventListener("click", async () => {
    if (edited.dirty && !window.confirm(t("Replace your edits with newly written lyrics?"))) return;
    rewrite.disabled = true;
    meter.textContent = t("Writing the lyrics…");
    const d = await writeLyrics(prompt);
    title.value = d.title || title.value;
    style.value = d.caption || style.value;
    lyrics.value = d.instrumental ? "" : (d.lyrics || "");
    instrumental.checked = Boolean(d.instrumental);
    if (d.duration) duration.value = String(Math.round(d.duration));
    notice.hidden = !d.notice;
    notice.textContent = d.notice ? t(d.notice) : "";
    edited.dirty = false;
    rewrite.disabled = false;
    refresh();
    lyrics.focus();
  });
}

function showToastOrAlert(msg) {
  if (app.showToast) app.showToast(msg);
  else window.alert(msg);
}

/** [Tag] on its own line at the cursor. */
function insertTag(area, name) {
  const v = area.value;
  const at = area.selectionStart ?? v.length;
  const before = v.slice(0, at);
  const after = v.slice(area.selectionEnd ?? at);
  const pre = before && !before.endsWith("\n") ? (before.endsWith("\n\n") ? "" : "\n\n") : (before && !before.endsWith("\n\n") ? "\n" : "");
  const ins = `${pre}[${name}]\n`;
  area.value = before + ins + after;
  const pos = before.length + ins.length;
  area.focus();
  area.setSelectionRange(pos, pos);
  area.dispatchEvent(new Event("input"));
}

// -- 2. two takes (A/B) --------------------------------------------------------------------------------------

/** Two takes side by side (stacked on a narrow screen), each followed until it is ready; "Keep this take" deletes
 * the other one after a confirmation. */
export async function composeTakes(start) {
  const botEl = el("div", "msg");
  botEl.innerHTML = `<div class="msg-label"><span>LocalMesh</span></div><div class="answer"></div>`;
  feedInner.appendChild(botEl);
  const answer = botEl.querySelector(".answer");
  const status = el("p", "ms-hint", t("Starting two takes…"));
  status.setAttribute("role", "status");
  answer.appendChild(status);
  app.scrollFeedToBottom(true);
  try {
    const res = await start();
    if (!res.ok) throw new Error(await errorMessage(res));
    const out = await res.json();
    if (out.partial) {
      // take A is being made, take B was refused (the server says why): never a silent half pair
      status.className = "error-text";
      status.textContent = `${t("Only take A is being made. Take B was not started:")} ${out.error?.message || ""}`;
    } else {
      status.textContent = t("Two takes of the same lyrics and style, with different seeds. Listen, then keep one.");
    }
    answer.appendChild(takesGrid(out.data || []));
  } catch (err) {
    status.className = "error-text";
    status.textContent = `${t("Music not created:")} ${err.message || err}`;
  }
  app.scrollFeedToBottom(true);
}

function takesGrid(jobs) {
  const grid = el("div", "ms-ab");
  const cards = {};
  jobs.forEach((job) => {
    const card = el("section", "ms-take");
    const letter = job.variant || (Object.keys(cards).length ? "B" : "A");
    const h = el("h3", "ms-take-title", `${t("Take")} ${letter}`);
    h.id = nextId("mst");
    card.setAttribute("aria-labelledby", h.id);
    card.dataset.id = job.id;
    const line = el("p", "ms-hint", t("Waiting for the GPU…"));
    line.setAttribute("role", "status");
    card.append(h, line);
    grid.appendChild(card);
    cards[job.id] = card;
    followTake(job, card, line, (keptId, deleted) => {
      deleted.forEach((id) => {
        const other = cards[id];
        if (!other) return;
        other.replaceChildren(el("h3", "ms-take-title", other.querySelector(".ms-take-title")?.textContent || t("Take")),
          el("p", "ms-hint", t("Deleted from the library.")));
        other.classList.add("gone");
      });
      cards[keptId]?.classList.add("kept");
    });
  });
  return grid;
}

async function followTake(job, card, line, onKept) {
  const t0 = performance.now();
  try {
    job = await app.pollMusic(job, (j) => {
      line.textContent = app.musicStatus(j, Math.round((performance.now() - t0) / 1000));
    });
    if (job.status === "cancelled") throw new Error(t("Stopped"));
    if (job.status !== "completed") throw new Error(job.error?.message || job.status);
    const audio = el("audio", "gen-audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.setAttribute("aria-label", `${card.querySelector(".ms-take-title").textContent}: ${job.title || ""}`);
    audio.src = await app.songUrl(job);
    line.textContent = `${Math.round(job.duration || 0)} s · ${t("Seed")} ${job.seed ?? "?"}`;
    card.insertBefore(audio, line);
    decorateSong(card, job, { context: "chat", onKept });
  } catch (err) {
    line.className = "error-text";
    line.textContent = `${t("Music not created:")} ${err.message || err}`;
  }
}

// -- 3. a finished song: its parameters, again, another style, keep -----------------------------------------

const PARAM_ROWS = [
  ["caption", "Style"], ["duration", "Length"], ["language", "Language"], ["bpm", "Tempo (BPM)"], ["seed", "Seed"],
  ["steps", "Steps"], ["model", "Model"], ["model_version", "Model version"], ["lm", "Lyrics planner"], ["variant", "Take"],
];

/** The song's actions under it (chat or Library): Details (the parameters it was made with), Same settings again,
 * Same lyrics, another style, and for a take of an A/B pair, Keep this take. `song`: the job snapshot or the library
 * item's extra with its id. */
export function decorateSong(container, song, opts = {}) {
  if (!song || !song.id) return;
  const context = opts.context || "chat";
  const bar = el("div", "ms-song-actions");
  const details = msButton(t("Details"), "info");
  const panelId = nextId("msd");
  details.setAttribute("aria-expanded", "false");
  details.setAttribute("aria-controls", panelId);
  const again = msButton(t("Same settings again"), "refresh");
  const restyle = msButton(t("Same lyrics, another style"), "edit");
  bar.append(details, again, restyle);
  let keep = null;
  if (song.group_id) {
    keep = msButton(t("Keep this take"), "check", "primary");
    bar.prepend(keep); // the decision a take is for comes first
  }
  const panel = el("div", "ms-params");
  panel.id = panelId;
  panel.hidden = true;
  const dl = el("dl");
  PARAM_ROWS.forEach(([k, label]) => {
    const v = song[k];
    dl.append(el("dt", "", t(label)), el("dd", "", v == null || v === "" ? t("not recorded") : k === "duration" ? `${Math.round(v)} s` : String(v)));
  });
  panel.appendChild(dl);
  const form = el("form", "ms-restyle");
  form.hidden = true;
  container.append(bar, panel, form);

  details.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    details.setAttribute("aria-expanded", String(!panel.hidden));
  });
  const canAgain = song.seed != null && Boolean(song.caption);
  if (!canAgain) {
    again.disabled = true;
    again.title = t("This song was made before its settings were stored.");
  }
  if (!song.lyrics) restyle.disabled = true;

  again.addEventListener("click", () => remake(`/api/music/${encodeURIComponent(song.id)}/again`, {}, context, false));
  restyle.addEventListener("click", () => {
    if (!form.hidden) { form.hidden = true; restyle.setAttribute("aria-expanded", "false"); return; }
    buildRestyleForm(form, song, context, () => { form.hidden = true; restyle.setAttribute("aria-expanded", "false"); restyle.focus(); });
    form.hidden = false;
    restyle.setAttribute("aria-expanded", "true");
    form.querySelector("textarea")?.focus();
  });
  if (keep) {
    keep.addEventListener("click", async () => {
      const mine = song.variant || "A";
      const other = mine === "A" ? "B" : "A";
      if (!window.confirm(t(`Keep take ${mine}? Take ${other} is deleted from the library; this cannot be undone.`))) return;
      keep.disabled = true;
      try {
        const res = await apiFetch(`/api/music/${encodeURIComponent(song.id)}/keep`, { method: "POST" });
        if (res.status === 409) {
          const why = await errorMessage(res);
          keep.disabled = false;
          app.showToast?.(/still being made/.test(why) ? t("The other take is still being made: keep one when both are ready.") : why);
          return;
        }
        if (!res.ok) throw new Error(await errorMessage(res));
        const out = await res.json();
        keep.replaceWith(el("span", "ms-kept", t("Kept")));
        app.showToast?.(out.deleted.length ? t("The other take was deleted.") : t("Kept"));
        opts.onKept?.(song.id, out.deleted || []);
        bar.querySelector("button")?.focus();
      } catch (err) {
        keep.disabled = false;
        app.showToast?.(`${t("Could not delete the other take:")} ${err.message || err}`);
      }
    });
  }
}

function buildRestyleForm(form, song, context, close) {
  form.innerHTML = "";
  form.noValidate = true;
  const area = el("textarea", "ms-input ms-style");
  area.rows = 2;
  area.maxLength = (limitsCache || FALLBACK_LIMITS).max_caption_chars;
  area.value = song.caption || "";
  field(form, t("New style (the lyrics stay exactly the same)"), area);
  const actions = el("div", "ms-actions");
  const go = msButton(t("Compose"), "music", "primary");
  go.type = "submit";
  const two = msButton(t("Two takes (A/B)"), "copy");
  const cancel = msButton(t("Cancel"), "x");
  actions.append(go, two, cancel);
  form.appendChild(actions);
  const send = (variants) => {
    const caption = area.value.trim();
    if (!caption) { showToastOrAlert(t("Describe the new style.")); area.focus(); return; }
    close();
    remake(`/api/music/${encodeURIComponent(song.id)}/restyle`, { caption, variants }, context, variants === 2);
  };
  form.onsubmit = (e) => { e.preventDefault(); send(1); };
  two.addEventListener("click", () => send(2));
  cancel.addEventListener("click", close);
}

function remake(url, fields, context, pair) {
  // in a chat the new song is followed there; from the Library it goes to the song's own chat and to Activity
  const body = context === "chat" && app.chatJobBody ? app.chatJobBody(fields) : fields;
  const start = () => submitJob(url, body);
  if (context === "chat" && app.composeSong) {
    if (pair) composeTakes(start);
    else app.composeSong(start, t("Preparing the GPU and loading the music model…"));
    return;
  }
  start().then(async (res) => {
    if (!res.ok) throw new Error(await errorMessage(res));
    showToastOrAlert(pair ? t("Two takes started: they appear in Activity and then in the Library.")
      : t("Started: it appears in Activity and then in the Library."));
  }).catch((err) => showToastOrAlert(`${t("Music not created:")} ${err.message || err}`));
}
