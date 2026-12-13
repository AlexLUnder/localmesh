// Photo to clip (#155): from a Library image or a photo attached in a chat, a sheet with the prompt, the format
// (16:9, 9:16, 1:1 or the photo's own), the duration the node allows, the quality (draft or final), an optional seed
// and a crop preview showing exactly the part of the photo the format keeps.
//
// * The crop is the largest one of the format inside the photo; it moves by dragging (pointer events, also touch)
//   or with the arrow keys on the focused frame (Shift for bigger steps, Home/End to the edges) and the arrow
//   buttons below it (44 px). Its position is announced through the sheet's live line.
// * The crop goes to the server as fractions of the photo (x, y, w, h): the server checks it and cuts the photo
//   before the first frame reaches the video worker, so the preview and the clip match.
// * The dialog is projects.js' openDialog: a bottom sheet below 600 px, centred above; focus trapped and given back.
import { apiFetch, submitJob } from "/assets/api.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { createUrlPool, libFileUrl, needsAuth } from "/assets/library-media.js";

export const FORMATS = ["16:9", "9:16", "1:1", "source"];
/** quality -> steps and the clip's native (portrait) size, as the server maps them (runtime/video_crop.py) */
export const QUALITIES = { draft: { steps: 20, native: [544, 960] }, final: { steps: 40, native: [704, 1280] } };
const SEED_MAX = 2 ** 31 - 1;

/** width / height of a format; "source" is the photo's own. */
export function formatRatio(format, srcW, srcH) {
  if (format === "source") return srcW / srcH;
  const [w, h] = String(format).split(":").map(Number);
  return w / h;
}

/** The largest crop of `ratio` inside a srcW x srcH photo, centred, as fractions {x, y, w, h}. */
export function centredCrop(srcW, srcH, ratio) {
  if (srcW / srcH > ratio) {
    const w = (srcH * ratio) / srcW;
    return { x: (1 - w) / 2, y: 0, w, h: 1 };
  }
  const h = srcW / ratio / srcH;
  return { x: 0, y: (1 - h) / 2, w: 1, h };
}

/** The crop moved by (dx, dy) fractions of the photo, kept inside it. */
export function moveCrop(crop, dx, dy) {
  const clamp = (v, max) => Math.min(Math.max(0, v), Math.max(0, max));
  return { ...crop, x: clamp(crop.x + dx, 1 - crop.w), y: clamp(crop.y + dy, 1 - crop.h) };
}

/** The crop as sent: six decimals, never past the photo's edge. */
export function roundCrop(c) {
  const r = (v) => Math.round(v * 1e6) / 1e6;
  const w = r(c.w), h = r(c.h);
  return { x: Math.min(r(c.x), r(1 - w)), y: Math.min(r(c.y), r(1 - h)), w, h };
}

/** The clip's size for a w:h shape (the server's clip_size: native shapes exact, others the same pixel count). */
export function clipSize(w, h, native = [704, 1280]) {
  const [short, long] = native;
  const r = w / h;
  if (Math.abs(r - short / long) < 0.02) return [short, long];
  if (Math.abs(r - long / short) < 0.06) return [long, short];
  const k = Math.sqrt((short * long) / (w * h));
  const snap = (v) => Math.max(256, Math.min(Math.max(long, 1280), Math.floor((v * k) / 32) * 32));
  return [snap(w), snap(h)];
}

/** "4:3" for a photo whose ratio is close to a small fraction, else "1.62:1". */
export function ratioLabel(w, h) {
  const r = w / h;
  for (let d = 1; d <= 16; d++) {
    const n = Math.round(r * d);
    if (n > 0 && Math.abs(n / d - r) / r < 0.01) return `${n}:${d}`;
  }
  return `${r.toFixed(2)}:1`;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(t("Could not load the photo.")));
    img.src = src;
  });
}

/** A photo file as Base64 JPEG, at most `maxDim` px a side (upright: the browser applies the EXIF orientation). */
export async function photoToBase64(file, maxDim = 1600) {
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImage(url);
    const k = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(img.naturalWidth * k));
    c.height = Math.max(1, Math.round(img.naturalHeight * k));
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.92).split(",")[1] || "";
  } finally {
    URL.revokeObjectURL(url);
  }
}

let limitsCache = null;
async function videoLimits() {
  if (limitsCache) return limitsCache;
  try {
    const res = await apiFetch("/api/media");
    const v = res.ok ? (await res.json()).video : null;
    if (v) limitsCache = { maxSeconds: Math.max(1, Number(v.max_seconds) || 5) };
  } catch (_) { /* offline: the default below */ }
  return limitsCache || { maxSeconds: 5 };
}

let sheetSeq = 0;

/**
 * Open the sheet. `source`: { kind: "library", item } or { kind: "file", file, name }. `submit(body)` sends the
 * request (the caller adds the chat fields) and resolves to true when it started, or throws with the reason.
 * `openDialog` is projects.js' dialog; `returnTo` gets the focus back.
 */
export function openClipSheet({ source, submit, openDialog, returnTo = null, preset = {} }) {
  const n = ++sheetSeq;
  const pool = createUrlPool();
  let photo = null; // { w, h }
  let format = FORMATS.includes(preset.aspect) ? preset.aspect : "9:16";
  let crop = null;
  let drag = null;
  let els = {};

  const dlg = openDialog({
    title: t("Make a clip"),
    returnTo,
    className: "pdlg-clip",
    build: (body) => {
      body.innerHTML = `
        <label class="pdlg-label" for="clipPrompt${n}">${t("What happens in the clip")}</label>
        <textarea id="clipPrompt${n}" class="pdlg-input clip-prompt" rows="3" maxlength="4000" required
          placeholder="${t("e.g. the camera slowly pulls back, the waves move")}"></textarea>
        <fieldset class="clip-field">
          <legend class="pdlg-label">${t("Format")}</legend>
          <div class="clip-seg clip-formats" role="radiogroup"></div>
        </fieldset>
        <div class="clip-crop">
          <div class="clip-stage-wrap"><div class="clip-stage">
            <div class="clip-loading">${t("Loading the photo…")}</div>
            <div class="clip-frame" tabindex="0" hidden></div>
          </div></div>
          <p class="pdlg-hint clip-pos" id="clipPos${n}" aria-live="polite"></p>
          <div class="clip-nudge" role="group" aria-label="${t("Move the crop")}">
            <button type="button" class="clip-nudge-btn" data-dx="-1" data-dy="0">${icon("chevron-left", 18)}<span class="sr-only">${t("Move the crop left")}</span></button>
            <button type="button" class="clip-nudge-btn" data-dx="0" data-dy="-1">${icon("chevron-up", 18)}<span class="sr-only">${t("Move the crop up")}</span></button>
            <button type="button" class="clip-nudge-btn" data-dx="0" data-dy="1">${icon("chevronDown", 18)}<span class="sr-only">${t("Move the crop down")}</span></button>
            <button type="button" class="clip-nudge-btn" data-dx="1" data-dy="0">${icon("chevron-right", 18)}<span class="sr-only">${t("Move the crop right")}</span></button>
            <button type="button" class="clip-nudge-btn clip-centre">${t("Centre")}</button>
          </div>
        </div>
        <label class="pdlg-label" for="clipSecs${n}">${t("Duration")} <output class="clip-secs-out" for="clipSecs${n}"></output></label>
        <input id="clipSecs${n}" class="clip-range" type="range" min="1" step="1">
        <fieldset class="clip-field">
          <legend class="pdlg-label">${t("Quality")}</legend>
          <div class="pdlg-choices clip-quality">
            <label class="pdlg-choice"><input type="radio" name="clipQ${n}" value="draft"><span><span>${t("Draft")}</span><small class="clip-q-draft"></small></span></label>
            <label class="pdlg-choice"><input type="radio" name="clipQ${n}" value="final"><span><span>${t("Final")}</span><small class="clip-q-final"></small></span></label>
          </div>
        </fieldset>
        <label class="pdlg-label" for="clipSeed${n}">${t("Seed (optional)")}</label>
        <input id="clipSeed${n}" class="pdlg-input clip-seed" type="number" inputmode="numeric" min="0" max="${SEED_MAX}" step="1"
          placeholder="${t("Random")}" aria-describedby="clipSeedHint${n}">
        <p class="pdlg-hint" id="clipSeedHint${n}">${t("The same seed with the same settings makes the same clip.")}</p>
        <p class="pdlg-error clip-error" role="alert" hidden></p>`;
    },
    actions: [
      { label: t("Cancel") },
      { label: t("Make the clip"), kind: "primary", id: "make", run: (b) => onMake(b) },
    ],
  });
  const root = dlg.el;
  const q = (s) => root.querySelector(s);
  els = {
    prompt: q(".clip-prompt"), formats: q(".clip-formats"), stage: q(".clip-stage"), frame: q(".clip-frame"),
    pos: q(".clip-pos"), secs: q(".clip-range"), secsOut: q(".clip-secs-out"), seed: q(".clip-seed"), error: q(".clip-error"),
    loading: q(".clip-loading"),
  };
  els.frame.setAttribute("aria-label", t("Crop: drag it, or use the arrow keys to move it"));
  els.frame.setAttribute("aria-describedby", `clipPos${n}`);
  els.prompt.value = preset.prompt || "";
  els.seed.value = Number.isInteger(preset.seed) ? String(preset.seed) : "";
  const quality = preset.quality === "final" ? "final" : "draft";
  root.querySelector(`input[name="clipQ${n}"][value="${quality}"]`).checked = true;
  root.querySelectorAll(`input[name="clipQ${n}"]`).forEach((r) => r.addEventListener("change", paintSizes));
  // the dialog's own close (Cancel, ×, Esc, backdrop) also frees the photo's object URL
  const obs = new MutationObserver(() => { if (!root.isConnected) { pool.release(); obs.disconnect(); } });
  obs.observe(document.body, { childList: true });

  videoLimits().then(({ maxSeconds }) => {
    els.secs.max = String(maxSeconds);
    els.secs.value = String(Math.min(maxSeconds, Number(preset.seconds) || Math.min(5, maxSeconds)));
    paintSecs();
  });
  els.secs.addEventListener("input", paintSecs);
  function paintSecs() {
    const v = Number(els.secs.value) || 1;
    els.secsOut.textContent = `${v} s`;
    els.secs.setAttribute("aria-valuetext", `${v} s`);
  }

  function paintFormats() {
    els.formats.innerHTML = "";
    FORMATS.forEach((f) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "clip-seg-btn";
      b.setAttribute("role", "radio");
      b.dataset.format = f;
      const on = f === format;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
      b.textContent = f === "source" ? (photo ? `${t("Original")} ${ratioLabel(photo.w, photo.h)}` : t("Original")) : f;
      b.addEventListener("click", () => setFormat(f, true));
      els.formats.appendChild(b);
    });
  }
  // a radio group: one tab stop, the arrow keys move the choice
  els.formats.addEventListener("keydown", (e) => {
    const i = FORMATS.indexOf(format);
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    setFormat(FORMATS[(i + step + FORMATS.length) % FORMATS.length], true);
  });
  function setFormat(f, focus) {
    format = f;
    if (photo) crop = centredCrop(photo.w, photo.h, formatRatio(format, photo.w, photo.h));
    paintFormats();
    paintCrop();
    paintSizes();
    if (focus) els.formats.querySelector(`[data-format="${CSS.escape(f)}"]`)?.focus();
  }

  function paintSizes() {
    const ratio = photo ? formatRatio(format, photo.w, photo.h) : formatRatio(format === "source" ? "16:9" : format, 16, 9);
    for (const [name, qv] of Object.entries(QUALITIES)) {
      const [w, h] = clipSize(ratio, 1, qv.native);
      const el = root.querySelector(`.clip-q-${name}`);
      if (el) el.textContent = `${w}×${h} · ${qv.steps} ${t("steps")} · ${name === "draft" ? t("faster") : t("sharper, takes longer")}`;
    }
  }

  // -- the crop preview ------------------------------------------------------------------------------------
  function paintCrop() {
    if (!photo || !crop) return;
    const f = els.frame;
    f.hidden = false;
    f.style.left = `${crop.x * 100}%`;
    f.style.top = `${crop.y * 100}%`;
    f.style.width = `${crop.w * 100}%`;
    f.style.height = `${crop.h * 100}%`;
    const moveX = crop.w < 0.999, moveY = crop.h < 0.999;
    root.querySelectorAll(".clip-nudge-btn[data-dx]").forEach((b) => {
      b.disabled = Number(b.dataset.dx) ? !moveX : !moveY;
    });
    root.querySelector(".clip-centre").disabled = !moveX && !moveY;
    const pct = (v, room) => (room > 1e-6 ? Math.round((v / room) * 100) : 0);
    els.pos.textContent = moveX ? `${t("Crop position")}: ${pct(crop.x, 1 - crop.w)}% ${t("from the left")}`
      : moveY ? `${t("Crop position")}: ${pct(crop.y, 1 - crop.h)}% ${t("from the top")}`
        : t("The whole photo fits this format.");
  }

  function nudge(dx, dy, big) {
    if (!crop) return;
    const step = big ? 0.1 : 0.02;
    crop = moveCrop(crop, dx * step, dy * step);
    paintCrop();
  }
  root.querySelectorAll(".clip-nudge-btn[data-dx]").forEach((b) => b.addEventListener("click", (e) => nudge(Number(b.dataset.dx), Number(b.dataset.dy), e.shiftKey)));
  root.querySelector(".clip-centre").addEventListener("click", () => {
    if (!photo) return;
    crop = centredCrop(photo.w, photo.h, formatRatio(format, photo.w, photo.h));
    paintCrop();
  });
  els.frame.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) { e.preventDefault(); nudge(d[0], d[1], e.shiftKey); return; }
    if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const edge = e.key === "Home" ? -1 : 1;
      crop = moveCrop(crop, crop.w < 0.999 ? edge : 0, crop.h < 0.999 ? edge : 0);
      paintCrop();
    }
  });
  // drag anywhere on the photo: the frame follows the pointer (touch included: touch-action none on the stage)
  els.stage.addEventListener("pointerdown", (e) => {
    if (!crop || (e.pointerType === "mouse" && e.button !== 0)) return;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, crop: { ...crop } };
    els.stage.setPointerCapture(e.pointerId);
    els.stage.classList.add("dragging");
    els.frame.focus({ preventScroll: true });
    e.preventDefault();
  });
  els.stage.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const r = els.stage.getBoundingClientRect();
    crop = moveCrop(drag.crop, (e.clientX - drag.x) / r.width, (e.clientY - drag.y) / r.height);
    paintCrop();
  });
  const endDrag = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    els.stage.classList.remove("dragging");
  };
  els.stage.addEventListener("pointerup", endDrag);
  els.stage.addEventListener("pointercancel", endDrag);

  async function showPhoto() {
    let src;
    if (source.kind === "library") {
      src = needsAuth() ? await pool.fetch(libFileUrl(source.item, "image.png")) : libFileUrl(source.item, "image.png");
    } else {
      src = URL.createObjectURL(source.file);
      const revoke = () => URL.revokeObjectURL(src);
      const o = new MutationObserver(() => { if (!root.isConnected) { revoke(); o.disconnect(); } });
      o.observe(document.body, { childList: true });
    }
    const img = await loadImage(src);
    img.className = "clip-photo";
    img.alt = t("The photo the clip starts from");
    img.draggable = false;
    photo = { w: img.naturalWidth, h: img.naturalHeight };
    els.loading.remove();
    els.stage.prepend(img);
    const ratio = formatRatio(format, photo.w, photo.h);
    crop = centredCrop(photo.w, photo.h, ratio);
    if (preset.crop && typeof preset.crop === "object") {
      // "same settings again": the stored crop, if it still fits this format
      const p = preset.crop;
      if (Math.abs(p.w - crop.w) < 0.002 && Math.abs(p.h - crop.h) < 0.002) crop = moveCrop(crop, p.x - crop.x, p.y - crop.y);
    }
    paintFormats();
    paintCrop();
    paintSizes();
  }
  paintFormats();
  paintSizes();
  showPhoto().catch((err) => {
    els.loading.textContent = err.message || t("Could not load the photo.");
    root.querySelector(".clip-crop").classList.add("clip-crop-failed");
  });
  els.prompt.focus();

  function showError(msg, field) {
    els.error.textContent = msg;
    els.error.hidden = !msg;
    [els.prompt, els.seed].forEach((f) => f.removeAttribute("aria-invalid"));
    if (field) { field.setAttribute("aria-invalid", "true"); field.focus(); }
  }

  async function onMake(btn) {
    const prompt = els.prompt.value.trim();
    if (!prompt) { showError(t("Describe what happens in the clip."), els.prompt); return false; }
    const seedText = els.seed.value.trim();
    const seed = seedText === "" ? null : Number(seedText);
    if (seed !== null && !(Number.isInteger(seed) && seed >= 0 && seed <= SEED_MAX)) {
      showError(t("The seed must be a whole number from 0 to 2147483647."), els.seed);
      return false;
    }
    if (!photo || !crop) { showError(t("The photo is not loaded yet.")); return false; }
    showError("");
    const body = {
      prompt,
      seconds: String(Number(els.secs.value) || 1),
      aspect: format,
      quality: root.querySelector(`input[name="clipQ${n}"]:checked`)?.value || "draft",
      crop: roundCrop(crop),
    };
    if (seed !== null) body.seed = seed;
    btn.disabled = true;
    try {
      if (source.kind === "library") body.input_reference_library_id = source.item.id;
      else body.input_reference_base64 = await photoToBase64(source.file);
      await submit(body);
      return true;
    } catch (err) {
      showError(`${t("Clip not started:")} ${err.message || err}`);
      return false;
    } finally {
      btn.disabled = false;
    }
  }

  return dlg;
}

/** The settings of a clip as "same settings again" sends them (the clip's stored effective parameters). */
export function sameSettingsBody(settings) {
  const s = settings || {};
  const body = { prompt: s.prompt, seconds: String(s.seconds || 5) };
  for (const k of ["aspect", "crop", "quality", "seed", "input_reference_id", "source_library_id", "negative_prompt"]) {
    if (s[k] !== null && s[k] !== undefined) body[k] = s[k];
  }
  return body;
}

/** POST a clip (with a resubmit key): the job snapshot, or an Error with the server's reason. */
export async function startClip(body) {
  const res = await submitJob("/v1/videos", body);
  if (!res.ok) {
    let m = `HTTP ${res.status}`;
    try {
      const d = await res.json();
      m = (d.error && d.error.message) || (typeof d.detail === "string" ? d.detail : m);
    } catch (_) { /* not JSON */ }
    throw new Error(m);
  }
  return res.json();
}
