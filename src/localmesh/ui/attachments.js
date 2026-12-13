// Files attached to the composer (#159, moved out of app.js): the chips, images resized before upload, documents
// uploaded to the chat (POST /api/upload, /api/upload/binary) and removed again.
import { apiFetch, errorMessage } from "/assets/api.js";
import { openClipSheet } from "/assets/clip-sheet.js";
import { t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";
import { sendVideoPrompt } from "/assets/media-jobs.js";
import { openDialog } from "/assets/projects.js";
import { state } from "/assets/state.js";
import { attachmentsEl, canvas, media, mediaTurn, promptInput, showToast } from "/assets/app.js";

// Attachments: chips with name, size and an × that takes the file out of the chat before the next message
const fmtSize = (bytes) => {
  const lang = document.documentElement.lang || undefined;
  const n = Number(bytes) || 0;
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toLocaleString(lang, { maximumFractionDigits: 1 })} MB`;
  return `${Math.max(1, Math.round(n / 1024)).toLocaleString(lang)} KB`;
};
export function renderAttachments() {
  const hadFocus = attachmentsEl.contains(document.activeElement);
  attachmentsEl.innerHTML = "";
  state.attachedFiles.forEach((f, i) => {
    const chip = document.createElement("span");
    chip.className = "att-chip";
    chip.innerHTML = `${icon(/\.(png|jpe?g|webp|gif)$/i.test(f.name) ? "image" : "file", 14)}<span class="att-name" data-no-i18n></span>`
      + `<span class="att-size" data-no-i18n></span><button class="chip-x" type="button">${icon("x", 14)}</button>`;
    chip.querySelector(".att-name").textContent = f.name;
    chip.querySelector(".att-name").title = f.name;
    chip.querySelector(".att-size").textContent = fmtSize(f.size);
    const x = chip.querySelector(".chip-x");
    if (f.file && media.video) x.before(clipChipButton(f));
    x.setAttribute("aria-label", `${t("Remove")}: ${f.name}`);
    x.addEventListener("click", () => removeAttachment(f, i));
    attachmentsEl.appendChild(chip);
  });
  if (hadFocus && !attachmentsEl.contains(document.activeElement)) promptInput.focus();
}
// Photo to clip (#155): an attached photo becomes the first frame of a clip made in this chat
function clipChipButton(f) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip-x chip-clip";
  b.innerHTML = icon("film", 14);
  b.setAttribute("aria-label", `${t("Make a clip")}: ${f.name}`);
  b.title = t("Make a clip");
  b.addEventListener("click", () => openClipSheet({
    source: { kind: "file", file: f.file, name: f.name }, openDialog, returnTo: b,
    preset: { prompt: promptInput.value.trim() },
    submit: async (body) => {
      // the clip is a turn of this chat, with its progress, Stop and result in the feed (and in Activity)
      mediaTurn((text) => sendVideoPrompt(text, body), body.prompt);
    },
  }));
  return b;
}
async function removeAttachment(file, index) {
  try {
    const res = await apiFetch("/api/upload/remove", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, filename: file.stored || file.name }),
    });
    if (!res.ok) throw new Error(await errorMessage(res));
  } catch (err) {
    showToast(t("Could not remove the attachment:") + " " + (err.message || err));
    return;
  }
  state.attachedFiles = state.attachedFiles.filter((f) => f !== file);
  renderAttachments();
  // the focus goes to the next chip's ×, or back to the text
  const xs = attachmentsEl.querySelectorAll(".chip-x");
  (xs[Math.min(index, xs.length - 1)] || promptInput).focus();
  showToast(`${t("Removed")}: ${file.name}`);
}
async function resizeImageToBase64(file, maxDim = 1024) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      let { width, height } = img;
      if (width > maxDim || height > maxDim) {
        const scale = maxDim / Math.max(width, height);
        width = Math.max(1, Math.round(width * scale));
        height = Math.max(1, Math.round(height * scale));
      }
      const c = document.createElement("canvas");
      c.width = width;
      c.height = height;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0, width, height);
      const dataUrl = c.toDataURL("image/jpeg", 0.86);
      const b64 = dataUrl.split(",")[1] || "";
      const safeName = file.name.replace(/\.(png|webp|gif|jpeg|jpg)$/i, ".jpg");
      resolve({ b64, filename: safeName.endsWith(".jpg") ? safeName : `${safeName}.jpg` });
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}
export async function uploadFileObj(file) {
  if (!file) return;
  const lower = file.name.toLowerCase();
  const isImage =
    lower.endsWith(".png") ||
    lower.endsWith(".jpg") ||
    lower.endsWith(".jpeg") ||
    lower.endsWith(".webp") ||
    lower.endsWith(".gif");
  const isBinary = lower.endsWith(".pdf") || lower.endsWith(".xlsx") || isImage;
  try {
    let res;
    let uploadName = file.name;
    if (isImage) {
      // Resize Retina / high-res images to max 1024px so Vision models stay fast and within ctx_size
      const resized = await resizeImageToBase64(file, 1024);
      uploadName = resized.filename;
      res = await apiFetch("/api/upload/binary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content_base64: resized.b64 }),
      });
    } else if (isBinary) {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binStr = "";
      for (let i = 0; i < bytes.length; i++) binStr += String.fromCharCode(bytes[i]);
      res = await apiFetch("/api/upload/binary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content_base64: btoa(binStr) }),
      });
    } else {
      res = await apiFetch("/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, filename: uploadName, content: await file.text() }),
      });
    }
    if (!res.ok) {
      const err = await res.json();
      showToast(err.detail || "File upload error.");
      return;
    }
    const upData = await res.json();
    const stored = upData.stored_name || uploadName;
    state.attachedFiles = state.attachedFiles.filter((f) => f.name !== uploadName && f.name !== stored && f.stored !== stored);
    // a photo keeps its File in this tab: "Make a clip" (#155) starts from it
    state.attachedFiles.push({ name: uploadName, size: file.size, stored, ...(isImage ? { file } : {}) });
    renderAttachments();
    if (upData.ui_artifact) canvas.register([upData.ui_artifact], true);
    showToast(`Attached locally: ${uploadName}`);
  } catch (err) {
    showToast("Error reading file: " + err);
  }
}
