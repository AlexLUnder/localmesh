// Canvas & Artifact Renderer Module for LocalMesh
import { icon } from "/assets/icons.js";
import { t } from "/assets/i18n.js";

export const ARTIFACT_ICONS = {
  html: icon("layout", 14),
  mermaid: icon("network", 14),
  model3d: icon("cpu", 14),
  svg: icon("image", 14),
  image: icon("chart", 14),
  code: icon("code", 14),
  document: icon("file", 14),
  csv: icon("chart", 14),
  output: icon("terminal", 14),
};

export function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** Copy text to the clipboard; falls back to execCommand on insecure origins (http://LAN-IP). */
export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) {}
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch (_) {
    return false;
  }
}

// highlight.js (vendored, /assets/highlight.min.js, ~190 languages) when loaded; the small built-in tokenizer otherwise
function highlightCode(code, lang = "") {
  const hljs = window.hljs;
  const l = (lang || "").toLowerCase();
  if (hljs && l && l !== "text" && hljs.getLanguage(l)) {
    try {
      return hljs.highlight(String(code || ""), { language: l, ignoreIllegals: true }).value;
    } catch (_) { /* fall through */ }
  }
  if (hljs && !l && String(code || "").length < 20000) {
    try {
      return hljs.highlightAuto(String(code || "")).value;
    } catch (_) { /* fall through */ }
  }
  return highlightCodeHtml(code, lang);
}

export function highlightCodeHtml(code, lang = "") {
  const raw = String(code || "");
  const lower = (lang || "").toLowerCase();
  if (!lower || lower === "text") return escapeHtml(raw);

  // Single-pass tokenizer so generated <span class="..."> tags are NEVER re-tokenized
  const hashCommentLangs = new Set(["py", "python", "sh", "bash", "zsh", "yaml", "yml", "toml", "ruby", "rb", "r", "dockerfile"]);
  const tokenRe = hashCommentLangs.has(lower)
    ? /(#[^\n]*|\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\\n])*`|\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|try|except|with|async|await|const|let|var|function|SELECT|FROM|WHERE|GROUP BY|ORDER BY)\b|\b\d+(?:\.\d+)?\b)/g
    : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\\n])*`|\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|try|except|with|async|await|const|let|var|function|SELECT|FROM|WHERE|GROUP BY|ORDER BY)\b|\b\d+(?:\.\d+)?\b)/g;

  let out = "";
  let lastIdx = 0;
  let m;
  while ((m = tokenRe.exec(raw)) !== null) {
    if (m.index > lastIdx) {
      out += escapeHtml(raw.slice(lastIdx, m.index));
    }
    const tok = m[0];
    let cls = "tok-kw";
    if (tok.startsWith("//") || tok.startsWith("/*") || tok.startsWith("#")) {
      cls = "tok-com";
    } else if (tok.startsWith('"') || tok.startsWith("'") || tok.startsWith("`")) {
      cls = "tok-str";
    } else if (/^\d/.test(tok)) {
      cls = "tok-num";
    }
    out += `<span class="${cls}">${escapeHtml(tok)}</span>`;
    lastIdx = tokenRe.lastIndex;
  }
  if (lastIdx < raw.length) {
    out += escapeHtml(raw.slice(lastIdx));
  }
  return out;
}

function formatInlineMarkdown(text) {
  return text
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function splitTableRow(line) {
  const trimmed = line.trim();
  const stripped = trimmed.replace(/^\|/, "").replace(/\|$/, "");
  return stripped.split("|").map((c) => c.trim());
}

const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/;

export function renderMarkdown(text, onToast) {
  const thinkBlocks = [];
  const rawWithoutThink = String(text || "").replace(/<think>([\s\S]*?)<\/think>/gi, (_, inner) => {
    const idx = thinkBlocks.length;
    thinkBlocks.push(inner.trim());
    return `\n@@THINKBLOCK_${idx}@@\n`;
  });

  const blocks = [];
  const blockLangs = [];
  // Extract raw code blocks BEFORE escapeHtml to prevent double-escaping (&lt;) and keep Copy raw
  // Also handle a trailing unclosed ```lang block cleanly (e.g. after Stop or token limit)
  const fencedClosed = rawWithoutThink.replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(code.trim());
    blockLangs.push((lang || "").trim());
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });
  const withPlaceholders = fencedClosed.replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]+)$/, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(code.trim());
    blockLangs.push((lang || "").trim());
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });
  let html = renderProse(withPlaceholders);
  if (html === null) html = renderProseFallback(withPlaceholders);
  return finishMarkdown(html, blocks, blockLangs, thinkBlocks, onToast);
}

// Markdown for the prose around code blocks: marked (GFM: links, emphasis, quotes, nested lists, tables, rules)
// sanitized by DOMPurify; both are vendored assets (/assets/marked.min.js, /assets/purify.min.js), no CDN.
let _mdReady = false;
function renderProse(text) {
  const marked = window.marked;
  const purify = window.DOMPurify;
  if (!marked || !purify) return null;
  if (!_mdReady) {
    _mdReady = true;
    purify.addHook("afterSanitizeAttributes", (node) => {
      // images only from data: URLs: a remote image in a model's answer would call out to an outside server
      if (node.tagName === "IMG" && !String(node.getAttribute("src") || "").startsWith("data:image/")) {
        node.remove();
        return;
      }
      if (node.tagName === "A" && node.getAttribute("href")) {
        node.setAttribute("target", "_blank");
        node.setAttribute("rel", "noopener noreferrer");
      }
    });
  }
  const raw = marked.parse(String(text || ""), { gfm: true, breaks: true, async: false });
  const clean = purify.sanitize(raw, { FORBID_TAGS: ["style", "form", "input", "button", "iframe"], FORBID_ATTR: ["style"] });
  // tables get the same wrapper as before (horizontal scroll on phones)
  return clean.replace(/<table>/g, '<div class="md-table-wrap"><table class="md-table">').replace(/<\/table>/g, "</table></div>");
}

function renderProseFallback(withPlaceholders) {
  let safe = escapeHtml(withPlaceholders);

  const lines = safe.split("\n");
  const htmlLines = [];
  let listType = null; // "ul" | "ol" | null

  const closeList = () => {
    if (listType) {
      htmlLines.push(`</${listType}>`);
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Detect GFM Markdown table: header row + separator row
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      TABLE_SEP_RE.test(lines[i + 1])
    ) {
      closeList();
      const headers = splitTableRow(line);
      let bodyRows = [];
      let j = i + 2;
      while (j < lines.length && lines[j].includes("|") && lines[j].trim() !== "") {
        bodyRows.push(splitTableRow(lines[j]));
        j++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${bodyRows
        .map(
          (row) =>
            `<tr>${headers
              .map((_, idx) => `<td>${formatInlineMarkdown(row[idx] ?? "")}</td>`)
              .join("")}</tr>`
        )
        .join("")}</tbody>`;
      htmlLines.push(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
      i = j - 1;
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      if (listType !== "ul") {
        closeList();
        htmlLines.push("<ul>");
        listType = "ul";
      }
      htmlLines.push(`<li>${formatInlineMarkdown(line.replace(/^\s*[-*]\s+/, ""))}</li>`);
    } else if (/^\s*\d+\.\s+/.test(line)) {
      if (listType !== "ol") {
        closeList();
        htmlLines.push("<ol>");
        listType = "ol";
      }
      htmlLines.push(`<li>${formatInlineMarkdown(line.replace(/^\s*\d+\.\s+/, ""))}</li>`);
    } else {
      closeList();
      if (/^###\s+/.test(line)) htmlLines.push(`<h4>${formatInlineMarkdown(line.replace(/^###\s+/, ""))}</h4>`);
      else if (/^##\s+/.test(line)) htmlLines.push(`<h3>${formatInlineMarkdown(line.replace(/^##\s+/, ""))}</h3>`);
      else if (/^#\s+/.test(line)) htmlLines.push(`<h3>${formatInlineMarkdown(line.replace(/^#\s+/, ""))}</h3>`);
      else if (line.trim() === "") htmlLines.push("<br/>");
      else htmlLines.push(`<p>${formatInlineMarkdown(line)}</p>`);
    }
  }
  closeList();
  return htmlLines.join("");
}

function finishMarkdown(html, blocks, blockLangs, thinkBlocks, onToast) {
  blocks.forEach((code, idx) => {
    const highlighted = highlightCode(code, blockLangs[idx]);
    const langLower = (blockLangs[idx] || "").toLowerCase();
    const isBlender = /\b(import\s+bpy|from\s+bpy\b)/.test(code);
    const isMermaid = langLower === "mermaid";
    const actionBtn = isBlender
      ? `<button class="copy-btn run-blender-btn copy-btn-accent" type="button" data-blender-idx="${idx}">▶ Run in Blender (3D)</button>`
      : isMermaid
        ? `<button class="copy-btn open-mermaid-btn copy-btn-accent" type="button" data-mermaid-idx="${idx}">▶ Open Diagram</button>`
        : "";
    const snippet = `<div class="code-wrap">${actionBtn}<button class="copy-btn" type="button" data-copy-idx="${idx}">${t("Copy")}</button><pre><code>${highlighted}</code></pre></div>`;
    html = html
      .replace(`<p>@@CODEBLOCK_${idx}@@</p>`, () => snippet)
      .replace(`@@CODEBLOCK_${idx}@@`, () => snippet);
  });

  thinkBlocks.forEach((thought, idx) => {
    const words = thought ? thought.split(/\s+/).length : 0;
    const thinkHtml = `<details class="think-block"><summary>${icon("brain", 14)} ${t("Thought process")} (${words} ${t("words")})</summary><div class="think-body">${escapeHtml(thought).replace(/\n/g, "<br/>")}</div></details>`;
    html = html.replace(`<p>@@THINKBLOCK_${idx}@@</p>`, thinkHtml).replace(`@@THINKBLOCK_${idx}@@`, thinkHtml);
  });

  const wrapper = document.createElement("div");
  wrapper.innerHTML = html;
  wrapper.querySelectorAll(".copy-btn:not(.run-blender-btn):not(.open-mermaid-btn)").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = blocks[Number(btn.dataset.copyIdx)] || "";
      copyText(code).then((ok) => {
        btn.textContent = ok ? t("Copied ✓") : t("Copy failed");
        if (onToast) onToast(ok ? "Code copied to clipboard" : "Copy failed: clipboard unavailable");
      });
      setTimeout(() => (btn.textContent = t("Copy")), 1600);
    });
  });
  wrapper.querySelectorAll(".run-blender-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = blocks[Number(btn.dataset.blenderIdx)] || "";
      window.dispatchEvent(new CustomEvent("localmesh:run-blender", { detail: { code, button: btn } }));
    });
  });
  wrapper.querySelectorAll(".open-mermaid-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = blocks[Number(btn.dataset.mermaidIdx)] || "";
      window.dispatchEvent(new CustomEvent("localmesh:open-mermaid", { detail: { code } }));
    });
  });
  return wrapper;
}

function buildMermaidViewerHtml(mermaidSrc, title = "Diagram") {
  const safeTitle = escapeHtml(title);
  const safeCodeJson = JSON.stringify(String(mermaidSrc || ""));
  // Mermaid is bundled with LocalMesh (served from /assets): diagrams render fully offline.
  const mermaidUrl = `${window.location.origin}/assets/mermaid.min.js`;
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  html,body{margin:0;height:100%;overflow:hidden;background:radial-gradient(circle at 50% 30%,#111c26 0%,#070b10 80%);color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;user-select:none;touch-action:none;}
  .hud{position:fixed;top:10px;left:10px;right:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;z-index:5;pointer-events:none;flex-wrap:wrap;}
  .pill{pointer-events:auto;background:rgba(10,16,24,0.82);border:1px solid rgba(16,185,129,0.35);border-radius:999px;padding:5px 11px;font-size:12px;backdrop-filter:blur(8px);display:inline-flex;align-items:center;gap:6px;}
  .btns{pointer-events:auto;display:flex;gap:6px;}
  button{background:rgba(10,16,24,0.86);color:#e2e8f0;border:1px solid rgba(255,255,255,0.16);border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;}
  button:hover{border-color:#10b981;color:#6ee7b7;}
  #stage{width:100%;height:100%;display:flex;align-items:center;justify-content:center;cursor:grab;overflow:hidden;}
  #stage.dragging{cursor:grabbing;}
  #viewport{transform-origin:center center;transition:transform 0.04s linear;padding:40px;}
  #viewport svg{max-width:none;height:auto;filter:drop-shadow(0 8px 28px rgba(0,0,0,0.45));}
  pre.fallback{max-width:90vw;max-height:75vh;overflow:auto;background:#0d141c;border:1px solid rgba(255,255,255,0.12);padding:14px;border-radius:10px;color:#cbd5e1;font-size:12px;user-select:text;}
</style></head><body>
<div class="hud">
  <div class="pill"><span style="color:#10b981;">●</span><strong>${safeTitle}</strong><span id="status" style="color:#94a3b8;">${t("Rendering...")}</span></div>
  <div class="btns">
    <button id="zoomOut" type="button">−</button>
    <button id="zoomIn" type="button">+</button>
    <button id="resetBtn" type="button">${t("Reset")}</button>
    <button id="exportSvgBtn" type="button">${t("Export SVG")}</button>
  </div>
</div>
<div id="stage"><div id="viewport"></div></div>
<script src="${mermaidUrl}"></script>
<script type="module">
const CODE = ${safeCodeJson};
const stage = document.getElementById("stage");
const vp = document.getElementById("viewport");
const statusEl = document.getElementById("status");
let scale = 1, tx = 0, ty = 0, dragging = false, lx = 0, ly = 0;
function applyTf(){ vp.style.transform = "translate(" + tx + "px," + ty + "px) scale(" + scale + ")"; }
document.getElementById("zoomIn").onclick = () => { scale = Math.min(4, scale * 1.2); applyTf(); };
document.getElementById("zoomOut").onclick = () => { scale = Math.max(0.25, scale / 1.2); applyTf(); };
document.getElementById("resetBtn").onclick = () => { scale = 1; tx = 0; ty = 0; applyTf(); };
stage.addEventListener("pointerdown", e => { dragging = true; lx = e.clientX; ly = e.clientY; stage.classList.add("dragging"); stage.setPointerCapture(e.pointerId); });
stage.addEventListener("pointermove", e => { if (!dragging) return; tx += e.clientX - lx; ty += e.clientY - ly; lx = e.clientX; ly = e.clientY; applyTf(); });
stage.addEventListener("pointerup", () => { dragging = false; stage.classList.remove("dragging"); });
stage.addEventListener("wheel", e => { e.preventDefault(); const f = e.deltaY < 0 ? 1.12 : 0.89; scale = Math.max(0.25, Math.min(4, scale * f)); applyTf(); }, { passive: false });

let renderedSvg = "";
document.getElementById("exportSvgBtn").onclick = () => {
  if (!renderedSvg) return;
  const blob = new Blob([renderedSvg], { type: "image/svg+xml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "diagram.svg";
  a.click();
};

try {
  const mermaid = window.mermaid;
  if (!mermaid) throw new Error("Mermaid library could not be loaded from LocalMesh");
  mermaid.initialize({
    startOnLoad: false,
    theme: "dark",
    themeVariables: {
      primaryColor: "#0f2922",
      primaryBorderColor: "#10b981",
      primaryTextColor: "#ecfdf5",
      lineColor: "#34d399",
      secondaryColor: "#111c26",
      tertiaryColor: "#0b131b",
      background: "#070b10"
    }
  });
  const { svg } = await mermaid.render("lm_mmd_" + Date.now(), CODE);
  renderedSvg = svg;
  vp.innerHTML = svg;
  statusEl.textContent = "Interactive · Drag & Zoom";
} catch (err) {
  statusEl.textContent = "Fallback (syntax or offline)";
  const pre = document.createElement("pre");
  pre.className = "fallback";
  pre.textContent = CODE + "\\n\\n/* " + (err && err.message ? err.message : String(err)) + " */";
  vp.appendChild(pre);
}
</script></body></html>`;
}

function buildGlbViewerHtml(glbDataUrl, title = "3D Scene") {
  const safeTitle = escapeHtml(title);
  const safeData = JSON.stringify(String(glbDataUrl || ""));
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  html,body{margin:0;height:100%;overflow:hidden;background:radial-gradient(circle at 50% 35%,#13202b 0%,#070b10 75%);color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;user-select:none;touch-action:none;}
  canvas{display:block;width:100%;height:100%;}
  .hud{position:fixed;top:10px;left:10px;right:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;pointer-events:none;flex-wrap:wrap;}
  .pill{pointer-events:auto;background:rgba(10,16,24,0.78);border:1px solid rgba(16,185,129,0.35);border-radius:999px;padding:5px 11px;font-size:12px;backdrop-filter:blur(8px);display:inline-flex;align-items:center;gap:6px;}
  .btns{pointer-events:auto;display:flex;gap:6px;}
  button{background:rgba(10,16,24,0.82);color:#e2e8f0;border:1px solid rgba(255,255,255,0.16);border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;}
  button.active{border-color:#10b981;color:#6ee7b7;background:rgba(16,185,129,0.18);}
  .hint{position:fixed;bottom:10px;left:50%;transform:translateX(-50%);font-size:11px;color:#94a3b8;background:rgba(7,11,16,0.72);padding:4px 10px;border-radius:999px;pointer-events:none;}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud">
  <div class="pill"><span style="color:#10b981;">●</span><strong>${safeTitle}</strong><span id="stats" style="color:#94a3b8;">Loading GLB...</span></div>
  <div class="btns">
    <button id="spinBtn" class="active" type="button">Auto-Spin</button>
    <button id="wireBtn" type="button">${t("Wireframe")}</button>
    <button id="resetBtn" type="button">${t("Reset")}</button>
  </div>
</div>
<div class="hint">${t("Drag to orbit · Scroll / pinch to zoom")}</div>
<script>
const GLB_DATA_URL = ${safeData};
const canvas = document.getElementById("c");
const gl = canvas.getContext("webgl", { antialias: true, alpha: true });
const statsEl = document.getElementById("stats");

function decodeDataUrl(url) {
  const b64 = url.includes(",") ? url.split(",")[1] : url;
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

function parseGlb(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("Not a valid GLB binary");
  let offset = 12, json = null, binChunk = null;
  while (offset < buf.byteLength) {
    const len = dv.getUint32(offset, true);
    const type = dv.getUint32(offset + 4, true);
    offset += 8;
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, offset, len)));
    else if (type === 0x004e4942) binChunk = buf.slice(offset, offset + len);
    offset += len;
  }
  const typeSize = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
  function readAccessor(idx) {
    const acc = json.accessors[idx];
    const bv = json.bufferViews[acc.bufferView];
    const byteOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const n = acc.count * (typeSize[acc.type] || 1);
    if (acc.componentType === 5126) return new Float32Array(binChunk, byteOff, n);
    if (acc.componentType === 5123) return new Uint16Array(binChunk, byteOff, n);
    if (acc.componentType === 5125) return new Uint32Array(binChunk, byteOff, n);
    if (acc.componentType === 5121) return new Uint8Array(binChunk, byteOff, n);
    return new Float32Array(n);
  }
  const draws = [];
  let minX=1e9,minY=1e9,minZ=1e9,maxX=-1e9,maxY=-1e9,maxZ=-1e9, totalTris=0;
  function addMesh(meshIdx, tx, ty, tz, sx, sy, sz) {
    const mesh = (json.meshes || [])[meshIdx];
    if (!mesh) return;
    for (const prim of (mesh.primitives || [])) {
      if (prim.attributes.POSITION === undefined) continue;
      const rawPos = readAccessor(prim.attributes.POSITION);
      const rawNorm = prim.attributes.NORMAL !== undefined ? readAccessor(prim.attributes.NORMAL) : null;
      const idxArr = prim.indices !== undefined ? readAccessor(prim.indices) : null;
      const count = idxArr ? idxArr.length : rawPos.length / 3;
      const pos = new Float32Array(count * 3);
      const norm = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const vi = idxArr ? idxArr[i] : i;
        const x = rawPos[vi*3]*sx + tx, y = rawPos[vi*3+1]*sy + ty, z = rawPos[vi*3+2]*sz + tz;
        pos[i*3]=x; pos[i*3+1]=y; pos[i*3+2]=z;
        if (x<minX) minX=x; if (y<minY) minY=y; if (z<minZ) minZ=z;
        if (x>maxX) maxX=x; if (y>maxY) maxY=y; if (z>maxZ) maxZ=z;
        if (rawNorm) { norm[i*3]=rawNorm[vi*3]; norm[i*3+1]=rawNorm[vi*3+1]; norm[i*3+2]=rawNorm[vi*3+2]; }
      }
      if (!rawNorm) {
        for (let i = 0; i < count; i += 3) {
          const ax=pos[i*3],ay=pos[i*3+1],az=pos[i*3+2];
          const bx=pos[(i+1)*3]-ax,by=pos[(i+1)*3+1]-ay,bz=pos[(i+1)*3+2]-az;
          const cx=pos[(i+2)*3]-ax,cy=pos[(i+2)*3+1]-ay,cz=pos[(i+2)*3+2]-az;
          let nx=by*cz-bz*cy, ny=bz*cx-bx*cz, nz=bx*cy-by*cx;
          const l=Math.hypot(nx,ny,nz)||1; nx/=l; ny/=l; nz/=l;
          for (let k=0;k<3;k++){norm[(i+k)*3]=nx;norm[(i+k)*3+1]=ny;norm[(i+k)*3+2]=nz;}
        }
      }
      const mat = prim.material !== undefined ? (json.materials || [])[prim.material] : null;
      const bc = mat?.pbrMetallicRoughness?.baseColorFactor || [0.22, 0.82, 0.62, 1.0];
      draws.push({ pos, norm, count, color: [bc[0], bc[1], bc[2]] });
      totalTris += Math.floor(count / 3);
    }
  }
  const nodes = json.nodes || [];
  if (nodes.length) {
    for (const nd of nodes) {
      if (nd.mesh === undefined) continue;
      const t = nd.translation || [0,0,0], s = nd.scale || [1,1,1];
      addMesh(nd.mesh, t[0], t[1], t[2], s[0], s[1], s[2]);
    }
  } else {
    (json.meshes || []).forEach((_, idx) => addMesh(idx, 0,0,0, 1,1,1));
  }
  const cx=(minX+maxX)/2, cy=(minY+maxY)/2, cz=(minZ+maxZ)/2;
  const span = Math.max(maxX-minX, maxY-minY, maxZ-minZ, 0.001);
  const normScale = 2.0 / span;
  for (const d of draws) {
    for (let i = 0; i < d.pos.length; i += 3) {
      d.pos[i] = (d.pos[i]-cx)*normScale;
      d.pos[i+1] = (d.pos[i+1]-cy)*normScale;
      d.pos[i+2] = (d.pos[i+2]-cz)*normScale;
    }
  }
  return { draws, totalTris };
}

const vsSrc = "attribute vec3 aPos;attribute vec3 aNorm;uniform mat4 uMVP;varying vec3 vN;void main(){vN=aNorm;gl_Position=uMVP*vec4(aPos,1.0);}";
const fsSrc = "precision mediump float;varying vec3 vN;uniform vec3 uColor;void main(){vec3 n=normalize(vN);float d1=max(dot(n,normalize(vec3(0.7,1.0,0.8))),0.0);float d2=max(dot(n,normalize(vec3(-0.8,0.3,-0.6))),0.0);vec3 col=uColor*(0.24+0.72*d1)+vec3(0.08,0.22,0.28)*d2;gl_FragColor=vec4(col,1.0);}";
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}
const prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,vsSrc));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fsSrc));gl.linkProgram(prog);gl.useProgram(prog);
const aPos=gl.getAttribLocation(prog,"aPos"),aNorm=gl.getAttribLocation(prog,"aNorm"),uMVP=gl.getUniformLocation(prog,"uMVP"),uColor=gl.getUniformLocation(prog,"uColor");

function mul(a,b){const r=new Float32Array(16);for(let c=0;c<4;c++)for(let row=0;row<4;row++){r[c*4+row]=a[row]*b[c*4]+a[4+row]*b[c*4+1]+a[8+row]*b[c*4+2]+a[12+row]*b[c*4+3];}return r;}
function persp(fov,asp,n,f){const t=1/Math.tan(fov/2);return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,(2*f*n)/(n-f),0]);}
function rotY(a){const c=Math.cos(a),s=Math.sin(a);return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]);}
function rotX(a){const c=Math.cos(a),s=Math.sin(a);return new Float32Array([1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]);}
function transZ(z){return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,z,1]);}

let yaw=0.6, pitch=0.35, dist=3.6, autoSpin=true, wire=false, dragging=false, lx=0, ly=0;
document.getElementById("spinBtn").onclick=function(){autoSpin=!autoSpin;this.classList.toggle("active",autoSpin);};
document.getElementById("wireBtn").onclick=function(){wire=!wire;this.classList.toggle("active",wire);};
document.getElementById("resetBtn").onclick=function(){yaw=0.6;pitch=0.35;dist=3.6;};
canvas.addEventListener("pointerdown",e=>{dragging=true;lx=e.clientX;ly=e.clientY;canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener("pointermove",e=>{if(!dragging)return;yaw+=(e.clientX-lx)*0.01;pitch=Math.max(-1.45,Math.min(1.45,pitch+(e.clientY-ly)*0.01));lx=e.clientX;ly=e.clientY;});
canvas.addEventListener("pointerup",()=>{dragging=false;});
canvas.addEventListener("wheel",e=>{e.preventDefault();dist=Math.max(1.2,Math.min(12,dist+e.deltaY*0.003));},{passive:false});

try {
  const { draws, totalTris } = parseGlb(decodeDataUrl(GLB_DATA_URL));
  statsEl.textContent = draws.length + " mesh · " + totalTris.toLocaleString() + " tris";
  const gpuDraws = draws.map(d => {
    const pb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,d.pos,gl.STATIC_DRAW);
    const nb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,nb);gl.bufferData(gl.ARRAY_BUFFER,d.norm,gl.STATIC_DRAW);
    return { pb, nb, count: d.count, color: d.color };
  });
  gl.enable(gl.DEPTH_TEST);
  function frame() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); }
    gl.clearColor(0,0,0,0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (autoSpin && !dragging) yaw += 0.008;
    const mvp = mul(persp(0.85, w / Math.max(1, h), 0.1, 50), mul(transZ(-dist), mul(rotX(pitch), rotY(yaw))));
    gl.uniformMatrix4fv(uMVP, false, mvp);
    for (const d of gpuDraws) {
      gl.bindBuffer(gl.ARRAY_BUFFER, d.pb); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, d.nb); gl.enableVertexAttribArray(aNorm); gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);
      gl.uniform3fv(uColor, d.color);
      gl.drawArrays(wire ? gl.LINES : gl.TRIANGLES, 0, d.count);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
} catch (err) {
  statsEl.textContent = "Viewer error: " + err.message;
}
</script></body></html>`;
}

function parseCsvRows(text) {
  const lines = text.replace(/^\uFEFF/, "").trim().split(/\r?\n/);
  return lines.map((line) => {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') inQuotes = !inQuotes;
      else if (ch === "," && !inQuotes) {
        out.push(cur);
        cur = "";
      } else cur += ch;
    }
    out.push(cur);
    return out;
  });
}

// Sandbox flags for model-written mini-apps: scripts run in an opaque origin (never allow-same-origin);
// pointer lock is needed by first-person games (Minecraft-like mouse look), and is released with Esc.
const MINI_APP_SANDBOX = "allow-scripts allow-forms allow-modals allow-pointer-lock";
const MINI_APP_ALLOW = "fullscreen; gamepad";

// In-memory storage shim (localStorage throws in an opaque origin) + uncaught-error reporter for the canvas.
function prepareMiniAppHtml(content) {
  const storageShim = `<script>(function(){try{window.localStorage.getItem("__t");}catch(e){var _m=function(){var s={};return{getItem:function(k){return Object.prototype.hasOwnProperty.call(s,k)?s[k]:null;},setItem:function(k,v){s[String(k)]=String(v);},removeItem:function(k){delete s[String(k)];},clear:function(){s={};},key:function(i){return Object.keys(s)[i]||null;},get length(){return Object.keys(s).length;}};};try{Object.defineProperty(window,"localStorage",{value:_m(),configurable:true});Object.defineProperty(window,"sessionStorage",{value:_m(),configurable:true});}catch(_){}}})();</script>`;
  const errorReporter = `<script>(function(){function send(m,l){try{parent.postMessage({type:"lm-app-error",message:String(m||"Error"),line:l||0},"*");}catch(_){}}window.addEventListener("error",function(e){send(e.message||(e.error&&e.error.message),e.lineno);});window.addEventListener("unhandledrejection",function(e){var r=e.reason;send(r&&r.message?r.message:r,0);});})();</script>`;
  const rawHtml = String(content || "");
  return /<head[^>]*>/i.test(rawHtml)
    ? rawHtml.replace(/<head[^>]*>/i, (m) => `${m}\n${storageShim}${errorReporter}`)
    : `${storageShim}${errorReporter}\n${rawHtml}`;
}

export class CanvasController {
  constructor(els, onToast, onStateChange = null) {
    this.els = els;
    this.onToast = onToast;
    this.onStateChange = onStateChange;
    this.artifacts = [];
    this.activeId = null;
    this.viewMode = "preview";
    this.loading = false;
    /** set by the app: (prompt) => void, sends a "fix this error" request to the chat */
    this.onFixRequest = null;
    this._appFrame = null;
    this._bindEvents();
    // Mini-apps run in an opaque-origin sandbox; their crashes are reported here (see APP_ERROR_REPORTER).
    window.addEventListener("message", (ev) => {
      if (!this._appFrame || ev.source !== this._appFrame.contentWindow) return;
      const d = ev.data;
      if (!d || d.type !== "lm-app-error" || typeof d.message !== "string") return;
      this._showAppError(d.message.slice(0, 400), Number(d.line) || 0);
    });
  }

  _showAppError(message, line) {
    if (this.els.body.querySelector(".app-error-bar")) return; // first error is the useful one
    const art = this.current();
    const bar = document.createElement("div");
    bar.className = "app-error-bar";
    bar.setAttribute("role", "alert");
    const text = document.createElement("div");
    text.className = "app-error-text";
    // the canvas body is excluded from automatic translation (it holds generated content): translate here
    text.textContent = t(`The app stopped with an error: ${message}`) + (line ? ` (${t("line")} ${line})` : "");
    bar.appendChild(text);
    if (this.onFixRequest && art && art.kind === "html") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-pull";
      btn.textContent = t("Fix it");
      btn.addEventListener("click", () => {
        btn.disabled = true;
        this.onFixRequest(
          `The app in the canvas (${art.filename || "app.html"}) crashes with this JavaScript error: "${message}"` +
            `${line ? ` at line ${line}` : ""}. Fix the bug and return the complete corrected file in one \`\`\`html block.`
        );
      });
      bar.appendChild(btn);
    }
    this.els.body.prepend(bar);
  }

  _bindEvents() {
    this.els.toggleBtn.addEventListener("click", () => {
      if (this.els.shell.classList.contains("canvas-open")) this.close();
      else this.open();
    });
    this.els.closeBtn.addEventListener("click", () => this.close());
    this.els.modePreviewBtn.addEventListener("click", () => {
      this.viewMode = "preview";
      this.render();
    });
    this.els.modeSourceBtn.addEventListener("click", () => {
      this.viewMode = "source";
      this.render();
    });
    this.els.copyBtn.addEventListener("click", () => {
      const art = this.current();
      if (!art) return;
      copyText(art.content).then((ok) => this.onToast(ok ? `Copied: ${art.filename}` : "Copy failed: clipboard unavailable"));
    });
    this.els.downloadBtn.addEventListener("click", () => {
      const art = this.current();
      if (!art) return;
      const a = document.createElement("a");
      if ((art.kind === "image" || art.kind === "model3d") && art.content.startsWith("data:")) {
        a.href = art.content;
        a.download = art.filename;
        a.click();
      } else {
        const blob = new Blob([art.content], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        a.href = url;
        a.download = art.filename;
        a.click();
        URL.revokeObjectURL(url);
      }
      this.onToast(`Downloaded: ${art.filename}`);
    });
    this.els.popoutBtn.addEventListener("click", () => {
      const art = this.current();
      if (!art || art.kind !== "html") return;
      // A blob: URL inherits the app origin, so model-written scripts must never run in it directly.
      // Wrap the mini-app in an opaque-origin sandboxed iframe inside an inert host page.
      const wrapper =
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
        `<title>${escapeHtml(art.title || art.filename || "Mini-app")}</title>` +
        '<style>html,body{margin:0;height:100%;background:#0b0f0e}iframe{border:0;width:100%;height:100%;display:block}</style>' +
        `</head><body><iframe sandbox="${MINI_APP_SANDBOX}" allow="${MINI_APP_ALLOW}" srcdoc="${escapeHtml(prepareMiniAppHtml(art.content))}"></iframe></body></html>`;
      const blob = new Blob([wrapper], { type: "text/html;charset=utf-8" });
      window.open(URL.createObjectURL(blob), "_blank", "noopener,noreferrer");
    });
  }

  current() {
    return this.artifacts.find((a) => a.id === this.activeId) || this.artifacts[this.artifacts.length - 1];
  }

  /** The top-bar Canvas button exists only while the chat has results, with their count (D7). */
  updateToggleLabel() {
    const btn = this.els.toggleBtn;
    const n = this.artifacts.length;
    btn.hidden = n === 0;
    const count = btn.querySelector(".topbar-canvas-count");
    if (count) count.textContent = String(n);
    btn.setAttribute("aria-label", n === 1 ? t("Canvas, 1 result") : t(`Canvas, ${n} results`));
    btn.title = t("Canvas");
    btn.setAttribute("aria-expanded", String(this.els.shell.classList.contains("canvas-open")));
  }

  clear() {
    this.artifacts = [];
    this.activeId = null;
    this.loading = false;
    this.updateToggleLabel();
    this.close();
  }

  showLoading(label = "Generating artifact...") {
    this.loading = true;
    this.els.shell.classList.add("canvas-open");
    if (this.onStateChange) this.onStateChange(true);
    this.els.icon.innerHTML = icon("loader", 15, "ui-ico-spin");
    this.els.title.textContent = label;
    this.els.file.textContent = "";
    this.els.body.innerHTML = `
      <div class="canvas-skeleton">
        <div class="skel-box"></div>
        <div class="skel-box skel-line"></div>
        <div class="skel-box skel-line" style="width:45%;"></div>
      </div>
    `;
  }

  open(artifactId = null) {
    this.loading = false;
    if (artifactId) this.activeId = artifactId;
    if (!this.activeId && this.artifacts.length) this.activeId = this.artifacts[this.artifacts.length - 1].id;
    this.els.shell.classList.add("canvas-open");
    this.els.toggleBtn.setAttribute("aria-expanded", "true");
    if (this.onStateChange) this.onStateChange(true);
    this.render();
  }

  close() {
    this.els.shell.classList.remove("canvas-open");
    this.els.toggleBtn.setAttribute("aria-expanded", "false");
    if (this.onStateChange) this.onStateChange(false);
  }

  register(newItems, autoOpen = true) {
    if (!newItems || !newItems.length) return;
    newItems.forEach((art) => {
      this.artifacts = this.artifacts.filter((a) => a.filename !== art.filename || a.kind !== art.kind);
      this.artifacts.push(art);
    });
    this.updateToggleLabel();
    if (autoOpen) {
      this.viewMode = "preview";
      this.open(newItems[0].id);
    } else if (this.loading) {
      this.loading = false;
      this.render();
    }
  }

  render() {
    const art = this.current();
    this.els.tabs.innerHTML = "";
    this.artifacts.forEach((a) => {
      const tab = document.createElement("button");
      tab.type = "button";
      tab.className = "canvas-tab" + (art && a.id === art.id ? " active" : "");
      tab.innerHTML = `${ARTIFACT_ICONS[a.kind] || icon("file", 14)} <span>${escapeHtml(a.title)}</span>`;
      tab.addEventListener("click", () => {
        this.activeId = a.id;
        this.viewMode = "preview";
        this.render();
      });
      this.els.tabs.appendChild(tab);
    });

    if (!art) {
      this.els.icon.innerHTML = icon("file", 15);
      this.els.title.textContent = "Artifacts Canvas";
      this.els.file.textContent = "";
      this.els.meta.textContent = "";
      this.els.body.innerHTML = `<div class="canvas-doc text-muted">No artifacts in this session yet. Attach a file or ask for charts, code, or mini-apps!</div>`;
      return;
    }

    this.els.icon.innerHTML = ARTIFACT_ICONS[art.kind] || icon("file", 15);
    this.els.title.textContent = art.title;
    this.els.file.textContent = art.filename;
    this.els.popoutBtn.style.display = art.kind === "html" ? "inline-flex" : "none";
    this.els.modePreviewBtn.classList.toggle("active", this.viewMode === "preview");
    this.els.modeSourceBtn.classList.toggle("active", this.viewMode === "source");
    this.els.meta.textContent = `${art.kind.toUpperCase()} · ${(art.content.length / 1024).toFixed(1)} KB`;

    this.els.body.innerHTML = "";

    if (this.viewMode === "source" || art.kind === "code" || art.kind === "output") {
      const pre = document.createElement("pre");
      pre.className = "canvas-code";
      pre.innerHTML = highlightCodeHtml(art.content, art.language);
      this.els.body.appendChild(pre);
      return;
    }

    if (art.kind === "mermaid") {
      const iframe = document.createElement("iframe");
      iframe.className = "canvas-iframe";
      iframe.setAttribute("sandbox", "allow-scripts");
      iframe.srcdoc = buildMermaidViewerHtml(art.content, art.title);
      this.els.body.appendChild(iframe);
    } else if (art.kind === "model3d") {
      const iframe = document.createElement("iframe");
      iframe.className = "canvas-iframe";
      iframe.setAttribute("sandbox", "allow-scripts");
      iframe.srcdoc = buildGlbViewerHtml(art.content, art.title);
      this.els.body.appendChild(iframe);
    } else if (art.kind === "image") {
      const wrap = document.createElement("div");
      wrap.className = "canvas-img-wrap";
      const img = document.createElement("img");
      img.src = art.content;
      img.alt = art.title;
      wrap.appendChild(img);
      this.els.body.appendChild(wrap);
    } else if (art.kind === "html") {
      const iframe = document.createElement("iframe");
      iframe.className = "canvas-iframe";
      // Keep strict origin isolation (no allow-same-origin), but inject an in-memory storage shim
      // so apps calling localStorage.getItem(...) don't crash on line 1 with SecurityError.
      iframe.setAttribute("sandbox", MINI_APP_SANDBOX);
      iframe.setAttribute("allow", MINI_APP_ALLOW);
      iframe.srcdoc = prepareMiniAppHtml(art.content);
      this._appFrame = iframe;
      iframe.addEventListener("load", () => {
        try {
          iframe.contentWindow?.focus();
        } catch (_) {}
      });
      this.els.body.appendChild(iframe);
    } else if (art.kind === "svg") {
      // Render model-generated SVG as an image: scripts and event handlers inside it never execute.
      const div = document.createElement("div");
      div.className = "canvas-svg";
      const img = document.createElement("img");
      img.alt = art.title || art.filename || "SVG";
      img.style.maxWidth = "100%";
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(art.content);
      div.appendChild(img);
      this.els.body.appendChild(div);
    } else if (art.kind === "document") {
      const doc = document.createElement("div");
      doc.className = "canvas-doc";
      doc.appendChild(renderMarkdown(art.content, this.onToast));
      this.els.body.appendChild(doc);
    } else if (art.kind === "csv") {
      const rows = parseCsvRows(art.content);
      const header = rows[0] || [];
      const dataRows = rows.slice(1, 201);

      const toolbar = document.createElement("div");
      toolbar.className = "csv-toolbar";
      toolbar.innerHTML = `<input class="csv-filter" type="text" placeholder="Filter ${dataRows.length} CSV rows..." />`;
      this.els.body.appendChild(toolbar);

      const table = document.createElement("table");
      table.className = "csv-table";
      table.innerHTML = `<thead><tr>${header.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>`;
      const tbody = document.createElement("tbody");

      const fillRows = (q = "") => {
        const ql = q.trim().toLowerCase();
        const filtered = ql ? dataRows.filter((r) => r.join(" ").toLowerCase().includes(ql)) : dataRows;
        tbody.innerHTML = filtered.map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`).join("");
      };
      table.appendChild(tbody);
      fillRows();
      this.els.body.appendChild(table);
      toolbar.querySelector("input").addEventListener("input", (e) => fillRows(e.target.value));
    }
  }
}
