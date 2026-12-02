// Canvas & Artifact Renderer Module for LocalMesh
import { icon } from "/assets/icons.js";

export const ARTIFACT_ICONS = {
  html: icon("layout", 14),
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
    .replace(/>/g, "&gt;");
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

  let html = htmlLines.join("");

  blocks.forEach((code, idx) => {
    const highlighted = highlightCodeHtml(code, blockLangs[idx]);
    const snippet = `<div class="code-wrap"><button class="copy-btn" type="button" data-copy-idx="${idx}">Copy</button><pre><code>${highlighted}</code></pre></div>`;
    html = html
      .replace(`<p>@@CODEBLOCK_${idx}@@</p>`, () => snippet)
      .replace(`@@CODEBLOCK_${idx}@@`, () => snippet);
  });

  thinkBlocks.forEach((thought, idx) => {
    const words = thought ? thought.split(/\s+/).length : 0;
    const thinkHtml = `<details class="think-block"><summary>${icon("brain", 14)} Thought process (${words} words)</summary><div class="think-body">${escapeHtml(thought).replace(/\n/g, "<br/>")}</div></details>`;
    html = html.replace(`<p>@@THINKBLOCK_${idx}@@</p>`, thinkHtml).replace(`@@THINKBLOCK_${idx}@@`, thinkHtml);
  });

  const wrapper = document.createElement("div");
  wrapper.innerHTML = html;
  wrapper.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = blocks[Number(btn.dataset.copyIdx)] || "";
      navigator.clipboard?.writeText(code);
      btn.textContent = "Copied ✓";
      if (onToast) onToast("Code copied to clipboard");
      setTimeout(() => (btn.textContent = "Copy"), 1600);
    });
  });
  return wrapper;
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

export class CanvasController {
  constructor(els, onToast, onStateChange = null) {
    this.els = els;
    this.onToast = onToast;
    this.onStateChange = onStateChange;
    this.artifacts = [];
    this.activeId = null;
    this.viewMode = "preview";
    this.loading = false;
    this._bindEvents();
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
      navigator.clipboard?.writeText(art.content);
      this.onToast(`Copied: ${art.filename}`);
    });
    this.els.downloadBtn.addEventListener("click", () => {
      const art = this.current();
      if (!art) return;
      const a = document.createElement("a");
      if (art.kind === "image" && art.content.startsWith("data:")) {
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
      const blob = new Blob([art.content], { type: "text/html;charset=utf-8" });
      window.open(URL.createObjectURL(blob), "_blank", "noopener,noreferrer");
    });
  }

  current() {
    return this.artifacts.find((a) => a.id === this.activeId) || this.artifacts[this.artifacts.length - 1];
  }

  updateToggleLabel() {
    this.els.toggleBtn.innerHTML = `${icon("panel", 14)} Canvas (${this.artifacts.length})`;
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
    if (this.onStateChange) this.onStateChange(true);
    this.render();
  }

  close() {
    this.els.shell.classList.remove("canvas-open");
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
      this.els.body.innerHTML = `<div class="canvas-doc" style="color:var(--muted);">No artifacts in this session yet. Attach a file or ask for charts, code, or mini-apps!</div>`;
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

    if (art.kind === "image") {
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
      iframe.setAttribute("sandbox", "allow-scripts allow-forms allow-modals");
      const storageShim = `<script>(function(){try{window.localStorage.getItem("__t");}catch(e){var _m=function(){var s={};return{getItem:function(k){return Object.prototype.hasOwnProperty.call(s,k)?s[k]:null;},setItem:function(k,v){s[String(k)]=String(v);},removeItem:function(k){delete s[String(k)];},clear:function(){s={};},key:function(i){return Object.keys(s)[i]||null;},get length(){return Object.keys(s).length;}};};try{Object.defineProperty(window,"localStorage",{value:_m(),configurable:true});Object.defineProperty(window,"sessionStorage",{value:_m(),configurable:true});}catch(_){}}})();</script>`;
      const rawHtml = String(art.content || "");
      const shimmedHtml = /<head[^>]*>/i.test(rawHtml)
        ? rawHtml.replace(/<head[^>]*>/i, (m) => `${m}\n${storageShim}`)
        : `${storageShim}\n${rawHtml}`;
      iframe.srcdoc = shimmedHtml;
      iframe.addEventListener("load", () => {
        try {
          iframe.contentWindow?.focus();
        } catch (_) {}
      });
      this.els.body.appendChild(iframe);
    } else if (art.kind === "svg") {
      const div = document.createElement("div");
      div.className = "canvas-svg";
      div.innerHTML = art.content;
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
