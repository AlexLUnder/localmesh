// CI check: every UI string the code shows must have an Italian translation in i18n.js.
//
// The English text is the key (gettext style). This script collects the fixed strings the UI can show
// (index.html text and placeholder/title/aria-label attributes; string literals passed to t(), showToast(),
// textContent/title/placeholder assignments and setAttribute in the UI modules) and runs each through the
// Italian dictionary (exact keys and patterns). Anything it does not know is a leftover.
//
//   node scripts/i18n_check.mjs           # report and fail on leftovers
//   node scripts/i18n_check.mjs --list    # print every leftover (one per line) without failing
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const UI = join(ROOT, "src", "localmesh", "ui");

Object.defineProperty(globalThis, "navigator", { value: { language: "it", languages: ["it"] }, configurable: true });
globalThis.localStorage = { getItem: () => "it", setItem() {}, removeItem() {} };
const { hasTranslation } = await import(pathToFileURL(join(UI, "i18n.js")).href);

// Strings that are the same in Italian (names, units, codes) or not UI text.
const SAME = new Set(readFileSync(join(ROOT, "scripts", "i18n_same.txt"), "utf8").split("\n").map((s) => s.trim()).filter((s) => s && !s.startsWith("#")));

const found = new Map(); // text -> first location
function add(text, where) {
  const s = text.replace(/\s+/g, " ").trim();
  if (!s || !/[A-Za-z]{2}/.test(s)) return; // no words
  if (/^[\w.-]+\.(js|css|png|svg|json|html)$/.test(s) || /^https?:/.test(s) || /^[#.][\w-]/.test(s)) return;
  if (/^[a-z][\w-]*$/.test(s) && !s.includes(" ")) return; // css classes, ids, keys
  if (/^[\w$]+(\.[\w$]+)+$/.test(s) || /^--[\w-]/.test(s)) return; // code (window.innerWidth) and CLI flags
  if (SAME.has(s)) return;
  if (!found.has(s)) found.set(s, where);
}
const unescape = (s) => s.replace(/\\(["'`\\])/g, "$1").replace(/\\n/g, " ");
const entities = (s) => s.replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"');

// index.html: text between tags and the translated attributes, outside script/style/code/data-no-i18n.
const html = readFileSync(join(UI, "index.html"), "utf8")
  .replace(/<(script|style|pre|code|textarea)\b[\s\S]*?<\/\1>/gi, "<x></x>")
  .replace(/<!--[\s\S]*?-->/g, "");
for (const m of html.matchAll(/>([^<>]+)</g)) add(entities(m[1]), "index.html");
for (const m of html.matchAll(/\b(placeholder|title|aria-label)="([^"]*)"/g)) add(entities(m[2]), `index.html [${m[1]}]`);

// JS modules: fixed literals in the places that reach the screen.
const LIT = String.raw`(["'])((?:\\.|(?!\1)[^\\\n])*)\1`;
const TPL = String.raw`\x60((?:\\.|[^\x60\\$]|\$(?!\{))*)\x60`; // template literal without ${}
const RULES = [
  new RegExp(String.raw`\bt\(\s*` + LIT + String.raw`\s*\)`, "g"),
  new RegExp(String.raw`\bshowToast\(\s*` + LIT + String.raw`\s*[,)]`, "g"),
  new RegExp(String.raw`\.(?:textContent|innerText|title|placeholder)\s*=\s*` + LIT + String.raw`\s*;`, "g"),
  new RegExp(String.raw`setAttribute\(\s*["'](?:title|placeholder|aria-label)["']\s*,\s*` + LIT, "g"),
  new RegExp(String.raw`\b(?:confirm|alert)\(\s*` + LIT + String.raw`\s*\)`, "g"),
];
const TPL_RULES = [new RegExp(String.raw`\bshowToast\(\s*` + TPL, "g"), new RegExp(String.raw`\.(?:textContent|title)\s*=\s*` + TPL, "g")];
const SKIP_FILES = new Set(["i18n.js", "sw.js", "highlight.min.js", "marked.min.js", "mermaid.min.js", "purify.min.js", "qrcode.js"]);
for (const f of readdirSync(UI).filter((n) => n.endsWith(".js") && !SKIP_FILES.has(n))) {
  const src = readFileSync(join(UI, f), "utf8");
  const lineOf = (i) => src.slice(0, i).split("\n").length;
  for (const re of RULES) for (const m of src.matchAll(re)) add(unescape(m[2]), `${f}:${lineOf(m.index)}`);
  for (const re of TPL_RULES) for (const m of src.matchAll(re)) add(unescape(m[1]), `${f}:${lineOf(m.index)}`);
  // markup built in JS: fixed text between tags (`<button>Save</button>`), parts around ${} are skipped
  for (const m of src.matchAll(/>([^<>{}\n`"]+)</g)) {
    if (/[=;()]|=>|\|\||&&/.test(m[1])) continue; // comparisons/code, not markup
    add(entities(m[1]), `${f}:${lineOf(m.index)}`);
  }
}

const leftovers = [...found].filter(([s]) => !hasTranslation(s));
if (process.argv.includes("--list")) {
  for (const [s, where] of leftovers) console.log(`${where}\t${s}`);
  process.exit(0);
}
console.log(`i18n: ${found.size} UI strings checked, ${leftovers.length} without an Italian translation.`);
if (leftovers.length) {
  for (const [s, where] of leftovers) console.log(`  ${where}: ${JSON.stringify(s)}`);
  console.log("Add them to IT (or IT_PATTERNS) in src/localmesh/ui/i18n.js, or to scripts/i18n_same.txt if Italian uses the same text.");
  process.exit(1);
}
