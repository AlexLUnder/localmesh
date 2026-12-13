// Shared API layer: attaches the LocalMesh access token and normalises auth errors.
//
// The token can arrive in three ways:
//   1. `?token=...` in the page URL (e.g. a link/QR printed by `localmesh serve`) — stored, then stripped from the URL.
//   2. A previous login stored in localStorage.
//   3. An interactive prompt shown the first time the server answers 401.

const STORAGE_KEY = "localmesh_token";

function readStored() {
  try {
    return localStorage.getItem(STORAGE_KEY) || "";
  } catch (_) {
    return "";
  }
}

function writeStored(value) {
  try {
    if (value) localStorage.setItem(STORAGE_KEY, value);
    else localStorage.removeItem(STORAGE_KEY);
  } catch (_) {}
}

let token = readStored();

(function captureTokenFromUrl() {
  try {
    const url = new URL(window.location.href);
    const fromUrl = url.searchParams.get("token");
    if (fromUrl) {
      token = fromUrl.trim();
      writeStored(token);
      url.searchParams.delete("token");
      window.history.replaceState(null, "", url.pathname + (url.search || "") + url.hash);
    }
  } catch (_) {}
})();

let pendingPrompt = null;

function askForToken(wasRefused = false) {
  if (pendingPrompt) return pendingPrompt;
  pendingPrompt = new Promise((resolve) => {
    // Defer so the prompt never blocks the module evaluation.
    setTimeout(() => {
      let saved = "";
      try {
        saved = localStorage.getItem("lm_lang") || "";
      } catch (_) {}
      const italian = saved ? saved === "it" : (navigator.language || "").toLowerCase().startsWith("it");
      const refused = italian
        ? "Il token inserito non è stato accettato da questo server.\n\n"
        : "This server did not accept the token.\n\n";
      const entered = window.prompt(
        (wasRefused ? refused : "") + (italian
          ? "Questo server LocalMesh richiede un token di accesso.\nSul computer dove gira LocalMesh è nel file ~/.localmesh/token (su Windows %USERPROFILE%\\.localmesh\\token), oppure apri il link stampato da `localmesh link`."
          : "This LocalMesh server requires an access token.\nOn the computer running LocalMesh it is in ~/.localmesh/token (on Windows %USERPROFILE%\\.localmesh\\token), or open the link printed by `localmesh link`."),
        ""
      );
      // pasted tokens often carry quotes, spaces or a line break from the terminal
      const value = (entered || "").trim().replace(/^["']+|["']+$/g, "").trim();
      if (value) {
        token = value;
        writeStored(value);
      }
      pendingPrompt = null;
      resolve(Boolean(value));
    }, 0);
  });
  return pendingPrompt;
}

export function getToken() {
  return token;
}

export function clearToken() {
  token = "";
  writeStored("");
}

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

/** fetch() wrapper: adds the auth header and retries once after asking the user for a token on 401.
 *
 * The page sends many requests at once: a 401 that comes back after a new token was entered belongs to a request
 * sent before it, so it is simply sent again with the new token. It neither asks again (that looked like "the
 * token is wrong") nor clears the token (that threw away the good one just entered). */
export async function apiFetch(input, init = {}) {
  const doFetch = (tok) => {
    const headers = new Headers(init.headers || {});
    if (tok) headers.set("X-LocalMesh-Token", tok);
    return fetch(input, { ...init, headers });
  };
  const sent = token;
  let res = await doFetch(sent);
  if (res.status !== 401) return res;
  if (token && token !== sent) {
    res = await doFetch(token); // a newer token arrived meanwhile
    if (res.status !== 401) return res;
  }
  if (pendingPrompt) {
    const ok = await pendingPrompt; // someone is already asking: wait for that answer
    return ok ? doFetch(token) : res;
  }
  if (token && token === sent) clearToken(); // this token was refused: forget it
  const ok = await askForToken(Boolean(sent));
  if (ok) res = await doFetch(token);
  return res;
}

/** A resubmit key for one submit (works without a secure context, where crypto.randomUUID is missing). */
export function newIdempotencyKey() {
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

const PENDING_KEYS = "lm_pending_job_keys";

function pendingKeys() {
  try { return JSON.parse(sessionStorage.getItem(PENDING_KEYS) || "{}"); } catch (_) { return {}; }
}

function savePendingKeys(map) {
  try { sessionStorage.setItem(PENDING_KEYS, JSON.stringify(map)); } catch (_) {}
}

/** POST a long job (image, video, music, part) with an Idempotency-Key. The key stays with the pending request
 * (this tab's sessionStorage) until the server answered, so a resend after a reload or a dropped connection
 * reuses it: the server answers with the job the first attempt started, never a second one. A dropped
 * connection is retried a few times with a growing pause. */
export async function submitJob(url, body, key) {
  const id = `${url} ${JSON.stringify(body)}`;
  const pending = pendingKeys();
  key = key || pending[id] || newIdempotencyKey();
  pending[id] = key;
  savePendingKeys(pending);
  const init = { method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": key }, body: JSON.stringify(body) };
  const done = () => { const m = pendingKeys(); delete m[id]; savePendingKeys(m); };
  for (let attempt = 0; ; attempt++) {
    try {
      const res = await apiFetch(url, init);
      done(); // answered (also with an error): the next send is a new request
      return res;
    } catch (err) {
      if (!(err instanceof TypeError) || attempt >= 3) throw err; // network errors only, 4 tries in all
      await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
    }
  }
}

/** Extract a human-readable error message from a failed response. */
export async function errorMessage(res) {
  let detail = "";
  try {
    const text = await res.text();
    try {
      const data = JSON.parse(text);
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
    } catch (_) {
      detail = text.slice(0, 300);
    }
  } catch (_) {}
  if (res.status === 401) return "Unauthorized: missing or wrong access token.";
  if (res.status === 403) return detail || "Forbidden by the server's host/origin guard.";
  return detail || `HTTP ${res.status}`;
}
