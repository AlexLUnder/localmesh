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

function askForToken() {
  if (pendingPrompt) return pendingPrompt;
  pendingPrompt = new Promise((resolve) => {
    // Defer so the prompt never blocks the module evaluation.
    setTimeout(() => {
      let saved = "";
      try {
        saved = localStorage.getItem("lm_lang") || "";
      } catch (_) {}
      const italian = saved ? saved === "it" : (navigator.language || "").toLowerCase().startsWith("it");
      const entered = window.prompt(
        italian
          ? "Questo server LocalMesh richiede un token di accesso.\nLo trovi nel terminale dove hai avviato `localmesh serve` (o in ~/.localmesh/token)."
          : "This LocalMesh server requires an access token.\n" +
              "Find it in the terminal where you ran `localmesh serve` (or in ~/.localmesh/token).",
        ""
      );
      const value = (entered || "").trim();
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

/** fetch() wrapper: adds the auth header and retries once after asking the user for a token on 401. */
export async function apiFetch(input, init = {}) {
  const doFetch = () => {
    const headers = new Headers(init.headers || {});
    if (token) headers.set("X-LocalMesh-Token", token);
    return fetch(input, { ...init, headers });
  };
  let res = await doFetch();
  if (res.status === 401) {
    const hadToken = Boolean(token);
    if (hadToken) clearToken();
    const ok = await askForToken();
    if (ok) res = await doFetch();
  }
  return res;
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
