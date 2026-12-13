// Lightweight PWA Service Worker for instant mobile shell loading
const CACHE = "localmesh-shell-v120";
const ASSETS = ["/", "/manifest.json", "/assets/styles.css", "/assets/app.js", "/assets/mesh-settings.js", "/assets/system-state.js", "/assets/diagnostics.js", "/assets/chat-model.js", "/assets/attachments.js", "/assets/chat-history.js", "/assets/chat-stream.js", "/assets/api.js", "/assets/i18n.js", "/assets/onboarding.js", "/assets/canvas.js", "/assets/visuals.js", "/assets/icons.js", "/assets/ondevice.js", "/assets/hub.js", "/assets/settings-panels.js", "/assets/media-jobs.js", "/assets/job-estimate.js", "/assets/dictation.js", "/assets/palette.js", "/assets/voice.js", "/assets/voice-live.js", "/assets/state.js", "/assets/library-media.js", "/assets/sessions.js", "/assets/projects.js", "/assets/project-sources.js", "/assets/memory.js", "/assets/export-dialog.js", "/assets/restore-dialog.js", "/assets/layout.js", "/assets/home.js", "/assets/composer.js", "/assets/route-line.js", "/assets/marked.min.js", "/assets/purify.min.js", "/assets/highlight.min.js", "/assets/icon.svg", "/assets/icon-192.png", "/assets/icon-512.png", "/assets/citations.js", "/assets/gpu-lend.js", "/assets/clip-sheet.js", "/assets/music-studio.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).catch(() => {}));
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  // Never cache API, SSE streams, or inference calls
  // Only cache our own same-origin GET shell assets (never CDN model shards or other origins)
  if (url.origin !== self.location.origin || event.request.method !== "GET") return;
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/v1/") || url.pathname === "/mcp" || url.pathname === "/health") {
    return;
  }
  event.respondWith(
    fetch(event.request)
      .then((resp) => {
        if (resp.ok && event.request.method === "GET") {
          const clone = resp.clone();
          caches.open(CACHE).then((c) => c.put(event.request, clone)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});
