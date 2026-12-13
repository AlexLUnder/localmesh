# Architecture decisions

Short records of choices that shape the code. Newest last. Each says what was decided, why, and what it rules out.
Earlier decisions (phases 0-13) are recorded inline in [ROADMAP.md](ROADMAP.md).

## D1 · 2026-12-05 · LocalMesh governs the GPU

The owner moved GPU arbitration into LocalMesh (`runtime/gpu_governor.py`): tenants (chat model, alternates, FLUX,
video, music, outside programs through leases) take the card in turns; a running job is never cut. Rules out a
second arbiter elsewhere. Details: [GPU_GOVERNOR.md](GPU_GOVERNOR.md).

## D2 · 2026-12-13 · Releases follow the 1.0 plan, one at a time

Work follows [PLAN_1.0.md](PLAN_1.0.md): one GitHub milestone per release, one issue per change, small PRs that
close their issue. Each release is deployed to both nodes and verified before the next starts. The UI redesign
(0.7.0) starts only after mockups are agreed with the owner.

## D3 · 2026-12-13 · Fix in place, no rewrite

The audit found integrity bugs, not a wrong architecture. 0.6.2 fixes them inside the current modules with a
regression test each; `app.js` and `api.py` are split only step by step, each extraction with contract tests.
Rules out a frontend rewrite or a new storage layer before 1.0.

## D4 · 2026-12-13 · Nothing leaves the user's nodes without saying so

Anything that sends user data outside the user's own nodes (web search, a browser's speech recognition that may
use a remote service) is labelled as external, and never used as a silent fallback. Rules out "best effort"
fallbacks to third-party services.

## D5 · 2026-12-13 · Agent Apply writes only the reviewed diff

The agent's workspace records the original files' state when it starts. Apply writes only the files in the
diff the user approved, refuses when one of them changed in the original since the snapshot, and restores what it
wrote if it fails halfway. Rules out mirroring the whole workspace back.

## D6 · 2026-12-13 · Reads are pure

`GET` endpoints never change state: reading a chat from another device does not rebuild, clear or reorder the live
session. State changes go through `POST`/`PATCH`/`DELETE`.

## D7 · 2026-12-13 · The 0.7.0 interface (decided by Claude, delegated by the owner)

The owner delegated the 0.7.0 design. Principles: mobile-first, content before chrome, one primary action per
screen, progressive disclosure for technical detail, WCAG 2.2 AA. The Obsidian + Emerald identity and the design
tokens stay; the change is organisation, not a new look. Mockups: [design/0.7.0.md](design/0.7.0.md).

**Breakpoints.** Cover (< 600 px, Fold closed ~411): one column, bottom navigation. Opened (600-1023 px, Fold
opened ~750-884, tablets): one column up to 760 px of reading width, bottom navigation, the Canvas opens as a full
sheet over the chat. Desktop (>= 1024 px): sidebar + chat; with the Canvas open the sidebar collapses to a 56 px
rail and the chat/Canvas split is resizable (kept per device).

**Top bar.** Menu · chat title with the node status dot (tap: node and model details) · search. The Canvas button
appears only when the chat has a result (with a count). The Casual/Pro switch moves to Settings (per-message
details stay one tap away). The model picker moves to the composer as a chip ("Auto ▾"), where the choice is made.

**Home.** No marketing copy. A greeting and up to four actions built from what the node can do: Resume (last
chat), Ask your files (knowledge base), Create (image / video / music, only those available), Talk (voice mode),
plus the recent chats on phones. The demo notice is one line.

**Composer.** The + menu is grouped: Attach (file, photo), Search (web · external, knowledge base), Create (image,
video, music, 3D part), Tools (deep thinking, on this device). The active mode shows as a removable chip above the
input; attachments are chips with an ×; the draft is kept per chat.

**Chats.** Full-text search over titles and messages (SQLite FTS5) with snippets, opening at the matching message;
rename, pin and archive from a ⋯ menu on each chat; the list is paginated.

**Library.** Paginated grid with thumbnails generated once, media loaded on demand, keyboard-reachable tiles, a
viewer with a visible close and focus return, protect-from-rotation, and the space used.

**Accessibility (WCAG 2.2 AA).** Visible focus on every control (2.4.7, 2.4.11), targets of at least 24×24 CSS px
(2.5.8; 44 px for primary touch targets), text contrast 4.5:1 in both themes, `prefers-reduced-motion` honoured,
status changes announced through one polite live region, dialogs trap focus and give it back.

**Adjustments after the mockups.** The composer chip is the work mode (`#profileSelect`: Auto, Data Analyst,
Developer, Writer); its menu also holds the model (`#variantSelect` and its node); the pipeline stays in Settings.
On desktop the top-bar search opens the Ctrl+K palette and the sidebar field filters chats. Between 600 and
1023 px the bottom navigation is centred at most 580 px wide. Below 600 px the mode and attachment chips sit on
one line that scrolls sideways; one Create mode at a time, Search and Tools toggles combine. Home and composer
build the same Create list from the node's capabilities (3D part included).

Rules out: a new visual identity, a component framework, separate phone and desktop apps.

## D8 · 2026-12-13 · Media jobs go to a GPU node only when the owner allows it

Forwarding is off by default. The owner allows it per peer and per media kind (images, video, music, parts) in
Settings → Network and devices: "always there" or "there, else here"; one node per kind, stored in the mesh config,
owner-only to change. Nothing is forwarded silently (D4): the route line shows "On gpu-node", and when the allowed
node is offline, refuses the token, runs an incompatible version or cannot make the kind, the request is refused
with the preview's own words; it is made here only with "there, else here", and the answer says so.

The entry node owns the record: one job id links the request, the chat, Activity and the library item. It submits
to the peer's own media route with the peer's token (never its own or another peer's) and an Idempotency-Key
derived from that id, polls the peer, mirrors phases and Stop, and copies the files into its own library (size
caps, timeout, content type, sanitized names). A failed copy is "done on gpu-node, not copied" with Retry copy,
never a success. After a restart it resumes polling instead of marking the job interrupted. A peer without job
status (an older version) is "limited": only its existing media routes, labelled. On the GPU node a peer-scope
token sees, stops and downloads only the jobs and library items it started (they record it as their origin), and
a chat id it sends is ignored. Rules out automatic offloading and results that live only on the GPU node.
