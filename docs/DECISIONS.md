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

## D9 · 2026-12-13 · Projects, citations and portable archives (0.10.0, decided by Claude, delegated by the owner)

Design and mockups: [design/0.10.0.md](design/0.10.0.md). Principles as in D7: mobile-first, one primary action
per screen, show what the model saw, WCAG 2.2 AA, no new visual identity.

**Decision.** A project is a container in `sessions.db`. It has a name, a colour, optional instructions and its
own sources. A chat joins it through a nullable `sessions.project_id`; NULL means "no project", and every existing
chat starts that way with no migration of its rows. Media, Canvas work and agent results are filed through the
chat they came from, plus explicit links. Projects live in a section at the top of the drawer and sidebar, above
"Chat senza progetto". A project chat searches only its project's sources. Every answer saves the context it was
given (`message_context`: instructions, memory, history, attachments, numbered excerpts, web, each with a status),
and the "Contesto usato" panel and the citations read only that record. Citations are numbers in the text, drawn
only for excerpts that were really given, plus a row of source chips listing every excerpt. Retrieval reports
`no_results`, `unreachable` and `unreadable` as three separate states. Export is a zip with `manifest.json` and
`checksums.sha256` (SHA-256 per file), written from an allowlist so that credentials cannot get in. Restore is
always a dry run first, and it never replaces or deletes existing data: a conflict is kept as a copy, merged
(only what is missing is added), or skipped. Personal memory is optional and off by default; an item is saved
only when the user confirms it, and it can be read, edited and deleted.

**Alternatives considered.** Navigation: a fifth bottom-nav tab (it splits the chats in two places and crowds 411
px), or a top-bar project switcher (it hides where you are behind a menu that already shows node details).
Citations: footnotes under the answer with no markers (calmer, but the sentence-to-source link is lost and it is
long on phones). Data: a separate `projects.db` (projects and chats could not commit together), or a many-to-many
chat-project link (more than one home for a chat makes move, delete and export ambiguous). Restore with a
"Replace" option (one wrong tap loses newer work). Automatic memory (the model saving facts on its own breaks
D4's "nothing without saying so").

**Why.** This is what people already know from current assistants (projects next to chats, chats inside
projects), at no cost to the single-laptop case: no project is still the default. Small local models emit
citation markers unreliably, so the dependable part is the server's record of what was given, and the markers
are only drawn when they match it. Saving the context with the turn keeps the panel and the excerpts true after a
restart, on a second device and after files change (D6). Allowlisting what the exporter reads is safer than
filtering secrets out afterwards.

**Consequences.** `sessions.db` goes to schema 2: new tables and two nullable columns, an idempotent step
(`user_version` can drop to 0 on a SQLite without FTS5), and explicit deletes of `message_context` where messages
are deleted. `KnowledgeBase.search()`/`format_context()` gain a scope and return a status object. The Settings
"Project agent" is renamed "Code agent". Export and restore are owner-only and run as jobs. Rules out: chats in
several projects, citations the server cannot back with a saved excerpt, credentials or search indexes in an
archive, and a restore that overwrites.

## D10 · 2026-12-13 · One update channel: GitHub releases (1.0.0, decided by Claude, delegated by the owner)

**Decision.** Every LocalMesh updates to the newest published GitHub release: the tag `releases/latest` returns
(`vX.Y.Z`; drafts and pre-releases are never offered). The in-app Check Updates (`/api/app/update`),
`localmesh update` and the one-line installers all ask that one question; the installers, run again on an
existing install, hand over to `localmesh update`. Each install knows how it was made (`updater.detect_install`):
a git checkout (what the installers create) fast-forwards to the release tag; a desktop bundle, a pip install and
a Docker image cannot safely replace themselves, so LocalMesh says exactly what to do (which file, which command).
Versions are compared as numbers (`0.10.0` is newer than `0.9.9`). An update is refused (409 in the API) while the
job log has a job queued or running whose LocalMesh is alive. The updater only runs a short list of git commands
(fetch, merge `--ff-only`, read-only queries), never `reset`, `clean`, `checkout` or `stash`, and never reads or
writes `~/.localmesh`. `LOCALMESH_UPDATE_CHANNEL=main` stays as a developer override for checkouts (every commit
on `main`), documented as such. A Clean install workflow runs the one-liners on fresh Windows, Linux and macOS
runners on every PR: install this commit, start in mock mode, check `/health`, the version in `/api/system` and the
web UI, then uninstall (new `uninstall.sh`/`uninstall.ps1`, which keep the data folder).

**Alternatives considered.** Keep two equal channels, stable and main (two answers to "am I up to date?", and the
nodes deployed from `main` reported "newer than the release", which reads like an error). PyPI as the channel (no
package is published there, and a checkout or a bundle would still need their own path). A self-replacing bundle
(the running executable is locked on Windows, and an unsigned download that rewrites itself is a worse trust story
than "download this file"). Comparing the installed version against the newest local tag only (the old updater: a
checkout that never fetched tags never saw a release).

**Why.** The plan's 1.0 criterion is "one update channel", and the 0.6.2 audit found the installer and the updater
following different things. A release is what is tested (the release workflow runs the suite and smoke-tests the
bundles) and what has notes; a commit on `main` is not. Telling a bundle or pip user what to do is honest and safe,
and keeps the in-app button useful on every install. Refusing during a job uses the job log that already survives
restarts (0.8.0), so an update cannot cut a render.

**Consequences.** `updater.py` holds the channel, the install detection and the version comparison;
`storage/jobs.running_jobs()` reads the job log without opening it for writing. The installers accept
`LOCALMESH_REF` and `LOCALMESH_REPO_URL` (testing only; CI installs the PR's own commit with them). A release must
be published (not left as a draft) for anyone to get it. Rules out: updating while a job runs, an updater that
deletes or rewrites files it did not create, and a second "channel" for users.

## D11 · 2026-12-13 · A benchmark result counts only for the key it was measured on

A model benchmark result is stored with its key: weights digest, engine build and backend (plus the external
server, for a model another server holds), test version and node. Model selection uses a result only when every
part equals the model's key now; a result from an older engine, file or test is kept and shown, never reused.
Results written before keys existed are "unknown version": readable, never deleted, never used to pick models.
Selection never hashes a file: it reads the digest cache (path + size + mtime), and a benchmark run fills it.
A model served only by an external server has no local file to hash: its file name stands in, and the server's
address and build are part of the engine. Rules out reusing a measurement after an engine update or a new upload.

## D12 · 2026-12-13 · A job's time estimate is learned from this node's own comparable jobs

A media job (image, video, music, printable part) is shown "Usually 2–3 min" only when this node has finished at
least 5 comparable jobs: same kind and settings bucket (video: size, seconds and steps, i.e. draft or final; music:
length to the nearest 30 s with explicit edges (45–74 s is 60 s), sung or instrumental, and the steps when the
request sets them; image: size, steps and count; part: rounds and prompt or code).
The interval is the 10th to the 90th percentile of the newest 30 of them, rounded outwards (5 s steps under 90 s,
whole minutes above; a low bound of 0 is shown "under 5 s"). A sample is a completed job, never stopped, with every
phase measured and no wait for a GPU lent to another program (a flag kept on the job, `jobs.lent`, jobs.db v6: the
queue phase's detail is overwritten when what it waits for changes). It covers the job's own work once it has the
GPU, GPU switch and model load included (the person waits for them); writing the prompt or the lyrics and the wait
in the queue are left out. The jobs ahead are the media jobs queued or running here when the estimate is given,
whenever they were submitted (a song gets its estimate after its lyrics, behind a clip that came later). When every
one of them has an estimate and no chat answer, part or lent GPU is in the way, what is left of them is added and
the estimate says so (`covers: "queue"`); otherwise it is the job's own work only (`covers: "render"`) and a card
of a job that still waits says "Usually 1–2 min once it starts" (Activity: "without the queue"). The estimate is
computed once, when the job starts (a song: once its length is known), sent with the job (`estimate: {low_s,
high_s, samples, covers}` or null) and kept in the job log, so `scripts/measure_gpu_queue.py` can score it against
the real time (target 8 of 10 inside).
Known limits: the sum assumes the jobs ahead go first, but the GPU turn is not first come first served (the
governor serves the chat model first and lets a batch finish its turn; the video and music worker's render turn is
a plain lock), so a job that arrives later can overtake one that waits and make its wait longer than shown. Kept
as it is rather than changing the governor's locking; the measure shows how often it matters.
Replaces the #147 rule (3 runs, switch and load left out, recomputed on every poll). Rules out a number made up
from another node, from a model card or from fewer than 5 jobs.
