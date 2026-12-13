# LocalMesh 1.0 plan

Approved by the owner on 2026-12-13, from the product audit of `main` at `be9dc50`. This is the plan the work
follows from 0.6.2 to 1.0. What is done and what is next lives in [PROGRESS.md](PROGRESS.md); the reasons behind
architectural choices in [DECISIONS.md](DECISIONS.md). [ROADMAP.md](ROADMAP.md) is the history of phases 0-13.

## The product

**Open LocalMesh from any of your devices, say what you want, and find the result again together with the files
and decisions that produced it.** The system knows which machines can do the work, says where the data will go and
handles the wait for the GPU.

First audience: one person with one or more computers, a phone and a GPU shared between models, developer tools and
creative work. The same interface must stay useful on a single laptop with no other nodes. Families with separate
archives are a later decision: today's device tokens decide which APIs a device may call, they are not private
profiles.

**The proof of the product** is one complete task. From the phone I open a project, attach a photo and turn it into
a clip on the GPU node. While it renders I close the phone and keep chatting from the PC. I reopen the project, find
the clip in the right place, change the format and compare the two versions. If the GPU node is off I learn it
before sending; if the job stops I find the request and can retry it once.

### What to keep

- The GPU governor: it handles real contention (running requests, model switches, outside programs, batches) and
  its state already explains waits.
- Model import, hardware-based selection, benchmarks, APIs for many clients, MCP tools and recovery of interrupted
  answers. Integration contracts (see [AGENT_FIDELITY.md](AGENT_FIDELITY.md)) stay stable through the changes.
- Italian voice with barge-in, Canvas, 3D printing and media creation sharing one infrastructure. No separate panel
  per format.

## Releases

| Version | Goal | Plan phase |
|---|---|---|
| 0.6.2 | Protect the user's work: data integrity, honest privacy, no silent failures | A |
| 0.7.0 | Find and understand: search, library, composer, home, phone layouts (mockups first) | B |
| 0.8.0 | Long jobs you can trust: persistent job log, recovery, concurrency, GPU wait explained | C |
| 0.9.0 | One mesh: capability catalogue, per-chat model choice, route preview, media on the GPU node | D |
| 0.10.0 | Projects: instructions, sources with citations, versions, export and restore | E |
| 0.11.0 | Creative studio and voice: photo to clip, lyrics to song, variants, voice on the phone | F |
| 1.0.0 | Consolidation, clean installs on every OS, docs and site, public launch | - |

Each release is usable on its own; dependencies: B needs stable sessions (A), remote routing (D) needs the
persistent job log (C), single-node creative paths (F) may start once C is done.

## 0.6.2: protect the work

P0 = lost work, wrong sources or behaviour that breaks the privacy promise. P1 = frequent obstacles.

| # | Change | Evidence (audit, synthetic data) | Done when |
|---|---|---|---|
| 1 | **Agent Apply applies only what was reviewed** (P0) | The diff showed file A; B changed in the original after review; Apply copied A and B and wiped the user's B. | A snapshot of the original at the start; Apply writes only files in the approved diff; a file changed since the snapshot blocks Apply with a conflict; a failure halfway restores what was written. Tests for A by agent, B by user, A by both, new file conflict, failure mid-copy. |
| 2 | **Regenerate is reversible** (P0) | The rewind behind "Regenerate" deleted both messages before a new answer existed. | The old answer stays until the new one is saved; an interrupted regeneration keeps the original. |
| 3 | **A turn is saved atomically and a failed save is visible** (P0) | Session and messages are written in separate transactions; a write error is only logged and the stream ends as a success. | One transaction per turn; a save error reaches the client ("answer ready, not saved"). Old databases stay readable. |
| 4 | **Reading a chat has no side effects** (P0) | An image uploaded in an existing session was in the model's memory; after a GET of the chat it was gone. | GET never rebuilds or clears the live session; a second device reading the chat leaves the first one's turn intact. |
| 5 | **Media-only chats exist** (P0) | The first request in a new chat made a song: the library item answered 200, its chat 404. | The session is created before the job; "Open chat" on an item without a valid chat says so; images, video, music and CAD covered. |
| 6 | **Knowledge-base sources have a stable identity** (P0) | Two folders named `docs`, each with `file.txt`, became one source; after deleting the second file and rescanning, its words were still found. | Sources keyed by root identity + relative path; removed files lose their chunks and vectors; reconciliation only after a complete scan. |
| 7 | **Two devices, one chat** (P1) | Turn state and cancel are keyed by session: two sends in one chat overwrite each other. | A request id per turn; one generating turn per chat (a second send gets a clear 409 or joins); cancel targets the right turn. |
| 8 | **Visible destinations, no implicit external services** (P0) | "100% local" while web search sends the question to DuckDuckGo and dictation may fall back to the browser's (sometimes remote) speech recognition. | Dictation never falls back to browser recognition without an explicit opt-in; web search is labelled as external; the home claim matches the behaviour. |
| 9 | **No silent failures** (P1) | A sung-song request with an empty plan became an instrumental; web search errors look like "no results"; Activity's Stop ignores the HTTP result; job lists evict running jobs; Excel reads only the active sheet (5,000 rows), PDFs 40 pages, without saying so. | Each case reports what happened: fallback flagged, search error distinct from empty, Stop failure shown, only finished jobs evicted, document coverage stated. |
| 10 | **Backup, release hygiene, 0.6.2** | Site says v0.3.0, package v0.6.1, `main` 27 commits past the tag; the shell installer clones the default branch while the updater follows tags. | Verified backup and restore of both nodes' data before any migration; versions aligned; release notes; tag and GitHub release. |

Gate to 0.7.0: automated tests for every P0 case; a conflict on a touched file blocks Apply; an unrelated file stays
untouched; a write error is never reported as saved.

## 0.7.0 to 1.0 (scope; detailed in their issues)

- **0.7.0 Find and understand.** Full-text search over all chats (SQLite FTS5) with snippets; rename, pin,
  archive; paginated library with thumbnails and protection from rotation; removable attachments; per-chat
  drafts; a composer menu grouped as Attach, Search, Create, Tools; an adaptive home and top bar; a "connect to a
  ready PC" first run; Fold cover/opened and desktop-with-Canvas layouts; keyboard and focus accessibility; site
  refresh. **High-fidelity mockups are agreed with the owner before implementation.**
- **0.8.0 Long jobs.** Persistent job log (state, phase, node, result refs) reconciled with real processes after a
  restart; "Interrupted - Retry"; idempotent resubmit; Stop requested/confirmed/failed; phases timed separately
  (prompt writing, queue, GPU switch, load, generation, transfer, save) with estimates only once measured.
- **0.9.0 One mesh.** Each node publishes capabilities, formats, limits, readiness and protocol version; per-chat
  model preference separate from the node default, "Auto" always available; a route preview before sending; media
  jobs forwarded to an explicitly allowed GPU node with the result findable from the entry node; offline nodes and
  mixed versions handled.
- **0.10.0 Projects.** A project groups instructions, chats, attachments, sources, Canvas work, media and agent
  results; "Context used" shows what the model saw; citations open the excerpt; export archive with manifest and
  hashes, restore tested on a second install; optional personal memory that can be read, edited and deleted.
- **0.11.0 Creative studio and voice.** Photo to clip from the library (format, quality, crop preview); lyrics
  editor before rendering, "same lyrics, another style", A/B variants with stored parameters; voice tested on the
  Fold (latency to first useful sentence, false barge-ins, lost syllables).
- **1.0.0.** Clean-install runs on Windows, Linux and macOS; one update channel; docs and site match the product;
  measurements below met.

Maintenance carried inside the releases: split `app.js` and `api.py` (each over 3,000 lines) step by step with
contract tests; benchmark results keyed by weights id, engine version and test version.

## How we measure

Main indicator: the share of test jobs where the user gets a usable result and finds it again from a second device
without repeating the request.

| Measure | First threshold | Method |
|---|---|---|
| Integrity | zero foreign overwrites and zero lost turns in the regression cases | automated, every change |
| Recovery | 20/20 without duplicate jobs or orphan results | controlled disconnect, reload, sleep, restart |
| Search | 95% of searches under 300 ms on the reference node | 10,000 synthetic chats, index built |
| First use | 4 of 5 people reach a real answer in under 3 minutes with a ready node | observed test |
| Documents | 27/30 correct answers with a verifiable excerpt, plus 10 unanswerable cases | Italian documents, tables, same-name files |
| GPU queue | 8 of 10 real times inside the interval shown | estimates only after enough samples |
| Voice | median and p95 latency to the first useful sentence measured, then improved without more errors | 30 Italian sentences on the Fold |

## Out of scope for now

A native app, a frontend rewrite, an extension marketplace, two-way sync of every node, and more large models before
a measured benefit. Later candidates: local automations (after the job log), an editable SVG Canvas experiment,
optional personal memory (after projects), family use (after owners, archives and permissions are defined).
