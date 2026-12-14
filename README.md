# LocalMesh

**Open-weight AI on the devices you own.**

LocalMesh runs chat, image, video and music models on your own computers and shares one GPU between them in turns
(the GPU governor). It links your PC, Mac, mini-PC and phone into one mesh, gives IDEs and coding agents an OpenAI-,
Anthropic- and Ollama-compatible API, and comes with a code agent whose changes you review before Apply, a
knowledge base, a voice mode with characters, printable 3D parts and an installable phone app (PWA). Site:
<https://alexlunder.github.io/localmesh/>.

Your chats, files and media stay on your nodes. What can leave them is labelled and off until you choose it: web
search, the browser's own dictation (which may send audio to the browser vendor; it asks first and can be turned off
in Settings), and downloads of models and the engine.

Requirements: Windows 10/11, macOS (Apple Silicon or Intel), Linux or WSL, with Python 3.11+ and git ([Quickstart](#quickstart)).
A GPU is optional: an NVIDIA card (CUDA), Apple Silicon or an AMD/Intel card (Vulkan) runs larger models; a CPU-only
machine runs the small tier, or uses a GPU node in the mesh.

## What it does

- **Chats and projects.** Full-text search over every chat, rename, pin and archive. A project groups chats with
  its own instructions and sources; answers cite the excerpts they used as `[1]`, and **Context used** shows what
  the model was given for each answer.
- **Personal memory, off by default.** Turn it on in Settings → Memory. The assistant proposes a fact and it is
  saved only when you accept it; every item can be read, edited and deleted.
- **Export and restore.** Settings → Appearance and preferences → Data, or a project's menu: one `.zip` with a
  manifest and a SHA-256 per file, never your tokens. A restore is checked first and never replaces what is there.
- **Images, video, music and 3D parts**, kept in the media library and in their chat. **Photo to clip**: "Make a
  clip" on a library image or an attached photo, with format, crop and draft or final quality. **Music studio**:
  edit the lyrics before composing, get two takes (A/B), keep one, then "Same settings again" or "Same lyrics,
  another style".
- **Live voice.** Hands-free talk with barge-in, local Whisper and Piper voices, and optional
  [characters](docs/CHARACTERS.md). `?debug=voice` shows the timings; [VOICE_TEST.md](docs/VOICE_TEST.md) is the
  phone test.
- **Code agent** (Settings → Code agent): works on a copy of a folder, runs your tests in a sandbox, and Apply
  writes only the files in the diff you reviewed.
- **Knowledge base**: your folders and documents, searched by keyword and by meaning.
- **One GPU, taken in turns** ([GPU governor](docs/GPU_GOVERNOR.md)). Running work is never cut. **Lend the GPU**
  to another app (a 3D render, a game) from Settings → This computer or Activity, and take it back when you want.
- **A mesh of your devices.** Nodes pair with a PIN and revocable tokens. A small node sends chats to a stronger
  one; media jobs go to a GPU node only for the kinds you allow (Settings → Network and devices), and the result
  comes back into the library of the node you asked from.
- **Long jobs that survive restarts.** Every job is in a job log with its phases; Activity shows it, Stop says
  whether it really stopped, and a job cut by a restart shows "Interrupted" with Retry.
- **APIs for apps and agents**: OpenAI `/v1`, Anthropic `/v1/messages`, an Ollama-compatible API and MCP;
  `localmesh launch` starts Claude Code, Codex, OpenCode or Pi on a node.
- **Models that fit, measured.** LocalMesh reads your hardware and suggests a tier, reuses models already in
  Ollama or LM Studio, and records each model's speed per engine build. Benchmark results (Settings → Models →
  Measure models, or `localmesh bench-models`) are kept with the weights, engine build and test version they were
  measured on, and only results that match the model as it is now are used to pick models.

---

## Highlights (v1.0.0)

The first stable release ([1.0 plan](docs/PLAN_1.0.md), milestone 7).

- **Install, update and uninstall on Windows, Linux and macOS.** The one-line installers are tested on fresh
  machines in CI on every change. Every install updates from one place, the newest GitHub release, and an update
  waits while a job is running.
- **Nothing you type is lost.** A question is saved when its answer starts, so a restart, Stop or error leaves it
  in the chat with the answer marked as interrupted and a Retry that does not repeat the question.
- **Time estimates for GPU jobs.** After five similar jobs a node shows "Usually 2–3 min" for videos, songs and
  3D parts, learned from its own past jobs.
- **Benchmark results you can trust.** A result counts only for the weights, engine, test version and node it was
  measured on; older results say "measured earlier".
- **Measured.** Search answers 95% of queries in well under 300 ms over 10,000 chats; 20 of 20 recovery cycles
  without duplicates; 29 of 30 document questions answered with the right excerpt, 10 of 10 unanswerable ones
  declined ([measures](docs/MEASURES.md)).

## Highlights (v0.11.0)

Media and voice ([1.0 plan](docs/PLAN_1.0.md), milestone 6).

- **Photo to clip.** Pick a photo, choose 9:16, 1:1 or 16:9 or keep the source shape, move the crop, then make a
  short draft or a final clip. The clip keeps the settings it was made with, so "Again" repeats them.
- **Music studio.** Write or generate the lyrics before composing, then get two takes of the same song (A/B) with
  different seeds. Keep one and the other goes; "Again" and "Another style" reuse the stored parameters.
- **Live voice that survives a bad network.** Voice chunks are numbered and retried, a lost chunk is sent again
  once, and `?debug=voice` shows timings; `docs/VOICE_TEST.md` is the phone test.
- **Lend the GPU to another app.** Settings → This computer (or Activity) frees the card for a 3D render or a game: LocalMesh unloads
  its own models, writes the shared GPU lock, and takes the card back when you press Resume or after the idle
  time you chose. It never stops another program's model.

## Highlights (v0.10.0)

Projects ([1.0 plan](docs/PLAN_1.0.md), milestone 5).

- **Projects keep work together.** A project has its own instructions, chats, attachments, sources, media and
  agent results. Its home has four tabs: Chat, Media, Results and Sources. "Add to project" works from the
  Library, and "Make a variant" starts a linked copy of a chat.
- **Answers cite their sources.** A project's files and folders are indexed and searched only inside that project.
  An answer marks its sources as [1], [2] and opens the exact excerpt. The "Context used" panel lists what reached
  the model for each answer: the instructions, the excerpts and the memory.
- **Personal memory, off until you turn it on.** The assistant proposes a fact to remember and you accept or decline
  it. Every item can be read, edited and deleted, globally or per project, in Settings. The memory goes with the chat
  to peer nodes, and the settings say so.
- **Export and restore.** One archive holds a project, or everything: a manifest, a SHA-256 for every file,
  attachments, and optionally media and memory. Your token and home folder are never in it. A restore checks the
  archive, shows what it would add and what conflicts, then writes. It never overwrites a file, never pushes
  existing media out of a full library, and gives a chat a new id rather than share another chat's folder.

## Highlights (v0.9.0)

One mesh ([1.0 plan](docs/PLAN_1.0.md), milestone 4).

- **Every node says what it can do.** Each LocalMesh publishes a catalogue of its functions (chat models,
  images, video, music, parts, speech), limits, readiness and protocol version; the other nodes read it with
  their own token to decide where work runs.
- **See where a message will run before sending it.** The route line under the composer says "Here", "On
  gpu-node" or why it cannot run; a forced node that is offline is refused with the same words, never silently
  replaced.
- **Each chat keeps its own model.** Pick a model for one chat from the composer chip; Auto is always there and
  the node default does not change. The chat holds the GPU for its whole message, so it never switches models
  in the middle; a model that cannot load or read images falls back to Auto and says so.
- **Media made on the GPU node, found on this one.** When the owner allows it (per node and per kind, off by
  default), images, video, songs and parts are made on the GPU node and copied back: one job, one library item,
  one chat link, with progress, Stop, Retry and "Retry copy" if the copy fails. Peer tokens only see the jobs
  they started.

## Highlights (v0.8.0)

Long jobs you can trust ([1.0 plan](docs/PLAN_1.0.md), milestone 3).

- **Jobs survive a restart.** Every image, video, song, part and answer is written to a job log
  (`~/.localmesh/jobs.db`). After a restart or a crash, work that was cut off shows as **Interrupted · Retry** in
  Activity and in its chat; Retry goes through the normal route and the GPU governor. LocalMesh never kills,
  adopts or unlocks a process it did not start.
- **No double jobs.** Each submit carries an idempotency key: a double tap, a reconnect or Retry pressed twice
  returns the same job. A different request with the same key is refused.
- **Stop tells the truth.** Stop is *requested* until the worker confirms it; then *stopped*, or *stop failed*
  with the reason (worker refused, unreachable, no confirmation, finished anyway).
- **Where the time goes.** Each job records its phases: writing the prompt, queue (and what it waits for), GPU
  switch, model load, generation, transfer, save. An estimate ("Usually 2–3 min") appears only after five
  finished jobs of the same kind and settings on that node, and says what it leaves out.

## Highlights (v0.7.0)

The interface release of the [1.0 plan](docs/PLAN_1.0.md), designed for the Fold closed (~411 px), the Fold
opened (~750-884 px) and the desktop ([D7](docs/DECISIONS.md), [mockups](docs/design/0.7.0.md)), to WCAG 2.2 AA.

- **Find any chat.** Full-text search over every title and message, with the matching snippet; opening a result
  jumps to that message. The chat list is paginated, and each chat has a ⋯ menu to rename, pin, archive or delete.
- **A composer that shows what it will do.** The + menu is grouped (Attach, Search, Create, Tools) and lists only
  what your node can make; active modes and attachments are chips you can remove; the "Auto ▾" chip picks the work
  mode and the model. Drafts are kept per chat, and a failed send keeps your prompt with a Resend that never sends
  twice.
- **A home that starts work.** A greeting and up to four actions built from what the node can do (Resume, Ask your
  files, Create, Talk) instead of marketing copy. The top bar is menu · chat title with the node status · search;
  the Canvas button appears only when there is a result.
- **Layouts for every screen.** Bottom navigation on phones and the opened Fold (with the Canvas as a full sheet);
  on desktop the sidebar folds to a rail when the Canvas is open, and the split is resizable, also by keyboard.
- **Accessible.** Visible focus everywhere, 44 px touch targets, dialogs that hold and give back the focus, one
  polite live region for status changes, 4.5:1 contrast in both themes, reduced motion honoured.
- **A library that scales.** Thumbnails made once, pages of 40, audio and video loaded only when played, items you
  can protect from automatic rotation, and the space used.
- **Privacy you can revoke.** Settings → Privacy turns browser dictation off again; the site now says plainly what
  stays on your devices and what is external.

## Highlights (v0.6.2)

First release of the [1.0 plan](docs/PLAN_1.0.md): protect the user's work.

- **Agent Apply writes only the reviewed diff.** A file changed in your folder after the agent started is never
  overwritten: Apply refuses with the list of conflicting files, and a failure halfway restores what was written.
- **Regenerate never loses an answer.** The old answer stays until the new one is saved; a failed or stopped
  regeneration keeps it, and it is never applied over a media result or another device's turn.
- **Chats are saved whole.** A turn is one transaction; a failed save is shown instead of looking saved. Reading a
  chat from another device no longer drops the images and documents of the conversation in progress, and two
  devices cannot overwrite each other's turn in one chat.
- **Media made from a chat stays in it.** A first image, video, song or part in a new chat creates the chat with
  the request and the result; "Open chat" on an item whose chat was deleted says so.
- **Knowledge base sources keep their identity.** Two folders with the same name stay apart, removed files really
  leave the index, and a partial scan deletes nothing.
- **Honest about where data goes.** Dictation never falls back to the browser's (possibly remote) recognition
  without asking; web search is labelled as an external service; the home no longer claims "100% local".
- **No silent failures.** A song that could not get lyrics says it was composed as an instrumental, a failed web
  search is not "no results", Stop in Activity reports a refusal, running jobs are never evicted, and documents say
  when sheets, rows or pages were left out.
- **Release hygiene.** The installers follow the newest release (`LOCALMESH_UPDATE_CHANNEL=main` for the
  development line), like the in-app updater.

## Highlights (v0.6.1)

- **Characters.** A folder under `~/.localmesh/characters/` gives the voice mode a persona, its own voices and a
  face the folder ships itself (`docs/CHARACTERS.md`); the face fills the panel, changes expression before each
  sentence and moves its mouth with the words. `localmesh character-loops` renders a character's expression clips
  ahead of time on the GPU node.
- **Voice mode.** A dedicated button beside the dictation mic; the guidance is in the conversation's language;
  Whisper's phantom "subtitles by..." transcripts count as silence.
- **Video.** Image-to-video no longer doubles its memory (every image clip ran out of memory on 24 GB), clips asked
  together take turns, the worker restarts itself after running out of memory, the first image is cropped instead
  of stretched and any shape renders at about 720p; `/v1/videos` takes a negative prompt.
- **One Stop.** Activity stops images, videos (also mid-render), parts, agent runs and answers being written;
  restored chats put their images, videos and parts back where they were made.
- **Under the hood.** The web app's shared state lives in one module (`ui/state.js`); licences and fit of the image
  and video models are reviewed in `docs/MEDIA_MODELS.md`.

## Highlights (v0.6.0)

- **Voice conversation.** Talk to any chat and hear the answer sentence by sentence while it is still being
  written, with local Piper voices (`localmesh voice install it_IT-paola-medium`, about 0.1 s per sentence).
  Hold to talk, or turn on hands-free: LocalMesh hears when you stop, starts transcribing and answering at the
  first pause, and stops when you talk over it. A client with a face also gets each sentence's emotion and
  timed mouth shapes. `localmesh voice install whisper` adds an accurate local transcription (Whisper
  large-v3-turbo on the CPU).
- **Much faster on Windows.** LocalMesh no longer reloads the trusted certificates for every connection
  (0.3 s each on Windows): on the GPU node it now adds nothing measurable over llama-server, and its status
  answers in 0.13 s instead of up to 3 s. A small node in front of it no longer waits for status probes.
- **The conversation memory follows the model.** With a long-context model the chat memory scales with its
  window (Qwen4 at 128K: about 48K tokens instead of 3.5K), a small node adopts the memory of the stronger
  peer that answers, the most recent answers reach the model in full instead of as summaries, and a meter
  above the composer shows how much is used.
- **Mesh fixes.** A step sent to a peer may be as long as the peer writes (a game asked from a small node was
  cut off mid-file), an automatic app fix goes back to the model that wrote the app, and an answer cut off
  before the end of its file says so.
- **The app.** A command palette (Ctrl+K or the search button), one scale for text sizes and corners, every
  UI string checked for an Italian translation in CI, settings usable on the Galaxy Fold cover screen.
- **Under the hood.** App updates follow release tags (`LOCALMESH_UPDATE_CHANNEL=main` for every commit), a
  documented GPU governor with leases for outside programs and an MCP server (`localmesh gpu-mcp`), a public
  agent-fidelity suite (`scripts/agent_fidelity.py`), mypy on the protocol modules, and `api.py`/`app.js`
  split into modules.

## Highlights (v0.5.0)

- **LocalMesh governs the GPU.** One queue decides whether the chat model, the image worker or the video model
  holds the card (`--gpu-governor`): nothing is interrupted, chats come first, images in bursts keep the card,
  idle Ollama models are unloaded, and another program's GPU lock freezes every switch.
- **Video, printable parts and a media library.** `/v1/videos` renders clips with Wan 2.2 TI2V-5B; the coder
  writes OpenSCAD that is rendered, checked and exported as STL/3MF. Every image, video and part is kept in
  `~/.localmesh/library` and comes back in its chat after a reload; `/api/jobs` lists what is running.
- **Agents get what they ask for.** Claude Code's adaptive thinking turns reasoning on with the model's
  thinking sampling, and the reasoning streams as thinking blocks; tool-result images, PDFs, stop sequences,
  parallel tool calls, context-overflow errors that trigger compaction, and Codex's `apply_patch` /
  `local_shell` tools all translate correctly.
- **Security hardening.** Every route needs the token except the app shell; device tokens have scopes
  (`full`, `api`, `peer`); pairing hands out revocable peer tokens instead of the main token; the sandbox hides
  the environment, `/run` and every home; Blender is opt-in (`--allow-blender`); tokens stay out of logs.
- **Reliability.** Logs in `~/.localmesh/logs` (one per model server), `/health` never blocks on a model
  load, the llama.cpp engine is pinned and checked against GitHub's SHA-256, desktop bundles carry the model
  catalog and are smoke-tested before publishing, and `/api/system` names the exact build.
- **A friendlier app.** Italian throughout, the last chat comes back after a reload, the back button closes
  panels, one-shot image/video/part modes, better contrast and a "new version" notice.

## Highlights (v0.4.0)

- **Shares the GPU with your other AI services.** LocalMesh can use a llama-server you already run
  (`--external`), wait while an image worker holds the GPU instead of falling back to a small model, show who
  holds it, and give chats priority over an idle image model (`--chat-priority`).
- **More of the OpenAI and Anthropic APIs.** `/v1/responses`, `/v1/completions`, `/v1/embeddings`,
  `/v1/images/generations` and `/v1/audio/*` are new, alongside `/v1/chat/completions` and `/v1/messages`.
  Tool calls stream, reasoning is off unless asked for, and a GPU turn returns a 503 that clients can recognise.
- **Code agent.** It works on a copy of a folder with native tool calls, runs its tests in the bubblewrap
  sandbox, and shows you the diff; nothing in your folder changes until you press Apply.
- **Search by meaning.** Qwen3 Embedding runs on the CPU, and the knowledge base merges keyword and meaning
  rankings.
- **Images and voice.** Images come from a FLUX worker. Dictation and reading aloud go through Speaches
  (Whisper and Kokoro), so no audio is sent to the browser vendor.
- **Measured, not guessed.** Each model's speed is recorded per engine build, a dashboard flags slowdowns
  after an engine update, and a model benchmark picks what runs best on each machine.
- **Reliability.** Each device has its own revocable token. If a mesh peer drops mid-answer, another node
  continues it.

## Highlights (v0.3.0)

- **Modern UI v3 + Casual | Pro Mode**: Crisp offline Lucide-style vector SVG icons, animated **SVG Radial Gauges** (CPU, RAM, VRAM, GPU Compute), **Live Throughput (`tok/s`) Sparkline**, **Animated Mesh Topology Graph**, and 1-click **Casual** (clean everyday chat) vs **Pro** (telemetry, Deep Think, KB, Pipeline Override) switch.
- **Installable Mobile PWA**: Full-screen iOS & Android app experience over Tailscale/LAN with native bottom navigation (`Chat`, `Canvas`, `Mesh`, `System`), safe-area insets, and offline shell caching.
- **2026 Quality-First Model Lineup (`Tier 0 / 1 / 2`)**:
  - **Tier 0 (Ultra-Light `≤ 4 GB`)**: Qwen 3.5 4B (Coder/Reasoner/Vision) + Gemma 4 E2B (Writer)
  - **Tier 1 (Consumer `~8 GB`)**: Qwen 3.5 9B (Coder/Reasoner) + Gemma 4 E4B (Writer/Vision)
  - **Tier 2 (Prosumer `18–24+ GB`)**: **Qwen 3.8 27B** (`UD-Q4_K_M`, Coder/Reasoner/Vision) + **Gemma 4 26B-A4B MoE** (Writer)
- **Zero-Copy Local GGUF Import (`Import Local`)**: Automatically detects existing models in **Ollama**, **LM Studio**, and **HuggingFace cache** and links them via hardlink/pointer (**0 GB extra disk space**).
- **Disk Storage Manager & 1-Click Engine Updater**: View disk usage, delete individual models, **Clean Unused** legacy GGUFs in 1 click, and update `llama.cpp` directly from the Control Center.
- **1-Click Connect Apps & IDEs**: Built-in copyable configs for **Claude Code** (`/v1/messages`), **Cline / Continue / Cursor** (`/v1/chat/completions`), **MCP Server** (`localmesh mcp` & `POST /mcp`), and **Mobile PWA**.
- **Desktop System Tray (`localmesh tray`)**: Run quietly in the Windows/macOS/Linux system tray with instant open and VRAM unload controls.
- **Smart Mesh v2 + Code Runner + Folder RAG**: Warm-model affinity (`0s` swap), UDP LAN discovery + 6-digit PIN pairing (token exchange), heterogeneous Ollama/LM Studio/NVIDIA PAIR peers, opt-in Python/matplotlib runner (`--allow-code-exec`: on Linux with `bubblewrap` installed scripts run with no network, a read-only filesystem and a hidden `$HOME`; elsewhere only a static check + resource limits apply — `/api/system` reports `code_exec_isolation`), interactive HTML5 Canvas, Vision auto-resize, opt-in Web Search, and SQLite FTS5 Knowledge Base.

---

## Quickstart

### One-Command Install (No Manual Clone Needed)

You need **Python 3.11+** and **git**. Nothing else is downloaded until you ask for models.

| OS | Get the prerequisites | Install |
| :--- | :--- | :--- |
| **Windows 10/11** | `winget install Python.Python.3.12 Git.Git` (or python.org + git-scm.com) | `irm https://alexlunder.github.io/localmesh/install.ps1 \| iex` in PowerShell |
| **macOS** (Apple Silicon or Intel) | `xcode-select --install` (git) and `brew install python@3.12` | `curl -fsSL https://alexlunder.github.io/localmesh/install.sh \| bash` |
| **Linux / WSL** | `sudo apt install -y git python3 python3-venv` (Debian/Ubuntu) | `curl -fsSL https://alexlunder.github.io/localmesh/install.sh \| bash` |

The installer puts the newest [GitHub release](https://github.com/AlexLUnder/localmesh/releases/latest) in
`~/.localmesh/app` (`%USERPROFILE%\.localmesh\app` on Windows) as a git checkout with its own `.venv`, links any
Ollama / LM Studio models you already have, and on Linux/macOS adds `~/.local/bin/localmesh`. Then:

```bash
~/.localmesh/app/.venv/bin/localmesh app --real          # Linux / macOS
%USERPROFILE%\.localmesh\app\.venv\Scripts\localmesh.exe app --real   # Windows
```

Every pull request runs these installers on fresh Windows, Linux and macOS machines (the
[Clean install](.github/workflows/clean-install.yml) workflow): install, start, check the version and the web UI,
uninstall.

**Other ways to install.** The desktop bundles (`LocalMesh-windows-x64.zip`, `LocalMesh-macos-arm64.tar.gz`) on each
[release](https://github.com/AlexLUnder/localmesh/releases/latest) need no Python: unzip and run `LocalMesh`. macOS
marks downloaded apps as quarantined: run `xattr -dr com.apple.quarantine LocalMesh` in the unpacked folder the
first time. With pip: `pip install "localmesh[data] @ git+https://github.com/AlexLUnder/localmesh.git@vX.Y.Z"`
(the newest tag). Docker: see [Docker](#docker).

### Updating: one channel, GitHub releases

LocalMesh updates to the newest GitHub release, whichever way you ask: **Settings → This computer → Check Updates**,
`localmesh update`, or running the install one-liner again. It knows how it was installed and updates the right way:

| Installed with | What an update does |
| :--- | :--- |
| the one-liner, or a `git clone` | fast-forwards the checkout to the release tag and refreshes dependencies if they changed; restart LocalMesh |
| a desktop bundle | tells you which file to download from the release; quit, replace the folder, start again |
| pip | prints the exact `pip install --upgrade ...@vX.Y.Z` command |
| Docker | prints `git checkout vX.Y.Z && docker compose up -d --build` |

An update is refused while a job (an answer, an image, a video, a song, a 3D part, an export or a restore) is still
running;
wait for it or stop it in Activity. The updater only moves the code: chats, library, models, tokens and settings in
`~/.localmesh` are never touched. `localmesh update --check` only looks. Developers working on a checkout can follow
every commit on `main` instead with `LOCALMESH_UPDATE_CHANNEL=main` (or `localmesh update --channel main`); it is
not meant for everyday use. The decision is [D10](docs/DECISIONS.md).

### Uninstalling

```bash
curl -fsSL https://alexlunder.github.io/localmesh/uninstall.sh | bash      # Linux / macOS
irm https://alexlunder.github.io/localmesh/uninstall.ps1 | iex             # Windows PowerShell
```

This removes the app folder and the `localmesh` link, and keeps your data in `~/.localmesh`; delete that folder
yourself to remove chats, library and models too. A desktop bundle is removed by deleting its folder.

Chat, vision, the agent, the knowledge base, the APIs and the mesh work right after install. Some features need a
separate worker or a large download: images need a FLUX worker ([Images and voice](#images-and-voice)), video and
music need their own Python environments ([Video](#video), [Music](#music)), local voices come from
`localmesh voice install`, and sharing one GPU between them is the [GPU governor](#one-referee-for-the-gpu---gpu-governor).

### Import Existing Models (0 GB Extra) or Download, Then Launch

```bash
# 1. Reuse existing Ollama / LM Studio / HuggingFace GGUFs instantly (0 GB extra!)
.venv/bin/localmesh import-local

# 2. Or download llama-server and recommended Tier models
.venv/bin/localmesh pull

# 3. Launch in 1-click desktop mode (or `localmesh tray` for System Tray)
.venv/bin/localmesh app --real
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `localmesh app [--real] [--peer URL]` | 1-click desktop launcher (binds free port & opens Web UI) |
| `localmesh tray [--real] [--host 0.0.0.0]` | Launch in Windows/macOS/Linux System Tray (`pip install -e ".[tray]"`) |
| `localmesh serve [--real] [--host 0.0.0.0] [--port 8000] [--peer URL] [--token SECRET] [--no-auth]` | Start Web UI, Mobile PWA, OpenAI, Anthropic `/v1/messages`, and `/mcp` |
| `localmesh import-local` | Zero-copy link existing GGUFs from Ollama, LM Studio, and HF cache |
| `localmesh doctor [--tier 0-3]` | Inspect CPU/RAM/GPU (NVIDIA, Apple, AMD/Intel Vulkan) and recommended models |
| `localmesh pull [--tier 0-3] [--roles coder,writer,vision]` | Install `llama-server` and download GGUF + `mmproj` weights |
| `localmesh verify-models` | Hash downloaded models once and flag copies older than the tested upload |
| `localmesh status` | Show local status of `llama-server` and downloaded GGUF files |
| `localmesh mesh-status [--peer URL \| --config mesh.yaml]` | Probe online status, latency, and backend of Tailscale/LAN peers |
| `localmesh mcp [--real] [--peer URL]` | Run LocalMesh as a stdio MCP Server for Claude Desktop, Cursor, or VS Code |
| `localmesh update [--check]` | Update to the newest GitHub release the right way for this install (refused while a job runs) |
| `localmesh kb-add <folder>` / `localmesh kb-search "<query>"` | Index local folders into SQLite FTS5 Knowledge Base and search via BM25 |
| `localmesh bench [--real]` / `localmesh compare a.json b.json` | Run reproducible pipeline benchmarks and compare two reports |
| `localmesh bench-models [--models a,b]` | Measure each downloaded model (code tasks with tests, writing and reading speed); stop `serve` first, or use Settings → Models → Measure models |
| `localmesh stats [--hours 24]` | Per-model speed, waits, errors and notices recorded by `serve` |
| `localmesh run "<prompt>" [--real]` | Run one prompt through the specialist pipeline in the terminal |
| `localmesh link` | Print this node's one-tap login link (with its token) |
| `localmesh devices list\|add\|scope\|revoke` | One access token per device ([Access tokens per device](#access-tokens-per-device)) |
| `localmesh launch claude\|codex\|opencode\|pi` | Start a coding agent configured for a node ([below](#start-a-coding-agent-on-localmesh-localmesh-launch)) |
| `localmesh voice list` / `localmesh voice install <voice>...` | Local Piper voices for the voice mode; `install whisper` adds a local Whisper |
| `localmesh gpu-mcp --url URL` | Stdio MCP server for GPU leases ([GPU_GOVERNOR.md](docs/GPU_GOVERNOR.md#mcp)) |
| `localmesh character-loops <id> --url URL` | Render a character's expression clips ([CHARACTERS.md](docs/CHARACTERS.md)) |
| `localmesh rpc-worker` | Lend this machine's GPU to llama.cpp RPC pooling over a wired LAN |

---

## First Run, Language & Settings

- **Guided setup:** in real mode, if the engine or the essential models are missing, LocalMesh opens a 3-step wizard (your hardware → install with progress → first prompt). It preselects only the essentials, groups roles that share a GGUF into one download, checks free disk space, and can reuse models already in Ollama / LM Studio. Downloads are server-side jobs: closing the wizard or reloading never loses progress.
- **Italiano / English:** the UI follows the browser language and can be switched in *Settings → Appearance and preferences*. Model answers, your messages and code are never altered.
- **Appearance and preferences:** language, theme (dark, light or same as system), Casual/Pro, telemetry details, pipeline and router, browser dictation, and Data (export and restore). Everything is remembered, and so are the per-message tools in the composer's **+** menu (Web, Knowledge base, Deep thinking).

## Code agent

**Settings → Code agent**: give a task on a project folder ("add a --verbose flag", "make the failing test
pass"). The agent works on a **copy** of the folder with native tool calls (list, read, write and edit files,
run commands), runs the tests itself and stops when it is done, showing each step live. You review the diff and
press **Apply** to copy the changed files into your folder, or **Discard**. Commands run only in the Linux
bubblewrap sandbox: no network, read-only system, `$HOME` hidden, only the copy writable. A Linux node can use a
stronger model on another node: `serve --agent-model <peer name>` (e.g. a GPU machine in the mesh). Pick a project
under "File the result in" (or press **New code agent run** in a project's Results tab) and the result (summary,
changed files and diff) is kept in that project, also after a restart.

## Embeddings and search by meaning

`POST /v1/embeddings` (OpenAI format; `dimensions` shortens the vectors, `input_type: "query"` marks search
queries) runs **Qwen3 Embedding 0.6B** on the CPU, so it never takes VRAM from the chat models and works
while the GPU is busy with something else. Download it from Settings → Models (role *embedder*). With it, the
knowledge base finds passages by meaning as well as by keyword ("come riavvio il server" finds "restart the
service"); chunks indexed earlier get their vectors with **Prepare the rest** in the Knowledge Base panel
(`POST /api/kb/embed`).

## Speed and health

Every generation is logged in `~/.localmesh/metrics.db` with the model, its speed, how long it waited, any error,
and the **engine build** that served it: the installed llama-server's version, or `build_info` from an external
server's `/props`. **Settings → Models → Speed and health** charts each model's median speed over 24 hours, 7 days or 30
days, with its errors and the latest notices. When a model's median speed on the current engine build is at
least 15% below the build before it, measured over 5 or more generations on each, the card and
`localmesh stats` show an alert. This also catches an update of an external server LocalMesh does not manage.
`GET /api/metrics/dashboard?hours=24` returns the same data.
## Media library and jobs

Every image, video, song and printable part is kept in `~/.localmesh/library` (one folder per item with its files and
prompt), so a 10-minute clip survives a reload, a restart or a chat switch. The oldest items go first beyond
1000 items or 20 GB, except the ones you protect. `GET /api/library` lists them (filter by `kind` = image | video | music | part, or by `session_id`),
`GET /api/library/{id}/files/{name}` serves a file, `DELETE /api/library/{id}` removes one. `GET /api/jobs` lists
everything long-running in one place (images, videos, songs, parts, agent runs, downloads, benchmarks) with its status and who holds the GPU.
At start-up LocalMesh removes agent workspaces untouched for 7 days and stale part folders.

## Logs and diagnosis

LocalMesh writes its log to `~/.localmesh/logs/localmesh.log` (rotated at 5 MB, 5 files kept) and each model
server's own output to `~/.localmesh/logs/engine-<model>.log` for its whole life, with the previous run kept as
`.log.1`: after a crash mid-answer (out of memory, a CUDA error) the reason is there. Set the detail with
`localmesh serve --log-level debug` or `LOCALMESH_LOG_LEVEL`. `GET /api/system` reports the exact build
(`build.label`, e.g. `0.4.0+bb6fa1a`), which is what to quote in a bug report.

## Printable parts (3D printing)

**+ → Create → 3D part** in the web app, or `POST /api/cad/jobs {"prompt": "..."}`. Describe a part ("a wall hook for
a 12 mm rail, two M4 screw holes") and the coder model writes an **OpenSCAD** file. LocalMesh renders it, checks
the mesh (closed solid, size, volume, base at z = 0, fits a 220 × 220 × 250 mm bed) and sends any errors back to
the model to fix. It then shows the model the measured size so the model can confirm it or correct it. You get
a 3D preview you can rotate, **STL**, **3MF** and the editable `.scad` file, with the main dimensions as variables
at the top.

The engine is OpenSCAD's WebAssembly build for Node.js: one 15 MB file, pinned and checked by SHA-256, the same on
Linux and Windows, with no OpenGL needed. It installs on first use, or with `POST /api/cad/install`, and needs Node
on the server. It renders a part in well under a second. Code that reads files from disk (`import`, `include`,
`use`, `surface`) is refused, and every render runs in an empty temporary folder with a time limit.
`{"code": "..."}` without a prompt renders your own OpenSCAD code.

## One referee for the GPU (`--gpu-governor`)

When several services share one GPU (your chat model server, an image worker, video, Ollama), LocalMesh can
decide who holds the card. Every job takes a lease, and a single queue switches the card between the services.
It stops and starts the chat server with your commands, unloads the image model, and starts or closes the video
worker.

- **Work in progress is never interrupted.** A switch waits for the current holder's jobs to end and for the
  service to be idle (llama-server's `/slots`, the image worker's GPU lock).
- **The chat model comes first.** It takes the card back as soon as the other holder is idle. After a switch
  back it keeps the card for 2 minutes while chats keep coming, so images and chats do not ping-pong. A batch of
  images or videos runs in one turn, which lasts up to 5 minutes when chats are waiting.
- **Idle turns end.** After 60 s with nothing to do, the card goes back to the chat model. When images come
  one at a time a few minutes apart, each new turn of the same service doubles that wait (2, 4, then at most
  8 minutes), because handing the card back costs a chat model restart that the next image would wait out.
  A chat still takes the card at once. After 10 quiet minutes the wait is 60 s again.
- **Ollama is kept in check.** Models it left idle in VRAM for 2 minutes are unloaded, and all of them are
  unloaded when the card changes hands. Ollama itself keeps running.
- **Clients see a recognisable 503.** While another job is working, `/v1` answers the 503 `gpu_turn` described
  above. When the holder is idle, the request waits about a minute for the switch and is answered.
- **Apps that called the image worker directly keep working.** LocalMesh serves the worker's own API at
  `/flux/health`, `/flux/generate` and `/flux/unload`, with the same 503 + Retry-After while it prepares a turn.
  Point such an app at `http://<node>:8000/flux` and give it a device token.
- `GET /api/gpu` shows the holder, the queue, the latest switches and what was unloaded from Ollama.

Configuration (the image worker's own turns must be switched off):

```bash
LOCALMESH_GPU_GOVERNOR=1
LOCALMESH_GPU_LLM_STOP_CMD='schtasks /run /tn "\LocalMesh\llm stop"'     # your own commands that stop/start
LOCALMESH_GPU_LLM_START_CMD='schtasks /run /tn "\LocalMesh\llm start"'   # the chat model server
LOCALMESH_GPU_OLLAMA=http://127.0.0.1:11434,http://127.0.0.1:11435
LOCALMESH_GPU_LOCK=C:\path\to\gpu.lock            # the lock file shared with the image worker
LOCALMESH_VIDEO_PYTHON=...\video\venv\Scripts\python.exe   # see Video below
LOCALMESH_VIDEO_MODEL=...\video\Wan2.2-TI2V-5B-Diffusers
localmesh serve --real --external qwen4-35b-a3b=http://127.0.0.1:11450 --image-worker http://<ip>:11436
```

### More chat models in the same slot (e.g. an abliterated variant)

With the governor on, a second llama-server can share the chat model's GPU slot. It is listed in `/v1/models`
and started only when a request names it; the governor waits for the main model to finish, stops it, starts the
alternate one, and gives the card back to the main model after 60 s without requests (longer in bursts).
Requests for the main model while the alternate one is answering get the 503 `gpu_turn` with
`holder: "llm-alt"` and `retry_after_s: 30`.

```bash
LOCALMESH_GPU_ALT="qwen4-abliterated=http://127.0.0.1:11460"   # catalog id = URL it will answer on
LOCALMESH_GPU_ALT_CMD='"C:\path\llama-server.exe" -m C:\path\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf --port 11460 ...'
```

Up to five models can share the slot: add `LOCALMESH_GPU_ALT_2` / `LOCALMESH_GPU_ALT_2_CMD`, `_3`, and so on. Each
has its own governor turn (`llm-alt`, `llm-alt-2`, ...) and log (`engine-gpu-alt.log`, `engine-gpu-alt-2.log`), and
only one of them holds the card at a time. The model setting below ("alt") always means the first one; the others
are reached by naming them in a request. The catalog has `qwen4-cyber` (Qwen4 with refusals reduced on technical
security prompts, Apache-2.0) for this: measured on an RTX 4090 at 128K context it takes 22.1 GB and runs at about
100 tok/s. Its GGUF has no MTP layers, so it runs without speculative decoding.

To make the alternate model the node default (the web app's chats on Auto, and OpenAI, Anthropic, Ollama endpoints, agents, apps), pick it under Settings → Models → Default for this node, or set `LOCALMESH_GPU_ALT_DEFAULT=1`, or `POST /api/gpu/variant {"default": "alt"}` (`"main"` to switch back); `GET /api/gpu` shows it. Requests with images stay on the main model (the alternate one has no vision).

Each chat can also choose its own model in the composer's chip (Auto, the main model or any alternate): it is saved with the chat (`PATCH /api/sessions/{id} {"model_pref": "qwen4-abliterated"}`, `null` for Auto; the choices are `chat_models` in `GET /api/system`) and used for that chat's requests only, through the GPU turn of that model, without changing the node default. If the chosen model is gone or cannot load, the answer comes from Auto and says so.

Catalog entries marked `explicit_only` (such as `qwen4-abliterated`) are never picked for a role or a pipeline
step: agents keep the main model unless they ask for the other by name. Its output goes to
`~/.localmesh/logs/engine-gpu-alt.log`.

### Video

`POST /v1/videos {"prompt": "...", "seconds": "5", "size": "1280x720"}` creates a clip with **Wan 2.2 TI2V-5B**
(Apache 2.0) in LocalMesh's video worker. The job is asynchronous: poll `GET /v1/videos/{id}` for its status and
progress, then download `GET /v1/videos/{id}/content` (MP4). The clip is 720p at 24 fps, in 1280×704 or 704×1280.
`input_reference_base64` starts the clip from an image. `quality` sets the number of steps: `fast` = 20, default
30, `high` = 50.

Measured on an RTX 4090 for a 3-second 720p clip:
- the GPU switch and model load take about 4 minutes;
- 20 steps take about 2 minutes, at 5.7 s per step with a 15.5 GB peak;
- decoding takes 45 s.

Clips last 1 to 5 seconds: at 720p, 8 and 10 seconds ran out of memory on the 24 GB card at the first denoising
step (Wan computes a per-token timestep embedding in float32 that grows with the number of frames). A larger GPU
can raise the ceiling with `LOCALMESH_VIDEO_MAX_SECONDS` (at most 10).

The transformer and the VAE stay on the GPU. The text encoder (11 GB) visits the card only to encode the
prompt, and a CUDA memory cap makes the worker fail cleanly instead of spilling into system RAM.

The worker runs only during its GPU turn. It loads the model, which takes a few minutes, holds the shared GPU
lock, and exits when the turn ends. It runs in its own Python environment with torch, diffusers 0.36 and the
34 GB model. In the web app: **+ → Create → Video**, or **Make a clip** on a photo (photo to clip).

### Music

`POST /api/music {"prompt": "una canzone pop allegra sull'estate al mare"}` makes a song with sung lyrics, or an
instrumental, with **ACE-Step 1.5 XL turbo** (MIT) in LocalMesh's music worker. The chat model turns the request
into what the music model needs: an English style caption, lyrics with `[Verse]`/`[Chorus]` tags in the user's
language, a length and a tempo. A request can also give `caption`, `lyrics`, `instrumental`, `duration` (10-240 s),
`bpm` or `seed` itself. The job is asynchronous: poll `GET /api/music/{id}` (`writing`, `queued`, `in_progress`,
`completed`), then download `GET /api/music/{id}/content` (MP3, or FLAC when the worker cannot write MP3). Songs are
kept in the media library with their lyrics.

Measured on an RTX 4090 (2026-12-08), XL turbo with the 1.7B planner LM:
- the model loads in about 50 s and holds about 16 GB;
- a 60-second song takes 35-40 s and a 15-second jingle about 17 s, most of it the LM planning the song;
- Whisper heard 94% of the Italian lyrics of a test song (the smaller 2B model: 45%, at the same speed).

Setup on the GPU node: a checkout of [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) with `uv sync`
and its checkpoints (`acestep-download`, then `acestep-download --model acestep-v15-xl-turbo --skip-main`; about
30 GB), then

```
LOCALMESH_MUSIC_PYTHON=...\ACE-Step-1.5\.venv\Scripts\python.exe
LOCALMESH_MUSIC_DIR=...\ACE-Step-1.5
LOCALMESH_MUSIC_MODEL=acestep-v15-xl-turbo   # optional; acestep-v15-turbo needs ~11.5 GB
```

The worker runs only during its music turn of the GPU governor, like the video worker. In the web app:
**+ → Create → Music** opens the music studio (lyrics first, two takes A/B).

## Images and voice

LocalMesh can broker two services that run beside it, so apps reach them with LocalMesh's token and OpenAI's
formats:

- **Images**: `serve --image-worker http://<gpu-node>:11436` points at a FLUX worker (`POST /generate`).
  `POST /v1/images/generations` (`prompt`, `size`, `quality`, `seed`, `n` up to 4) returns `b64_json` PNGs.
  The size is scaled to the worker's limits (at most 1280 px per side and 1280×768 in area, in multiples of 16):
  `1024x1024` becomes 976×976 and `1536x1024` becomes 1200×800. When the worker must first take the GPU from the
  chat model, LocalMesh waits and retries, for up to 15 minutes, so the client sees one slow request instead
  of a refusal. In the web app: **+ → Create → Image**.
- **Voice**: `serve --speech-url http://127.0.0.1:8000` points at a [Speaches](https://speaches.ai) server, or
  at another LocalMesh that has one (its device token goes in `LOCALMESH_SPEECH_KEY`).
  `POST /v1/audio/transcriptions` (Whisper) and `POST /v1/audio/speech` (Kokoro) are forwarded. OpenAI model
  and voice names (`whisper-1`, `tts-1`, `alloy`) mean the installed model and the default voice
  (`--speech-voice if_sara` for Italian). With a speech server, the web app's microphone and **Speak**
  buttons use it instead of the browser's own speech services; on Chrome those send the audio to Google.

`GET /api/media` shows whether each service is reachable; `/health` has `media: {images, speech}`.

## Access tokens per device

A server reachable from the network needs an access token (`~/.localmesh/token`, created on first start).
Instead of sharing that one, give each phone, computer or app its own: **Settings → Models → Devices and
access → Create access link**, or `localmesh devices add "Phone"`. The link (or token) is shown once. Revoke a lost
device alone from the same card or with `localmesh devices revoke <id>`; every other device keeps working.
Each device token has a **scope**:

| Scope | For | Can use |
|---|---|---|
| `full` (default) | your phone or laptop | everything except the owner's actions: devices, pairing, peers, app and engine updates |
| `api` | an app such as a game or an agent | only the model APIs (`/v1/*`, `/flux/*`, the Ollama endpoints) and GPU leases (`/api/gpu`, `/api/gpu/leases`) |
| `peer` | another LocalMesh node (created by PIN pairing) | the model APIs, status, diagnostics, delegated Blender runs, and the media jobs it forwards (start, follow, stop and fetch only its own) |

`localmesh devices add "Game" --scope api`, or change an existing one with `localmesh devices scope <id> --scope api`.

## Ollama-compatible API

Apps that only speak Ollama can point at LocalMesh (`http://<node>:8000`) instead of an Ollama server:
`GET /api/tags`, `POST /api/chat` (NDJSON streaming by default, `tools`, `images`, `think`, `options`, `format`),
`POST /api/show` and `GET /api/version`. Requests take the same path as `/v1` (and wait for the GPU governor like
any chat), so a model is never loaded twice on the card. A GPU turn answers the same 503 `gpu_turn` with
`retry_after_s`. Device tokens with the `api` scope may call these endpoints.

With an Ollama server configured (`LOCALMESH_GPU_OLLAMA`, or `LOCALMESH_OLLAMA_URL`), LocalMesh also forwards
Ollama's own models: `/api/tags` lists both, a chat, generate or embed request for an Ollama model reaches Ollama
unchanged after taking the card from the governor (tenant `ollama`: the chat model is stopped first and Ollama's
models are unloaded when the card goes back), and `/api/ps`, `/api/pull`, `/api/delete` and `/api/show` pass
through. An unload request (`keep_alive: 0` without a prompt) needs no GPU turn. `/health` reports `variant`.

## Start a coding agent on LocalMesh: `localmesh launch`

```bash
localmesh launch claude                       # Claude Code (Anthropic Messages API)
localmesh launch codex                        # Codex CLI (Responses API, provider passed with -c, config.toml untouched)
localmesh launch opencode                     # OpenCode (a provider in ~/.localmesh/launch/opencode.json)
localmesh launch pi                           # Pi (a provider in ~/.localmesh/launch/pi, reasoning levels mapped)
localmesh launch claude --url http://gpu-pc:8000 --model qwen4-35b-a3b -- -p "fix the failing test"
```

It checks that the node answers and offers the model, then starts the agent configured for it. The token comes
from `--token`, `LOCALMESH_TOKEN`, or this machine's own token for a local URL; it travels in the environment,
never on the command line. For another machine, give it a device token: `localmesh devices add "Laptop" --scope api`.
`--dry-run` prints the command and environment (token hidden).

## Use with Claude Code, Cline, Cursor, Continue

`/v1/chat/completions` (OpenAI) and `/v1/messages` (Anthropic) run in two modes:

- **Direct mode** (model `localmesh-coder`, any non-`localmesh-auto` name, tools, or multi-turn history): the full conversation, tool definitions and streaming go to one local model through llama-server. Tool calls, `tool_use`/`tool_result` blocks, images and SSE events follow the official formats (tested with the `anthropic` and `openai` SDKs). Errors use the native error envelopes.
- **Pipeline mode** (`localmesh-auto`, a single user message, no tools): the multi-specialist router/hand-off pipeline; `stream: true` streams the final specialist.

Direct-mode details:

- **Model names.** A catalog id (`qwen4-35b-a3b-coder`) or a base id (`qwen4-35b-a3b`, which means its coder entry) runs that model. If the request carries images, it goes to the same model's vision entry when one can run, for example Qwen4 started with `--mmproj`. LocalMesh adds its role system prompt only for the `localmesh-*` aliases, and only when the request has no tools. For any other name, the conversation is sent unchanged.
- **Reasoning.** The model's thinking phase is **off** unless the client asks for it, in any of these ways:
  - `reasoning_effort` (`none`/`off` turn it off; `low`, `medium`, `high` and `xhigh` turn it on and are forwarded);
  - `think: true` (Ollama style);
  - `chat_template_kwargs: {"enable_thinking": true}`.

  The reasoning comes back in `message.reasoning_content`, or in `delta.reasoning_content` when streaming, never in `content`.
- **GPU turns.** Sometimes the external model server is stopped on purpose while another job uses the GPU (`serve --external-pause`). During that time a request for it gets HTTP 503 with a `Retry-After` header and this body:

  ```json
  {"error": {"type": "gpu_turn", "holder": "flux", "model": "qwen4-35b-a3b", "retry_after_s": 420}}
  ```

  `/health` reports who holds the GPU in `turn`: the external model's name, a neighbour's name, or `null`.
  With `serve --chat-priority`, a request that finds a neighbour holding the GPU with its model loaded but
  idle asks it to unload first, waits for the model server to restart and is then answered; a neighbour that
  is rendering is left alone and the 503 above applies.

Two more OpenAI endpoints use the same direct mode:

- **`POST /v1/responses`** (Responses API, for the OpenAI Agents SDK, Codex CLI and `client.responses.create`).
  It accepts typed input items, `instructions`, function tools, `function_call_output`, `text.format` (JSON
  schema) and `reasoning.effort`, and streams typed events (`response.output_text.delta`,
  `response.function_call_arguments.delta`, `response.completed`, and so on). `previous_response_id` continues
  a conversation from the last 200 responses, which are kept in memory only, so after a restart the client must
  send the whole input. Hosted tools such as `web_search` and `file_search` are dropped: only function tools
  exist here. `GET` and `DELETE /v1/responses/{id}` read and remove a stored response.
- **`POST /v1/completions`**: legacy text completion of a raw prompt, without a chat template. Takes one prompt
  per request.

```bash
# Claude Code — set Context Window to Extended in Settings → Models first: agent prompts are ~20K tokens
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_AUTH_TOKEN="<token or any string on loopback>"
export ANTHROPIC_MODEL="localmesh-coder" ANTHROPIC_SMALL_FAST_MODEL="localmesh-coder"
claude
```

Tool calling needs a model whose chat template supports tools (Qwen 3.x coders do) and a llama.cpp build with `--jinja` (LocalMesh passes it automatically).

## Security & Access Tokens

- Binding to `127.0.0.1` (default) needs no token: only this machine can connect.
- Binding to the network (`--host 0.0.0.0`) **always requires an access token**. Pass `--token` / `LOCALMESH_TOKEN`, or LocalMesh generates one in `~/.localmesh/token` (mode `0600`). In a terminal it prints a one-tap login link `http://<host>:8000/?token=…` — open it once per device (the PWA remembers it). As a service (systemd, scheduled task, Docker) it does not print the token into logs: run `localmesh link` for the link (or set `LOCALMESH_SHOW_TOKEN=1`). Access logs never show tokens. `--no-auth` restores the old open behaviour on fully trusted networks.
- **Default deny:** with a token, every route needs it except the app shell (`/`, `/assets/*`, `/manifest.json`, `/sw.js`), `/health` and PIN pairing confirm. That includes `/flux/*`, `/mcp` and `/docs`. Tokens go in a header (`Authorization: Bearer`, `X-LocalMesh-Token` or `x-api-key`); `?token=` works only on the login link.
- The owner's actions (device tokens, pairing, peers, app and engine updates) need the main token or this machine; device tokens cannot do them (see the scopes above).
- Behind a local reverse proxy (`tailscale serve`, nginx) requests are not trusted as "this machine": a server without a token refuses dangerous actions to proxied clients.
- Generated Python (`--allow-code-exec`) and the code agent run inside a `bubblewrap` sandbox on Linux when available: no network, read-only filesystem, every home directory and `/run` (D-Bus, systemd sockets) hidden, and an empty environment (the server's token and keys are not passed on); results report `isolation`.
- **Blender** runs arbitrary Python as your user (no sandbox on Windows and macOS), so it is off unless the node starts with `--allow-blender` (`LOCALMESH_ALLOW_BLENDER=1`). A node without it is skipped by peers looking for Blender.
- Dangerous actions (model deletion, KB indexing, MCP calls, agent runs) are refused for unauthenticated remote callers.
- LAN hostnames like `gpu-pc:8000`, `*.lan`, `*.local`, `*.ts.net` are accepted by the DNS-rebinding guard; add others with `LOCALMESH_ALLOWED_HOSTS=ai.example.org`.
- **Mesh pairing:** on node B open *Settings → Network and devices → Pair PIN* (owner only); on node A enter B's URL + the PIN and click *Add Peer*. B creates a revocable `peer` token for A (listed with B's devices), and A uses it for every delegated call: B's main token never leaves B. The PIN expires after 2 minutes or 5 wrong attempts. Nodes paired before v0.5 still hold the main token: pair again to switch them to a peer token.
- The llama.cpp engine LocalMesh downloads is pinned to a tested build and checked against the SHA-256 GitHub publishes; the previous engine is kept in `~/.localmesh/bin/previous`. `LOCALMESH_ENGINE_TAG=b13019` (or `latest`) picks another build.
- When a client sets no `max_tokens`, a reply may use a quarter of the model's context, at most 32,768 tokens with a 128K+ window (Qwen's recommendation, thinking included) and 16,384 otherwise. `LOCALMESH_MAX_OUTPUT_TOKENS` sets another ceiling; a client that asks for more still gets it within the free context.
- A model server may stay silent for up to 10 minutes (reading a long prompt, or a whole non-streamed reply) before LocalMesh gives up. Slow CPU-only machines can raise it with `LOCALMESH_GEN_TIMEOUT=1800` (seconds).
- The model catalog ships inside the package; override it with `~/.localmesh/models.yaml` or `LOCALMESH_MODELS_YAML`. External MCP servers can be configured in `~/.localmesh/mcp.yaml`.

## Multi-Node Mesh, Always-On Linux (`systemd`), and Docker

### Tailscale / LAN Mesh
```bash
# On GPU node:
localmesh serve --real --speculative --host 0.0.0.0 --port 8000

# On lightweight edge node (Mac / mini-PC / laptop):
localmesh app --real --tier 0 --peer http://<GPU_NODE_TAILSCALE_IP>:8000
```
Open `http://<GPU_NODE_TAILSCALE_IP>:8000` on your phone (iOS Safari / Android Chrome) and tap **Add to Home Screen** to install the Mobile PWA.

**If a peer drops mid-answer** (network loss, sleep, crash), the part already streamed stays on screen and the
next peer, or this node when no other peer is left, continues from where it stopped instead of starting
over. It gets the text so far and is asked to carry on without repeating it, and the step notes which node
took over. A peer that fails before its first token is simply replaced, as before.

### Always-On Service on Linux (`systemd`)
```bash
LOCALMESH_PEER="http://<GPU_NODE_TAILSCALE_IP>:8000" bash scripts/install_systemd.sh
```

### Docker
```bash
git clone https://github.com/AlexLUnder/localmesh.git && cd localmesh
git checkout "$(git describe --tags --abbrev=0)"   # the newest release tag
docker compose up -d --build
```
Data lives in the `localmesh_data` volume. To update: `git fetch --tags`, check out the new tag, and run
`docker compose up -d --build` again.

---

## Development & Testing

```bash
pip install -e ".[dev,data,tray]"
pytest -v
for f in src/localmesh/ui/*.js; do node --check "$f"; done
python scripts/security_check.py --url http://127.0.0.1:8000   # against a running server
python scripts/ui_smoke.py http://127.0.0.1:8000                 # headless UI smoke test (needs playwright)
python scripts/ui_viewports.py http://127.0.0.1:8000 shots/      # Galaxy Z Fold 8 / Fold 8 Ultra layout audit + screenshots
# On a real phone open http://<host>:8000/?debug=viewport to read the actual CSS viewport / DPR
```

## License

Released under the [MIT License](LICENSE).

Bundled third-party code: [Mermaid](https://github.com/mermaid-js/mermaid) 11.4.1 (`src/localmesh/ui/mermaid.min.js`, MIT License) for offline diagram rendering.
