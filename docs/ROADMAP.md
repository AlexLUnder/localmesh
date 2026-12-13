# LocalMesh roadmap

Goal: the best inference environment for local AI on a small group of personal machines.
Status is updated as work lands. Each item names what exists today, so the gap is concrete.

> Since 2026-12-13 the work follows [PLAN_1.0.md](PLAN_1.0.md) (releases 0.6.2 to 1.0, one GitHub milestone
> each); status in [PROGRESS.md](PROGRESS.md). This file is the history of phases 0-13.

## Phase 0: close what is open

- [x] Nightly test with a real (tiny) model (`.github/workflows/nightly.yml`, `scripts/real_model_smoke.py`):
  engine start, generation, streaming, slot count and structured output.
- [x] **The flaky test** (`test_smoke_test_runs_the_app_presses_play_and_blocks_local_network`, ~1 local run in 15,
  never in CI): not LocalMesh. `moshi-hook serve` on the home-pc sends `GET /` to every new listening port, and
  sometimes hit the test's spy server; the test now counts only its own unique paths (PR #43).
- [x] Agent verified live (2026-12-05): on home-pc with gpu-node's Qwen4 it fixed a failing test and added a
  function with 5 tests in 20 s and 11 steps; the original folder changed only on Apply.
- [x] Confirmed on gpu-node (2026-12-04) with the real turn commands: while the LLM service was stopped the request
  showed "waiting for the GPU", did not fall back to a small model, and resumed on Qwen4 when it came back.

## Phase 1: engine correctness and speed

- [x] **Metrics storage.** Every generation is logged (model, source, tokens, speed, first-token time, queue and
  load time, errors, notices) in `~/.localmesh/metrics.db`. Read with `localmesh stats` or `GET /api/metrics`.
- [x] **Structured output on `/v1`.** `response_format`, `json_schema`, `grammar`, `seed` and sampling options are
  forwarded to the model server; a model's own recommended sampling fills what the client leaves unset.
- [x] **Sampling defaults: measured, not changed.** Tested on Qwen4 (gpu-node) with the generic defaults
  (`repeat_penalty 1.15`, `presence_penalty 0.25`) against none: 30/30 function tasks each, and the same games
  passed and failed in both. No evidence to change them. Not yet measured on the 27B or smaller models.
- [x] **Thinking sampling (2026-12-05).** Claude Code through LocalMesh looped on Qwen4 without closing a task
  that Pi and OpenCode (straight to llama-server) solved. Two causes: Claude Code asks for reasoning with
  `thinking: {"type": "adaptive"}`, which LocalMesh did not recognise (reasoning stayed off), and requests
  without a temperature got LocalMesh's 0.2 plus the model's non-thinking top_p 0.8. Now `adaptive` turns
  reasoning on, and a thinking request gets the model's `sampling_thinking` (Qwen4: 1.0 / top_p 0.95 / top_k 20,
  the same flags as the owner's llama-server). Values the client sends always win.
- [x] **Client fidelity sweep (2026-12-05).** An audit for the same family of bugs found and fixed:
  - Claude Code's context: the stream's final usage now carries the real prompt size, and images count as
    ~800 tokens instead of their base64 text (a screenshot looked like 300K tokens and caused needless compaction);
  - images inside tool results (a screenshot, a PNG the agent read) reached the model as "(empty result)": now
    they follow the tool results as a user image;
  - a missing `max_tokens` (Codex, OpenAI SDKs) meant 4096, which a thinking model spends before answering: now
    the context window's reply budget (16K on gpu-node);
  - context overflow now answers `prompt is too long: …` (Anthropic, Claude Code compacts) and
    `code: context_length_exceeded` (OpenAI, Codex);
  - the model's reasoning streams to Anthropic clients as thinking blocks, and comes back to the model as
    `reasoning_content` between tool calls;
  - several tool calls per turn (`parallel_tool_calls` on unless the client says otherwise, Anthropic's
    `disable_parallel_tool_use` honoured); `/v1/messages` forwards `top_p`, `top_k` and `output_config.effort`;
  - several system/developer messages (Codex) merged into one leading system message;
  - a tool call cut by the token limit is reported as `max_tokens`, not as a finished call;
  - no 0.2 default temperature while any model thinks; LocalMesh's own reasoner uses the thinking sampling;
  - both spellings of llama-server's reasoning field (`reasoning_content`, `reasoning`);
  - `LOCALMESH_GEN_TIMEOUT` for slow machines.
- [x] **The rest of the sweep.** `localmesh-auto` goes to the multi-step pipeline only for a plain one-turn
  question: a system prompt, images, a JSON format, sampling, stop words or a reasoning switch go to one model
  that follows them. Codex's freeform `custom` tools (`apply_patch`, with their grammar in the description) and
  `local_shell` are translated both ways, streaming included; hosted-tool items (web search, ...) in the history
  are skipped instead of failing, and reasoning items return to the model. Anthropic stop sequences are matched
  by LocalMesh, so the reply names the one that fired (llama-server does not say). PDF documents reach the model
  as their text; a block LocalMesh cannot read (a scanned PDF, a file id) is a 400 that names it.
- [x] **Conversation prompts: measured, no speed work needed.** First-token time over a 5-turn chat on gpu-node
  stays between 0.14 and 0.65 s, so cache reuse would save well under a second. Open question, moved to
  Phase 4: the model sees a summary of earlier answers, not the answers, which limits follow-up quality.
- [x] **Request queue.** The pool reads each model server's slot count (`/props`), runs that many requests at
  once and queues the rest in arrival order, for chat runs and `/v1` calls alike. A waiting chat step shows
  "queued (N ahead)"; `/health` reports `queued_requests`; queue time is in the metrics. LocalMesh's own servers
  use llama-server's automatic slot count. The user's external Qwen4 service runs with `-np 1`, so two devices
  take turns there; raising it is a setting of that service.

Done: turn 5 of a chat starts within 0.7 s (turn 1: 0.14 s), and two devices are served in order with the
position shown. Generating truly in parallel on gpu-node needs more slots on the external Qwen4 service.

## Phase 2: sharing the GPU

Finding (2026-12-04): the GPU already has an arbiter. The image worker (FLUX, the owner's game project) waits
for the LLM server to finish its current request, stops it, renders, restarts it, and guarantees each side
a share of the time (`turns.py`: 10 min per side by default). A second controller in LocalMesh that starts
and stops services would fight that one, so it is not built. LocalMesh is a participant, not the arbiter.

- [x] **GPU status.** `serve --gpu-neighbor NAME=HEALTH_URL` (read-only). `/api/system` reports `gpu_status`:
  who holds the card (the external LLM service, or a neighbour during its turn) and for how long. The system
  panel shows it, and a waiting step says who it waits for. The "GPU busy with other apps, using smaller
  models" warning no longer appears when the holder is the service LocalMesh itself uses.
- [x] **A reply in progress is not cut by a turn.** Already guaranteed by the image worker (it polls the LLM
  server's `/slots`).
- [ ] **Turn between two steps of one run.** Between steps the LLM slot is idle, so a turn can start mid-run;
  the run then waits for the turn to end and continues. Since Phase 8 the governor makes this rare (the chat
  model keeps the card 2 minutes while chats keep coming, a switch needs 45 s without chats, and a waiting chat
  ends an idle image turn at once); closing it fully means the game telling LocalMesh that a run is in progress.
- [x] **Chat priority.** `serve --chat-priority`: when a chat waits for the GPU and the image worker holds it
  with its model loaded but idle, LocalMesh asks it to unload (`POST /unload`); the worker restarts the LLM
  server and the chat runs (up to ~2.5 min wait) instead of waiting out the turn. A render in progress is
  never interrupted. Cost: the next image batch reloads FLUX. Chosen by the owner on 2026-12-05.
- [x] **Recognisable turn error on `/v1`.** While the LLM is paused for a turn, `/v1` answers 503
  `type: gpu_turn` with the holder and `Retry-After`; `/health` reports `turn` (PR #33).

## Phase 3: auto-benchmark and model management

- [x] **Model benchmark.** `localmesh bench-models`, or "Measure models" in the UI (queued with normal requests):
  10 code tasks with executable tests run in the sandbox, writing speed, first-token time, reading speed on a
  long prompt with a fact to find, load time. One run per weights file, stored per machine in
  `~/.localmesh/model_bench.json`, shown next to each model (`GET /api/bench`, `bench` in `/api/system`).
  The old `localmesh bench` (pipeline run with keyword checks, mock by default) is unchanged.
- [x] **Results keyed by what they measured (#160).** Each result carries its key: the SHA-256 of the GGUF
  (cached by path + size + mtime in `weights_ids.json`, so a file is hashed once), the engine (llama.cpp build,
  backend, external server), the test version (`TEST_VERSION` in `benchmark/keys.py`) and the node. Only a
  result whose key equals the model's current key picks models; older and pre-#160 results ("unknown version")
  stay in the file and are shown, flagged. `GET /api/bench` adds the key of each result and a `history`.
- [x] **Selection uses the measurements.** Among the downloaded models that fit, the largest is used unless the
  benchmark of this machine shows a smaller one passed at least 2 more code tasks (coder and reasoner only),
  or the largest writes under 3 tok/s and a 3x faster one is about as good (any role). The system panel says
  when and why. The `opt_in` flag stays: it only keeps unproven models out of the download suggestions, which
  a per-machine measurement cannot decide for a model that is not downloaded yet.
- [x] **Add any Hugging Face GGUF from the UI.** "Add a model from Hugging Face" in the system panel: a
  repository name or file link, the list of its GGUF files with size and whether each fits, one or more roles.
  Saved in `~/.localmesh/custom_models.yaml` as opt-in entries (never suggested, used once downloaded); they
  download, run, are measured and selected like bundled models. Public repositories only; split files work.
- [x] **Settings sweep on Qwen4 (gpu-node, 2026-12-05).** Generation speed with the phone app's sampling, thinking
  off, median of 4 replies: MTP draft 2 = 89.5 tok/s (kept), 1 = 93.5 (within noise), 3 = 76, 4 = 69; KV cache
  q8_0 = same speed and 0.6 GB less; 128K context fits (q8_0: 23.4 GB of 24.5) at the same speed. No change made:
  nothing beat the current setting by 5%. 128K with q8_0 is available if longer agent sessions need it.

Done when: on a new machine, one button picks the models and shows the numbers behind the choice.

## Phase 4: agent loop

- [x] **Workspace mode.** System → Project agent, or `POST /api/agent/runs {folder, task}`. The agent works on
  a copy of the folder (`~/.localmesh/workspaces/<id>`) with tools to list, read, write and edit files and to
  run commands; it iterates until it calls `finish`. The result is a diff against the original; **Apply**
  copies the changed files back, **Discard** deletes the copy.
- [x] **Native tool calls** (OpenAI `tools`), no text tags and no per-step cap.
- [x] **Limits and visibility.** Step limit (default 30) and time limit (default 30 min); every step is shown
  live in the panel with its output; Stop cancels.
- [x] **Sandbox decision (2026-12-05, owner).** Commands run only in the Linux bubblewrap sandbox (no network,
  read-only system, `$HOME` hidden, only the copy writable; the project's `.venv`/`node_modules` mounted
  read-only). On home-pc the model is gpu-node's Qwen4 through the mesh (`serve --agent-model gpu-node`); a node
  without the sandbox refuses agent runs.

Done when: "add feature X to this repo" yields a diff that passes its tests.


## Phase 5: modalities and API surface

- [x] **Vision on the external Qwen4** (PR #33): the service runs with its projector (`--mmproj`, kept on the
  CPU: in VRAM it overflowed the card and text speed fell from ~150 to ~55 tok/s); images for
  `qwen4-35b-a3b` go to Qwen4 itself instead of loading the 27B beside it. `/v1` reasoning is off unless the
  client asks (`reasoning_effort`, `think`, `chat_template_kwargs`), and comes back in `reasoning_content`.
- [x] **`/v1/embeddings` and search by meaning.** Qwen3 Embedding 0.6B (multilingual, 640 MB) on its own
  llama-server **on the CPU**: no VRAM, and it keeps working during GPU turns; started on first use, stopped
  after 10 idle minutes. The knowledge base stores a vector per chunk and merges keyword and meaning rankings;
  on a test set (Italian and English documents) it answered 4/4 questions against 1/4 for keywords alone.
  64 chunks embed in about 1 s on the home-pc CPU.
- [x] **Images through the FLUX worker and speech through Speaches.** `/v1/images/generations` waits through
  the GPU turn (the worker's 503 + Retry-After) instead of failing; `/v1/audio/transcriptions` and
  `/v1/audio/speech` go to Speaches (Whisper small and Kokoro, voice `if_sara`, on the home-pc CPU: about
  3 s each way for a sentence). The web app dictates and reads aloud through the server and has a
  "Create image" mode. A node without Speaches (gpu-node) points `--speech-url` at the LocalMesh that has it.
- [x] **`/v1/responses` and `/v1/completions`.** The Responses API (input items, function tools,
  `previous_response_id` from the last 200 responses in memory, typed stream events) is translated to the direct
  chat path; tested with the official `openai` SDK. `/v1/completions` sends a raw prompt to the model.

## Phase 6: reliability

- [x] **Dashboard on the Phase 1 metrics, with an alert when speed drops after an engine update.** Each
  generation records the engine build (llama-server `--version`, or `/props` build_info for an external
  server); System → Speed and health charts median speed per model and flags a model whose median on the
  current build is 15% or more below the previous build (≥5 generations each), also in `localmesh stats`.
- [x] **Mesh failover mid-stream.** A peer whose stream ends without `[DONE]` or a finish reason raises
  `PeerStreamBroken` with the text that arrived; the pipeline tries up to two more peers, then this node,
  asking each to continue that text without repeating it. The user sees one uninterrupted answer and a note
  on which node took over.
- [x] **One token per device, revocable alone.** "Devices and access" in the system panel, `localmesh devices
  add|list|revoke`, or `/api/devices` (owner only: the main token; behind a local proxy such as `tailscale
  serve` the main token is required even from 127.0.0.1). Only a hash of each token is stored
  (`~/.localmesh/devices.json`); the main token keeps working for the owner and mesh peers.

## Phase 7: making things

- [x] **Printable parts.** The coder model writes OpenSCAD, which the WebAssembly engine (pinned, SHA-256)
  renders on the CPU. The mesh is checked (closed solid, size, bed), errors go back to the model to fix, and
  the model confirms the measured size. Output: STL, 3MF, .scad and a rotatable preview in the web app.
- [x] **Video generation.** `/v1/videos` with Wan 2.2 TI2V-5B in LocalMesh's video worker, in governed GPU turns.
- [x] **Music.** `/api/music` with ACE-Step 1.5 XL turbo (MIT) in LocalMesh's music worker, in governed GPU turns:
  the chat model writes caption and lyrics, a 60 s song takes 35-40 s. Chosen over the 2B model after a test on
  gpu-node (2026-12-08): same speed, lyrics far clearer (Whisper heard 94% vs 45% of an Italian song).

## Phase 8: LocalMesh governs the GPU (decided by the owner on 2026-12-05)

- [x] **Governor.** One queue for the chat model, images and video: leases, chat model first, nothing
  interrupted, batches in one turn, idle turns end; idle Ollama models are unloaded. The image worker's own
  turns are switched off. LocalMesh serves the worker's API at `/flux/*`, so the game keeps its code.
- [x] **Switch over on gpu-node (2026-12-05).** `FLUX_TURN_*` is off in `worker.cmd`; LocalMesh runs with the governor
  and video; the owner's game uses LocalMesh (`FLUX_HTTP_URL=…/flux`, heavy LLM = Qwen4 via `/v1`, chosen by
  the owner over the Ollama 27B). Measured switches: chat model to images 10 s, back 58-90 s; to video 100-160 s,
  back 60-80 s.
- [ ] **The game's writing quality on Qwen4.** Judged by the owner while playing; the Ollama 27B is the fallback.
- [x] **Images in bursts.** On gpu-node, images asked a minute apart made the card go back to the chat model after
  each one (idle release), so every next image waited for a ~60 s chat model restart. Now a service that gets
  the card back within 10 minutes of its last turn keeps it twice as long when idle (60 s, 2, 4, up to 8 min);
  a chat still takes the card at once.
- [ ] **Keep video loaded between clips** the same way (about 4 of a clip's 9.5 minutes are the switch and the
  model load), if clips are made in series.


- [x] **A second chat model in the same GPU slot (2026-12-05).** `LOCALMESH_GPU_ALT` / `LOCALMESH_GPU_ALT_CMD`:
  the governor swaps in an alternate llama-server (the abliterated Qwen4, measured equal to the original on
  code and tools) when a request names it and hands the card back when idle; `explicit_only` catalog entries
  are never picked for roles.
- [x] Ollama-compatible API (`/api/tags`, `/api/chat`, `/api/show`, `/api/version`) on the direct path: Ollama-only apps go through the governor instead of loading a second model copy.
- [x] A switch to make the alternate model answer every API request for the main one (`LOCALMESH_GPU_ALT_DEFAULT`, `POST /api/gpu/variant`); the web app's multi-step chat keeps the main model.

## Phase 9: security hardening (plan A, started 2026-12-05 after the status review)

- [x] **Default deny.** With a token, every route needs it except the app shell, `/health` and PIN pairing
  confirm. `/flux/*` had no authentication at all (any LAN client could render, unload FLUX and force a GPU turn);
  `/docs` and `/openapi.json` were open too. `?token=` no longer works on API routes (it lands in access logs).
- [x] **Device token scopes.** `full` (phones, laptops), `api` (`/v1`, `/flux` only, for apps such as the game),
  `peer` (what another node calls). `localmesh devices add/scope … --scope`.
- [x] **Owner-only actions.** Device tokens, pairing start/join, peers, RPC workers, app and engine updates need
  the main token or this machine. A device token could start a pairing and receive the main token.
- [x] **Peer tokens.** PIN pairing hands the joining node a revocable `peer` device token, never the main token.
- [x] **Sandbox.** bubblewrap now clears the environment (the server's token leaked into agent commands), hides
  `/run` (the session D-Bus allowed `systemd-run --user` outside the sandbox) and every home directory.
- [x] **Blender behind `--allow-blender`.** It is arbitrary Python with no sandbox on Windows/macOS.
- [x] **Proxy-aware trust.** Behind `tailscale serve`/nginx, proxied requests are not "this machine".
- [x] **Tokens out of logs.** Services do not print the token (`localmesh link` shows the login link); the access
  log redacts `token=`.
- [ ] Move the existing gpu-node ↔ home-pc pairing and the game to scoped tokens (owner's decision).

## Phase 10: reliability and release (plan B)

- [x] Logging (`--log-level`, rotating `~/.localmesh/logs/`, per-model engine logs that outlive the load; the
  swallowed exceptions in the API now log). The build (`version+commit`) is in `/api/system`.
- [x] Media library (`~/.localmesh/library`, bounded to 1000 items / 20 GB): images, videos and parts persist
  with their prompt and chat; `/api/library`, and `/api/jobs` lists every long-running job in one place. Agent
  history bounded to 50 runs, memory sessions LRU (200), evicted CAD folders deleted, startup sweep of old agent
  workspaces and part folders. Videos survive a restart (`/v1/videos/{id}` falls back to the library).
- [x] Library items in restored chats go back where they were made among the messages (they were all appended at the bottom); one Stop across job kinds (2026-12-06): `POST /api/jobs/{kind}/{id}/cancel` for images (no more waiting for the turn; those already made stay), videos (also mid-render: the worker leaves the denoising loop at the next step), parts, agent runs and answers being written, which Activity now lists from any device.
- [x] Fix the stuck `active_jobs` counter when a streamed run fails before its worker starts.
- [x] `/health` never blocks: pool stats answer from the last snapshot during a model load, telemetry is cached
  for 2 s (no nvidia-smi per call), the swap log is bounded.
- [x] Desktop bundles: include `localmesh/data` (the catalog) and smoke-test the bundle before publishing.
- [x] Pinned llama.cpp engine (`b12969`, tested on gpu-node; `LOCALMESH_ENGINE_TAG` overrides, `latest` allowed),
  archives checked against GitHub's SHA-256 digests, previous engine kept in `bin/previous` and restored on a
  failed unpack.
- [x] App updates follow release tags instead of `main` (2026-12-06): the default `stable` channel fast-forwards to the newest `vX.Y.Z` tag; a build already past it stays put; `LOCALMESH_UPDATE_CHANNEL=main` (or `localmesh update --channel main`) follows every commit.
- [x] CI: ruff (pyflakes + bugbear), Windows/macOS and Python 3.11–3.13 matrix; tag builds run the tests.
- [x] A type check on the protocol modules (2026-12-06): mypy in CI (`[tool.mypy]` in pyproject) on compat, responses_api, ollama_api, pool, the GPU governor, gpu-mcp and the updater. It found 9 spots where a value could be None without a check (none reachable in practice) and untyped hooks (the governor gate is now a Protocol).
- [x] Windows and macOS CI failures fixed (2026-12-05). Two were real bugs: printable parts never rendered on
  Windows (the OpenSCAD WASM build's raw filesystem crashed on drive-letter paths, even for `--version`; a
  small shim presents the work dir as a POSIX path), and every matplotlib chart rebuilt the font cache (over the
  12 s limit on a cold macOS; now warmed once in `~/.localmesh/cache/matplotlib`). The rest were tests tied to
  the runner (RAM-dependent budgets, `/` in paths, the Windows socket-abort error).

## Phase 11: UI quick wins (plan C)

- [x] Italian everywhere: hero and agent intro as whole sentences, ~40 Control Center/diagnostics strings and
  patterns, code-block Copy, thought-process label and the Mermaid/3D viewer controls.
- [x] CI check for leftovers (2026-12-06): `scripts/i18n_check.mjs` collects the fixed strings the UI shows (index.html text and attributes, `t()`/`showToast()`/`textContent`/`title` literals and markup built in the JS modules) and fails when the Italian dictionary has no entry; it found 21 leftovers, now translated, plus the new update messages with release names. The English text stays the key (gettext style): ids would mean rewriting ~900 strings with no visible change.
- [x] The last chat comes back on reload (and its images, videos and parts from the library); the back button
  closes settings, canvas and chat list; restored messages have the same actions as live ones.
- [x] Image/video/part modes one-shot and mutually exclusive; Stop for printable parts; no canvas auto-open
  on phones while streaming; mobile "Sistema" opens Models.
- [x] Stop for the benchmark; a QR code of a new device's access link (vendored qrcode-generator 1.4.4).
- [x] Light-theme contrast, message actions at full opacity (and 36 px on touch), safe areas, status bar
  colour per theme, "new version, reload" banner.

## Phase 12: UI refresh (plan D)

- [x] Activity and Library (2026-12-05): a panel over the chat, from the sidebar and the phone's bottom nav
  (Chat · Activity · Library · System). Activity lists images, videos, parts and agent runs with progress,
  Stop, "open chat" and who holds the GPU, refreshed every 3 s while open, with a badge of running jobs.
  Library is a gallery of the media library with kind filters, thumbnails, a lightbox, download, delete and
  "open chat". The back button closes it.
- [x] Proper markdown and code highlighting (2026-12-05): vendored, pinned marked 12.0.2 + DOMPurify 3.1.6 +
  highlight.js 11.9.0 (no CDN); links open in a new tab, remote images are dropped, the old renderer stays
  as a fallback.
- [x] **Settings as pages.** The Control Center is now "Settings": a fixed-size page (no jumping between tabs)
  with a left nav on desktop (Models, This computer, Network and devices, Appearance and preferences, then
  Tools: project agent, knowledge base, connect apps and IDEs) and one scrolling tab row, full screen, on phones.
- [x] Tokens and base components (2026-12-06): one scale for text sizes (`--fs-2xs`…`--fs-base`) and corners (`--r-xs`…`--r-pill`) used across styles.css and inline styles; shared pieces (`.hint`, `.row`, `.row-between`, `.box`, `.mono-box`, `.section-sep`); `scripts/ui_tokens_check.py` in CI (also caught two undefined colours, `--surface-1` and `--danger`, and hard-coded greens that ignored the light theme).
- [x] Full answers in the conversation memory (2026-12-06): the most recent turns reach the model as they were written (up to 16K characters each, images stripped), older ones become their summary once the full texts no longer fit the memory budget; an edit follow-up does not carry the code twice. Closes the open question "the model sees a summary of earlier answers".
- [x] Chat memory follows the model (2026-12-06): with a long-context external model the conversation memory scales with its window (~37% for history, ~9% for files; Qwen4 at 128K: ~48K tokens of chat instead of 3.5K, raised from 16K on 2026-12-06 at the owner's request; measured on gpu-node: an 87K-token conversation is read in 20 s on a cold prompt cache, 0.8 s once cached), and a small node in front of a stronger mesh peer adopts the peer's memory budget (`/health` advertises it) instead of its own ~1.6K tokens. The context meter shows it.
- [x] Command palette (2026-12-06): Ctrl+K / Cmd+K or the search button in the top bar; new chat, Activity, Library, Canvas, every settings section and the recent chats, with accent-insensitive search, arrows/Enter/Esc and the back button; full width on the Fold cover, centred on the opened Fold and desktop (`ui/palette.js`, it drives existing buttons and holds no state).

## Phase 13: differentiators (plan E) and refactor (plan F)

- [x] `localmesh launch claude|codex|opencode|pi` (2026-12-05): checks the node and model, configures and starts the agent; verified live against gpu-node with Claude Code (wrote and ran a file), Codex and Pi.
- [x] Claude Code's per-request billing header no longer breaks llama.cpp's prompt cache (22.7K-token turn: 4.4-5 s -> 0.8-1.4 s).
- [x] The GPU governor as a documented standalone component with an MCP interface (2026-12-06): `docs/GPU_GOVERNOR.md`; leases for programs outside LocalMesh (`/api/gpu/leases`: acquire blocks until the card is free, renew, release, expiry so a crashed job cannot keep the GPU; one program at a time; scope `api`); `localmesh gpu-mcp` exposes gpu_status / gpu_acquire / gpu_renew / gpu_release.
- [x] Public agent-fidelity suite (2026-12-06): `scripts/agent_fidelity.py`, documented in `docs/AGENT_FIDELITY.md`, with 9 checks (Anthropic streaming, usage, thinking, tool round trip, stop sequences; OpenAI with no max_tokens and parallel tools; Responses function calls; count_tokens; prompt-cache reuse with Claude Code's billing line). Result on gpu-node's Qwen4: 9/9. The attribution header does not break llama.cpp's cache (cold 3.05 s, warm 0.46 s).
- [x] Media refresh by licence (2026-12-06, `docs/MEDIA_MODELS.md`): images already run FLUX.2 [klein] 4B (Apache 2.0); video stays on Wan 2.2 TI2V-5B (Apache 2.0, image-to-video fixed); LTX-2.x needs 32 GB+ and its community licence adds duties, so not on a 24 GB card. Optional: a side-by-side test of Z-Image Turbo (Apache 2.0, 6B) against klein before adopting a second image model.
- [x] Split `create_app` into routers (2026-12-06): `routes_ollama`, `routes_tools`, `routes_mesh`, `routes_openai`, `routes_media` (api.py 4,490 -> ~2,950 lines); `ui/app.js` 3,816 -> ~2,950 lines (`settings-panels.js`, `media-jobs.js`, `dictation.js`, `palette.js`).
- [x] `ui/app.js` state (2026-12-06): the twelve top-level variables shared by chat, sessions, attachments and the answer being written (open chat, attachments, transcript, abort handle, system snapshot...) live in one module, `ui/state.js`; app.js reads and writes `state.x` (moved with a scope-aware AST rewrite, 122 places, locals of the same name untouched), so the next pieces can leave app.js and import the state instead of receiving getters.
- [ ] **0. Claudia live through LocalMesh.** It calls Qwen4 directly on gpu-node (port 11450), so it bypasses the queue
  and the GPU governor ("Claudia is resting" during an image or video turn). Point it at gpu-node's `/v1` with an
  `api` device token. A change in that project, not here.
- [x] **1. Voice mode v1 (2026-12-06).** `POST /api/voice/turn` streams a spoken answer as NDJSON: the transcript,
  then each sentence as text and WAV as soon as the model has written it; the turn is an ordinary chat turn
  (same session, memory, mesh, GPU queue; the "answer for speech" guidance is not saved). Push-to-talk panel in
  the web app (the + menu or the palette: hold, or tap to start and tap to send; pressing while it speaks
  interrupts), subtitles, the turn shown in the chat afterwards. Local voices with Piper in their own
  environment (`localmesh voice install it_IT-paola-medium`, GPL, a separate process): 0.07 s per sentence on
  home-pc once loaded. `/v1/audio/speech` answers with a Piper voice when the caller names one or a language
  (so read-aloud and other nodes get it too). "Let me think" is said only when the model has not started after
  1.2 s. Measured on home-pc with gpu-node's Qwen4: transcription 0.9 s, first spoken sentence 2.3-2.9 s after
  the end of the question (stage 3 is about the first part).
- [x] **2. Timing data for a face (2026-12-06).** `face=1` on `/api/voice/turn`: the model tags its tone before a
  sentence (`[happy]`, `[surprised]`, `[sad]`, `[thinking]`, `[angry]`, `[neutral]`; the tags are not spoken nor
  saved) and each sentence carries `emotion` plus `visemes` (the 15 Oculus mouth shapes with start and duration
  in ms, `runtime/visemes.py`). Times are exact when the Piper voice exports phoneme alignments; Paola and Cori
  do not, so they are estimated from the phonemes over the voiced part of the audio (`timing_source`). Checked
  live with Qwen4: "Ho appena vinto una gara!" -> happy; one sad question came back neutral (the model's choice).
- [x] **3. Listening without a button (2026-12-06).** "Hands-free" switch in the voice panel: the microphone stays
  open, an energy VAD on 20 ms frames (adaptive noise floor, 300 ms pre-roll) streams 16 kHz PCM in ~200 ms
  chunks (`/api/voice/live`, `/audio`, `/pause`, `/end`; plain HTTP, no new dependency). At a 260 ms pause the
  server transcribes what was said and starts the answer, held; the end (700 ms of silence) releases it, more
  speech drops it (and takes back a turn already saved). Talking over the answer stops it (a higher threshold
  while it speaks). Measured on home-pc: first sentence 1.7-1.9 s after the pause; transcription (faster-whisper
  small on the CPU, ~1 s) is now most of it. Still to judge on a real phone: echo and background noise.
- [x] **4. Characters (2026-12-06).** `~/.localmesh/characters/<id>/` with `character.json`, a persona, voices per
  language and an optional face module the folder ships (`createFace(canvas, baseUrl)`; format in
  `docs/CHARACTERS.md`). The voice panel lists them as chips; a character talks in its own conversation with its
  persona (never saved) and voice; its face gets each sentence's emotion and visemes. Face files are served under a
  random per-start key. First character, on home-pc only: Claudia, with her animated photo and MuseTalk mouth
  atlas built from the owner's character project (nothing of hers in this repository). The voice guidance is in the
  conversation's language (an English one pulled Qwen4 into English; 8/8 expressions right, 0/8 English after).
- [x] **4b. Hearing right (2026-12-06).** Whisper small on home-pc's Speaches misheard Italian often enough that
  Claudia answered sentences nobody said ("com'è sta' a", "un posto ancora"). `localmesh voice install whisper`
  puts Whisper large-v3-turbo (faster-whisper, int8, all physical cores) in its own environment under
  `~/.localmesh/whisper`; the node then transcribes itself, for the voice mode, dictation and
  `/v1/audio/transcriptions` (listed first in `/v1/models`, so gpu-node, which uses home-pc as its speech server,
  gets it too). About 2.2 s per utterance on home-pc's CPU (Whisper small: 1.0 s, often wrong); with
  hands-free most of it runs during the pause. The character's name goes to Whisper as a sentence ("Conversazione
  con Claudia."; a bare name made it drop the words before it). The voice guidance now says to ask again when a
  sentence makes no sense instead of guessing.
- [ ] **5. A face made of real video.** Short loops (listening, thinking, smiling, nodding) rendered ahead of time
  from the character's reference photo with the video model on gpu-node, under a GPU lease; the browser alternates
  them and overlays the mouth, tracked frame by frame. No GPU cost while talking.
- [ ] **6. Owner's decisions.** A blind listening test of three or four Italian voices; the GPU memory budget on
  gpu-node (a smaller Qwen4 window or a second 12-16 GB card) if a natural voice or faster transcription needs the card.
