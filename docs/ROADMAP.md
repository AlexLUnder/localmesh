# LocalMesh roadmap

Goal: the best inference environment for local AI on a small group of personal machines.
Status is updated as work lands. Each item names what exists today, so the gap is concrete.

## Phase 0: close what is open

- [x] Nightly test with a real (tiny) model (`.github/workflows/nightly.yml`, `scripts/real_model_smoke.py`):
  engine start, generation, streaming, slot count and structured output.
- [ ] Find the one flaky test (failed once in about 12 local runs, never in CI).
- [ ] Confirm on a real FLUX turn that requests wait for the paused external server (`--external-pause`).

## Phase 1: engine correctness and speed

- [x] **Metrics storage.** Every generation is logged (model, source, tokens, speed, first-token time, queue and
  load time, errors, notices) in `~/.localmesh/metrics.db`. Read with `localmesh stats` or `GET /api/metrics`.
- [x] **Structured output on `/v1`.** `response_format`, `json_schema`, `grammar`, `seed` and sampling options are
  forwarded to the model server; a model's own recommended sampling fills what the client leaves unset.
- [x] **Sampling defaults: measured, not changed.** Tested on Qwen4 (omen) with the generic defaults
  (`repeat_penalty 1.15`, `presence_penalty 0.25`) against none: 30/30 function tasks each, and the same games
  passed and failed in both. No evidence to change them. Not yet measured on the 27B or smaller models.
- [x] **Conversation prompts: measured, no speed work needed.** First-token time over a 5-turn chat on omen
  stays between 0.14 and 0.65 s, so cache reuse would save well under a second. Open question, moved to
  Phase 4: the model sees a summary of earlier answers, not the answers, which limits follow-up quality.
- [x] **Request queue.** The pool reads each model server's slot count (`/props`), runs that many requests at
  once and queues the rest in arrival order, for chat runs and `/v1` calls alike. A waiting chat step shows
  "queued (N ahead)"; `/health` reports `queued_requests`; queue time is in the metrics. LocalMesh's own servers
  use llama-server's automatic slot count. The user's external Qwen4 service runs with `-np 1`, so two devices
  take turns there; raising it is a setting of that service.

Done: turn 5 of a chat starts within 0.7 s (turn 1: 0.14 s), and two devices are served in order with the
position shown. Generating truly in parallel on omen needs more slots on the external Qwen4 service.

## Phase 2: GPU broker

- [ ] One service that knows who holds the GPU, with leases and priorities.
- [ ] External services (Qwen4, FLUX, Ollama) register a health URL and start/stop commands, replacing the
  marker file.
- [ ] A GPU turn that starts mid-reply lets the reply finish or resume on the same model.
- [ ] The UI shows the holder and the queue.

Done when: a FLUX turn during a reply never produces a small-model answer.

Open decision: may the broker start and stop the user's own services?

## Phase 3: auto-benchmark and model management

- [ ] `localmesh bench` runs on the real backend by default and measures speed, code tasks and a long-context
  read; model selection uses the stored results and the `opt_in` flag goes away.
- [ ] Add any Hugging Face GGUF from the UI (today: hand-edited `models.yaml`).
- [ ] Sweep MTP draft size, cache quantisation and context per model.

Done when: on a new machine, one button picks the models and shows the numbers behind the choice.

## Phase 4: agent loop

- [ ] Workspace mode: a project folder, tools to read, write, run and test, iterating until checks pass
  (generalises the web-app test-and-fix loop).
- [ ] Native tool calls instead of text tags capped at 3 calls per step.
- [ ] Step and time limits, each step visible in the UI.

Done when: "add feature X to this repo" yields a diff that passes its tests.

Open decision: sandbox on Windows (Linux has bubblewrap isolation; Windows does not).

## Phase 5: modalities and API surface

- [ ] `/v1/embeddings`, and semantic search in the knowledge base (keyword-only today).
- [ ] Images through the FLUX worker and speech through Speaches, both behind the broker; voice in the PWA.
- [ ] `/v1/completions` and `/v1/responses`.

## Phase 6: reliability

- [ ] Dashboard on the Phase 1 metrics, with an alert when speed drops after an engine update.
- [ ] Mesh failover mid-stream.
- [ ] One token per device with revocation (today: one shared token).
