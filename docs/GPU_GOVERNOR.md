# The GPU governor

One graphics card, several programs that want all of it: the chat model, an image model, a video model,
Ollama, and programs LocalMesh does not run (a training job, a benchmark, another app's test). The governor is
the single referee: every job asks it for a **lease**, and it decides who holds the card and when it changes
hands. Code: `src/localmesh/runtime/gpu_governor.py` (no LocalMesh dependencies besides `httpx`).

## Rules

- **Tenants.** Each service is a tenant with four methods: `is_loaded`, `busy`, `release` (free the card,
  blocking) and `prepare` (make the service ready, blocking). Built in: `llm` (the chat server, stopped and
  started by commands), `llm-alt` (a second chat model in the same slot), `flux` (the image worker), `video`,
  `ollama`, and `external` (programs outside LocalMesh, below).
- **Nothing is interrupted.** A switch waits until the holder has no active lease and is idle by itself
  (the chat server's `/slots`, the image worker's lock).
- **The chat model comes first.** It gets the card back as soon as another holder is idle. After a switch
  back it keeps the card for `min_default_s` (120 s) while chats keep coming. A batch of images or videos
  runs in one turn, up to `max_turn_s` (300 s) when chats are waiting.
- **Idle hand-back.** A holder other than the chat model that nobody asks for during `idle_release_s` (60 s)
  hands the card back. If the same holder returns soon after (images a minute apart), that wait doubles each
  time, up to 8 minutes.
- **Ollama** loads models by itself. The governor unloads the ones left idle in VRAM, and all of them when
  the card changes hands.
- **Foreign lock.** While a program that does not use leases holds the shared lock file (`LOCALMESH_GPU_LOCK`),
  nothing is started or stopped: the card is that program's until it lets go. Prefer leases: with a lock
  file the governor can only step aside, not plan.

## Turning it on

`localmesh serve --gpu-governor` (or `LOCALMESH_GPU_GOVERNOR=1`) together with:

| Setting | What it is |
|---|---|
| `--external name=url` | the chat model server (the `llm` tenant) |
| `LOCALMESH_GPU_LLM_STOP_CMD` / `LOCALMESH_GPU_LLM_START_CMD` | commands that stop and start it |
| `--image-worker url` | the image worker (`flux`) |
| `LOCALMESH_VIDEO_PYTHON`, `LOCALMESH_VIDEO_MODEL` | the video model (`video`) |
| `LOCALMESH_GPU_ALT`, `LOCALMESH_GPU_ALT_CMD` | an alternate chat model (`llm-alt`) |
| `LOCALMESH_GPU_OLLAMA` | Ollama URLs, comma-separated |
| `LOCALMESH_GPU_LOCK` | the shared lock file other programs use |

`GET /api/gpu` shows the holder, the switch in progress, active and waiting leases per tenant, the last
switches and the external leases.

## Leases for programs outside LocalMesh

A program that needs the whole card asks for it instead of stopping services by hand:

```bash
# take the card: blocks until LocalMesh has freed it (up to wait_s), returns a lease
curl -s -X POST http://node:8000/api/gpu/leases -H "Authorization: Bearer $TOKEN" \
     -d '{"program": "lora training", "ttl_s": 1800, "wait_s": 600}'
# -> {"lease_id": "9f2c...", "program": "lora training", "held_s": 0, "expires_in_s": 1800}

# keep it while the job runs (before expires_in_s reaches 0)
curl -s -X POST http://node:8000/api/gpu/leases/9f2c.../renew -H "Authorization: Bearer $TOKEN" -d '{"ttl_s": 1800}'

# give it back once your process has freed the VRAM
curl -s -X DELETE http://node:8000/api/gpu/leases/9f2c... -H "Authorization: Bearer $TOKEN"
```

- One external program holds the card at a time. A second one waits, and gets 409 after `wait_s`.
- `ttl_s` defaults to 600 s, max 3600; `wait_s` defaults to 600 s, max 1800. A lease that is neither renewed
  nor released expires, and the chat model comes back after the idle time, so a crashed job cannot keep the
  GPU.
- A running chat, image or video is never cut: the lease starts when it ends. While the lease is held,
  chats wait for the card (the web app shows that the GPU is in use).
- Tokens: the owner token, or a device token with scope `api` (`localmesh devices scope <id> --scope api`).

## MCP

`localmesh gpu-mcp --url http://node:8000` is a stdio MCP server with four tools: `gpu_status`,
`gpu_acquire`, `gpu_renew` and `gpu_release`. It reads the token from `LOCALMESH_TOKEN`, `--token-file`, or
`~/.localmesh/token`. Example for Claude Code:

```bash
claude mcp add localmesh-gpu -- localmesh gpu-mcp --url http://omen:8000 --token-file ~/.localmesh/omen-gpu.token
```

An agent can then take the card before a benchmark or a training run, and give it back at the end.
