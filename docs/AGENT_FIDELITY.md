# Agent fidelity suite

`scripts/agent_fidelity.py` checks that a LocalMesh node behaves the way coding agents expect: Claude Code
(Anthropic Messages API), Codex (Responses API) and OpenAI SDK apps. Each check sends the kind of request
those clients send and verifies the part of the answer they rely on. It works against any compatible server,
not only LocalMesh.

```bash
python scripts/agent_fidelity.py --url http://node:8000 --model qwen4-35b-a3b-coder --json results.json
python scripts/agent_fidelity.py --url http://node:8000 --model my-model --only anthropic-tools cache-reuse
```

The token comes from `--token-file`, `LOCALMESH_TOKEN` or `~/.localmesh/token`. A device token of any scope
works, since all of them may call `/v1`. The exit code is 1 when a check fails.

| Check | What the client relies on |
|---|---|
| `anthropic-stream` | event order `message_start` … `message_stop`, the text, real `input_tokens` (Claude Code sizes its context from it) |
| `anthropic-thinking` | with `thinking` on, thinking blocks stream before the text and the answer is right |
| `anthropic-tools` | `tool_use` with valid JSON input and `stop_reason: tool_use`; after the `tool_result` the answer uses it |
| `anthropic-stop` | `stop_sequences`: `stop_reason: stop_sequence` and which sequence fired |
| `openai-no-max` | no `max_tokens` (Codex, SDKs): the answer finishes instead of being cut at 4096 tokens spent on thinking |
| `openai-parallel` | two independent tool calls in one turn |
| `responses-tools` | `/v1/responses`: a `function_call` item with JSON arguments |
| `count-tokens` | `/v1/messages/count_tokens` |
| `cache-reuse` | a long prompt sent twice with a different Claude Code billing line at the top: the second first-token time must be much lower (llama.cpp's prompt cache reused) |

Results depend on the model: one that ignores tools fails the tool checks. Run the suite on the model you
actually use.

## Results

A GPU node (RTX 4090), `qwen4-35b-a3b-coder` through LocalMesh, 2026-12-06: **9/9 passed**.

| Check | Time | Note |
|---|---|---|
| anthropic-stream | 2.0 s | first token 1.55 s, input_tokens 30 |
| anthropic-thinking | 0.8 s | blocks: thinking, text |
| anthropic-tools | 1.9 s | `{"city": "Rome"}`, then the answer uses the tool result |
| anthropic-stop | 0.7 s | |
| openai-no-max | 3.8 s | 102 tokens, finished |
| openai-parallel | 1.1 s | get_time + get_weather |
| responses-tools | 0.9 s | |
| count-tokens | 0.1 s | |
| cache-reuse | 4.0 s | cold 3.05 s → warm 0.46 s with a different billing line |

The last row answers the open question about Claude Code's attribution header. LocalMesh removes the
per-request billing line before the prompt reaches llama.cpp, so the cache is reused: a ~9K-token prompt
answers in under half a second the second time.
