# Measures toward 1.0

How three of the 1.0 thresholds in [PLAN_1.0.md](PLAN_1.0.md) ("How we measure") are measured, and what we got.
The Search and Recovery scripts make a temporary LocalMesh home under `~/.cache/lm-measure`, start their own
server on a loopback port in 18200-18299, and delete everything at the end (`--keep` keeps the home). They never
touch `~/.localmesh`.

## Search: 95% of searches under 300 ms, 10,000 synthetic chats

```
python scripts/measure_search.py            # --chats 10000 --queries 240 --port 18210
```

It saves 10,000 synthetic chats (1 to 6 exchanges each, generic English and Italian words, fixed seed) through
the real store (`SessionStore.save_turn`). The full-text index is kept by the store's own triggers, so it is
built exactly as in use. Then it starts `localmesh serve --mock` and sends 240 queries to
`GET /api/sessions/search`, the endpoint behind the chat search in the web app. The queries cover single words,
two and three words, Italian and English, common, mid and rare terms, a prefix while typing, and no-hit queries.
It prints p50, p95 and p99 and the share under 300 ms. It also checks that no-hit queries return nothing and
that each rare term finds every chat that contains it. The exit code is 1 when the threshold is missed.

**Result on the reference node (Linux, CPU), 2026-12-13:** 10,000 chats, 70,368 messages (sessions.db 31 MB).
240 searches: p50 9.1 ms, p95 31.8 ms, p99 51.8 ms, max 53.6 ms. **100% under 300 ms** (threshold 95%). The
slowest queries are a very common word ("the") and a two-letter prefix ("ri"), which match most chats; rare
terms and no-hit queries answer in about 2 ms. Saving the 10,000 chats one turn at a time took about 8 minutes,
because each turn is its own durable transaction, as in use. The search itself needs no build step.

## Recovery: 20/20 without duplicate jobs or orphan results

```
python scripts/measure_recovery.py          # --cycles 20 --port 18220
```

20 cycles against a real server process in mock mode, taking turns:

- **Disconnect and reload.** An answer is streaming and the client drops the connection after the first words.
  A second client follows the run (`/api/run/status`) to the end. The first client then reloads the chat.
- **Restart during an answer.** The server is stopped (SIGKILL or SIGTERM, in turn) while an answer is
  streaming. After the restart Activity shows the run as interrupted (not retryable: answers are sent again
  from their chat). The chat holds the question and its answer marked as interrupted: empty after SIGKILL,
  with the words written so far after SIGTERM. The client then sends the question again, once: it replaces that
  exchange, leaving one question and one complete answer.
- **Restart during a song.** The server is stopped while a song is being composed. After the restart the client
  resubmits with the same Idempotency-Key, which must not start a second job. The job must be interrupted and
  retryable, and the chat must say so. Retry is pressed from two clients, and the song must be composed once.

After every cycle the script checks, from a second client and from the files on disk:

- one job log row per id and at most one retry per interrupted job;
- no job left queued or running;
- no idempotency key pointing at two jobs;
- no repeated or empty turns in any chat;
- every library item complete and owned by a completed job;
- no `.tmp-` leftovers;
- every completed song present in the library.

Some parts are simulated, and the script says so: the mock model pauses 60 ms per word so that a disconnect
or a restart can land in the middle of an answer, and the song engine is a stand-in (6 s, a few bytes), like the
fakes in `tests/test_job_log.py`. Everything else is the product's own code: routes, job log, chat store,
library and the reconciliation at startup.

**Result on the reference node (Linux, CPU), 2026-12-13: 20/20** (7 disconnect, 7 answer restarts, 6 song
restarts; 13 server restarts; about 80 s in all; server start under 1 s).

One behaviour to know, not counted as a failure: an answer cut by a restart leaves nothing in the chat, the
question included, because a turn is saved whole when the answer ends (#129). Activity lists the run as
interrupted, and the person sends the question again.

Not covered here: a phone going to sleep mid-answer (needs a real device), and real GPU engines (the GPU node
checks in [PROGRESS.md](PROGRESS.md) "For the owner").

## GPU queue: 8 of 10 real times inside the interval shown

```
python scripts/measure_gpu_queue.py --base http://gpu-node:8000 --token-file ~/lm-token --run music --count 10
python scripts/measure_gpu_queue.py --base http://gpu-node:8000 --token-file ~/lm-token --run video --count 10
python scripts/measure_gpu_queue.py --base http://gpu-node:8000 --token-file ~/lm-token --last 10   # score only
python scripts/measure_gpu_queue.py --mock --run music --count 10 --port 18240                     # plumbing only
```

A media job gets an interval ("Usually 2–3 min") only after the node finished 5 comparable jobs (decision D12 in
[DECISIONS.md](DECISIONS.md)); the interval shown is kept with the job. The script reads the node's
`GET /api/jobs/estimates` (the newest finished jobs that were shown an interval, with what each really took in the
interval's own terms) and counts how many real times fell inside, bounds included. With `--run`, it first submits
`--count` short real jobs one at a time (music: a 30 s instrumental, no lyrics to write; video: a 1 s draft clip),
waits for each, deletes every library item it made (also after an error or Ctrl-C, stopping a running job first),
and scores those jobs. On a node that never made that kind of job, the first 5 get no interval and are listed as
not scored: run it again, or with a higher `--count`. The token is read from `--token-file` (or `LOCALMESH_TOKEN`)
and never printed; `--json FILE` also writes the scored jobs. Exit code 0 when the target is met, 1 otherwise, 2 on
a setup error. `--mock` starts its own server on a port in 18200-18299 with stand-in engines (about a second per
job) and a temporary home under `~/.cache/lm-eta`, deleted afterwards: it checks the plumbing, not a real GPU.

**Result on the GPU node (2026-12-14):** music, 15 real 30 s instrumental songs submitted one at a time: the first 5 built the samples, then 9 of 10 real times fell inside the interval shown (target 8/10). The first intervals were wide (30 s-4 min) because one sample included a model load; once five load-free samples were in, the interval was 30-40 s and every song (33-38 s) fell inside. Video not measured yet.

## Thresholds not measured by these scripts

| Measure | Who / where |
|---|---|
| First use (4 of 5 people under 3 minutes) | owner only: observed sessions with people new to the app |
| Voice (latency to the first useful sentence) | owner only: 30 Italian sentences on the Fold ([VOICE_TEST.md](VOICE_TEST.md)) |
| Documents (27/30 with a verifiable excerpt, 10 unanswerable) | needs the GPU node and its real model |
| Integrity | already automated: the regression tests in `pytest -q`, on every change |
