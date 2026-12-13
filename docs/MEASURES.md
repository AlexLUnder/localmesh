# Measures toward 1.0

How two of the 1.0 thresholds in [PLAN_1.0.md](PLAN_1.0.md) ("How we measure") are measured, and what we got.
Both scripts make a temporary LocalMesh home under `~/.cache/lm-measure`, start their own server on a loopback
port in 18200-18299, and delete everything at the end (`--keep` keeps the home). They never touch `~/.localmesh`.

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

## Thresholds not measured by these scripts

| Measure | Who / where |
|---|---|
| First use (4 of 5 people under 3 minutes) | owner only: observed sessions with people new to the app |
| Voice (latency to the first useful sentence) | owner only: 30 Italian sentences on the Fold ([VOICE_TEST.md](VOICE_TEST.md)) |
| Documents (27/30 with a verifiable excerpt, 10 unanswerable) | needs the GPU node and its real model |
| GPU queue (8 of 10 times inside the interval shown) | needs the GPU node and real renders |
| Integrity | already automated: the regression tests in `pytest -q`, on every change |
