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
