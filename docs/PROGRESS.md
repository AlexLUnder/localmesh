# Progress toward 1.0

Read this first when resuming work in a new conversation. Plan: [PLAN_1.0.md](PLAN_1.0.md). Decisions:
[DECISIONS.md](DECISIONS.md). Each release is a GitHub milestone; each change an issue closed by its PR.

## How to work

1. Pick the next open issue of the current milestone.
2. Branch, write the regression test first when there is a bug, fix, run `pytest -q`, `ruff check`, `mypy src`
   and the UI checks (`tests/ui`), open a small PR that says `Closes #N`.
3. Merge when CI is green. Deploy only when the GPU node is idle (no running chat, image, video or song), then
   verify on the live nodes.
4. Update the table below in the same PR or right after.

Since 2026-12-13 the owner has delegated every decision, the 0.7.0 design included (D7). What really needs the
owner goes under "For the owner" below, and work moves to the next issue.

## Released: 0.6.2 (milestone 1)

| Issue | Change | Status |
|---|---|---|
| #127 | Agent Apply writes only the reviewed diff | done (PR #162) |
| #128 | Regenerate keeps the old answer until the new one is saved | done (PR #165) |
| #129 | Atomic turn save, failed save visible | done (PR #165) |
| #130 | Reading a chat does not change the live session | done (PR #165) |
| #131 | Media-only chats exist; Open chat handles missing chats | done (PR #166) |
| #132 | Knowledge base: stable source identity and removal | done (PR #163) |
| #133 | Two devices, one chat: request id, one generating turn | done (PR #165) |
| #134 | Visible destinations, no silent external fallback | done (PR #164) |
| #135 | No silent failures (song fallback, search errors, Stop, eviction, document coverage) | done (PR #164) |
| #136 | Release 0.6.2: backups, versions, notes, tag | done (this release) |

## Released: 0.7.0 (milestone 2)

| Issue | Change | Status |
|---|---|---|
| #137 | Mockups and decision (D7, [design/0.7.0.md](design/0.7.0.md)) | done (PR #168) |
| #138 | Full-text search over all chats, paginated list | done (PR #169) |
| #139 | Rename, pin, archive | done (PR #169) |
| #140 | Library: pagination, thumbnails, media on demand, protect, space used | done (PR #170) |
| #141 | Composer: grouped + menu, removable chips, per-chat drafts, resend | done (PR #172) |
| #142 | Adaptive home, top bar, first run | done (PR #173) |
| #143 | Fold opened and desktop-with-Canvas layouts, accessibility pass | done (PR #173) |
| #144 | Site and installer refresh; Settings switch to revoke browser dictation | done (PR #171) |

## Released: 0.8.0 (milestone 3), long jobs that survive restarts

| Issue | Change | Status |
|---|---|---|
| #145 | Persistent job log reconciled after restart, Interrupted - Retry | done (PR #176) |
| #146 | Idempotent resubmit and Stop requested/confirmed/failed | done (PR #177) |
| #147 | Job phases timed separately, estimates only when measured | done (PR #175) |

## Released: 0.9.0 (milestone 4), one mesh

| Issue | Change | Status |
|---|---|---|
| #148 | Node capability catalogue (functions, limits, readiness, protocol version) | done (PR #180) |
| #149 | Per-chat model preference separate from the node default; Auto always available | done (PR #179) |
| #150 | Route preview before sending; offline forced node handled | done (PR #180) |
| #151 | Forward media jobs to an allowed GPU node, result findable from the entry node | done (PR #181) |

## Released: 0.10.0 (milestone 5), projects

| Issue | Change | Status |
|---|---|---|
| #152 | Projects: instructions, chats, attachments, sources, media, agent results, personal memory | done (PRs #184-#186, #188, #189, #195) |
| #153 | Cited sources with openable excerpts; Context used panel | done (#188, #192, #194) |
| #154 | Export archive with manifest and hashes; restore tested on a second install | done (#193, #196) |

Follow-ups, not blocking: export writes the archive in one pass in memory and could stream; a one-time download
ticket would avoid the token in the browser's download request; the uploads-folder key is lossy (`x.y` and `x_y`
share a folder), which restore now works around, and a root fix needs a migration; citations could index
`(source, chunk_index)` and refine focus at the edges; a restored chat could show where it came from; the
`[[remember: ...]]` marker is visible while the answer streams; a no-hit question on a tiny source can still
report "ok" because common words match.

## Released: 0.11.0 (milestone 6), media and voice

| Issue | Change | Status |
|---|---|---|
| #155 | Photo to clip with aspect and crop, draft and final, stored settings | done (PR #201) |
| #156 | Lyrics before composing, A/B takes, Keep, Again, Another style | done (PR #203) |
| #157 | Live voice: numbered chunks, retries, timings, phone test guide | done (PR #202) |
| #197 | Lend the GPU to other apps from the UI | done (PR #200) |

Verified on the GPU node with real engines: two ACE-Step takes in one group with different seeds, Keep removed
only the other take; a 9:16 draft clip from a photo (544x960); all test items deleted. Follow-ups, not blocking:
POST `/api/voice/stats` accepts any signed-in user (admin-only would be stricter); a retried chunk can be counted
twice in the stats; a forwarded clip does not yet carry the crop to the peer's library item.

## Released: 1.0.0 (milestone 7)

| Issue | Change | Status |
|---|---|---|
| #158 | Clean installs on Windows, Linux, macOS (CI on every PR); one update channel, GitHub releases (D10) | done (PR #204) |
| #159 | api.py and app.js split into modules behind contract tests | done (PR #207) |
| #160 | Benchmark results keyed by weights, engine, test version and node (D11) | done (PR #205) |
| - | Docs and site match the product; no machine or project names in the repository | done (PR #211) |
| - | A question is kept when a restart, Stop or error cuts its answer (zero lost turns) | done (PR #212) |
| - | Time estimates for GPU jobs, learned per node (D12) | done (PR #213) |

Measures ([MEASURES.md](MEASURES.md), [MEASURES_DOCUMENTS.md](MEASURES_DOCUMENTS.md)):

| Measure | Threshold | Result |
|---|---|---|
| Integrity | zero foreign overwrites and lost turns in the regression cases | met: the regression suite on every change; a cut answer now keeps its question (#212) |
| Recovery | 20/20 without duplicate jobs or orphan results | met: 20/20 (`scripts/measure_recovery.py`, mock engines) |
| Search | 95% under 300 ms, 10,000 chats | met: 100% under 300 ms, p95 32 ms on the reference node (Linux, CPU) |
| Documents | 27/30 with a verifiable excerpt, 10 unanswerable | met: 29/30 and 10/10 on the GPU node with Qwen4 |
| GPU queue | 8 of 10 real times inside the interval shown | met: 9/10 on the GPU node, 15 real 30 s songs (the first 5 build the samples; the first intervals were wide, 30 s-4 min, because one sample included a model load; the last five were 30-40 s, all inside) |
| First use | 4 of 5 people under 3 minutes | for the owner (observed sessions) |
| Voice | median and p95 to the first useful sentence | for the owner (30 Italian sentences on the Fold, [VOICE_TEST.md](VOICE_TEST.md)) |

Follow-ups, not blocking: a two-document question whose answer is in a CSV missed retrieval (Documents a29); a
model changed during a new chat's first run can be overwritten when that run saves; after a live server error the
page keeps the unanswered question in its on-device context; the GPU turn is not strictly first come, first served
(D12); voice stats accept any signed-in user.

## For the owner

Things only the owner can do; work does not wait for them.

- Try 0.7.0 on the real phone (Fold closed and opened): chat list, search, ⋯ menu, library, composer.
- Judge voice and music quality after any change to those engines.
- 0.8.0 on real media: start a video or a song, restart the GPU node mid-render, check "Interrupted · Retry" and
  that Retry renders once; press Stop on a running video and check it ends as "stopped" (the restart path was
  verified on the GPU node with a 3D part job).
- 0.9.0 on the phone: Settings → Network and devices (forwarding selects) and the route line "On gpu-node"
  with a real peer, Fold closed and opened; the per-chat model chip.
- 0.9.0 media forwarding with real renders: image, video and song from the entry node to the GPU node. Verified
  end to end with a 3D part (made on the GPU node, copied into the entry library); the image test could not run
  because the GPU node's image worker (a service of another project) was not running, and it was left alone.
- The GPU node lost one character chat (50 messages, last used 2026-12-10) between 09:07 and 10:30 on
  2026-12-13, before the 0.10.0 deploy; the only delete path is the chat's Delete with confirmation (or a direct
  API call with a token). If it was not deleted on purpose it is in the GPU node's backup
  `backups/pre-0.9.0c-*/sessions.db`; nothing was restored automatically.
- Fold touch pass (PR #190) on the real phone: the "Auto" chip menu with the keyboard open (Model is now first,
  the list fits above the composer), the + menu, a chat's ⋯ menu, Fold closed and opened; check Samsung Internet
  and One UI zoom with `?debug=viewport`. Decide whether one of the two "Auto" entries (Model / Mode) should be
  renamed.
- Projects on the phone: the project home tabs (Chat, Media, Results, Sources), "Add to project" in the Library
  viewer, "Make a variant" from a chat's ⋯ menu.
- 0.10.0 on the phone: the citation chips [1] and the excerpt sheet, the "Context used" panel, Settings → Memory
  (turn it on, accept or decline a proposal, delete), Export and Restore in Settings → Data and from a project's
  menu, Fold closed and opened.
- Clean installs on a real macOS and Windows machine from the one-liners (1.0 criterion).
- Usability sessions with people who have never seen the app (1.0 criterion).
- 0.11.0 on the phone, Fold closed and opened: the voice test in `docs/VOICE_TEST.md`; the music studio (lyrics,
  A/B, Keep) and a judgement of the two takes; the photo-to-clip sheet and crop; Settings → GPU → Lend and Resume.

## Later releases

Nothing planned after 1.0.0 yet; post-1.0 ideas are GitHub issues (for example #199, image to 3D).

## Log

- 2026-12-13: plan approved; plan, decisions and this file added; labels, 7 milestones and 34 issues created.
- 2026-12-13: 0.6.2 fixes landed (#162-#166). An independent review of the five PRs found a blocker where
  Regenerate could delete a media result arriving after the last answer; fixed before merge (Regenerate only
  replaces the plain exchange it was pressed on, 409 otherwise). Verified backups of both nodes' databases
  (`~/.localmesh/backups/pre-0.6.2-*`, integrity and row counts checked, restored on the new code).
- 2026-12-13: 0.7.0 interface landed (#168-#173). Independent reviews of the chat search, library, composer and
  shell PRs found no blockers; their findings (search dominated by one chat, migration race, unprotect deleting at
  once, rotation races, drafts of deleted chats, double Resend, focus/Esc traps) were fixed before merge. Verified
  backups before the sessions.db migration (`~/.localmesh/backups/pre-0.7.0a-*`).
- 2026-12-13: 0.7.0 released (versions, README highlights, site); the setup wizard no longer claims that
  nothing is sent to the cloud (models are downloaded once).
- 2026-12-13: 0.8.0 landed (#175-#177): job log, idempotent resubmit, Stop states, timed phases. Independent
  reviews (no blockers) found a governor stall on a locked jobs.db, liveness fooled by clock steps, Retry
  duplicating chat messages, keys poisoned by failures and stale Stop timers; all fixed before merge. Verified on
  the GPU node: a part job cut by a restart came back as interrupted and Retry ran once.
- 2026-12-13: 0.9.0 landed (#179-#181): node catalogue and route preview, per-chat model, media forwarding (D8).
  Independent reviews found two GPU deadlocks in the per-chat model (an image with an alternate model, a drain
  after the turn limit), a cool-down blaming the wrong model, double switches for API images, and in forwarding a
  job stuck after a restart during Retry copy, peer calls under the global key lock and a peer-token scope that
  was too wide; all fixed before merge. Verified on both nodes: a chat on the alternate model answered and the
  GPU went back to the main model; a part forwarded from the entry node to the GPU node came back into the entry
  library (test items deleted, forwarding left off). Verified backups `pre-0.9.0a/b/c-*` on both nodes.

- 2026-12-13: 0.10.0 design (D9, PR #183) and the first three steps of #152 landed: schema v2 and the project
  store (#184), the projects UI (#186), project instructions in the prompt with a `message_context` row (#185).
  Reviews found a move/delete race, and a silent double `project_id` between #185 and #186 that would have lost
  every first turn of a project chat; fixed before merge. Verified on the entry node: a project's instructions
  reached the model and were recorded with the answer (test project deleted). Backups `pre-0.10.0a/b-*`.

- 2026-12-13: #152 steps 4-5 and a Fold touch pass landed: project sources with scoped search and source states
  (#188; folders inside the data folder and links into it are refused), project items, variants, "Add to project"
  and the Code agent filed in projects (#189; a Discard after Apply no longer rewrites the filed result, a variant
  cut keeps files its turns mention), and the Fold pass (#190: menus fit between the top bar and the composer with
  the keyboard open, Model first in the chip menu, nav hidden while typing and back after the field loses focus,
  toasts under the top bar on touch layouts, new `scripts/ui_touch.py` in CI). The two project PRs met in one tab
  bar (Chat, Media, Results, Sources). Verified on the GPU node: a project chat answered from an uploaded source,
  a variant linked to its original (test project deleted with its chats). Backups `pre-0.10.0c-*` on both nodes.

- 2026-12-13: 0.10.0 finished: context capture (#192), export (#193), citations (#194), personal memory (#195) and
  restore (#196). Independent reviews found, and the PRs fixed before merge: prompt injection through fake [n]
  headers in excerpts; export mixing two chats that share an uploads folder; a path scrub that also matched longer
  names; memory proposals matched anywhere in an answer; deleted memory left in context rows and exports. Restore
  needed two rounds: chats colliding on an uploads folder (also when the ids differ only in case, as on Windows),
  library rotation deleting existing media, crafted archives giving 500s, Windows reserved names, stale staging
  and a long write lock. Verified: on the GPU node a project chat cited its source [1] and the export checksums
  matched; on the entry node a project with a source and a memory item was exported and restored on a fresh
  second install (project, source indexed, memory equal; a second restore adds nothing; no token or home path in
  the archive; test data deleted). Backups `pre-0.10.0c/d/e-*`.
- 2026-12-13: 0.11.0 released (#155-#157, #197); deployed on both nodes after backups; real A/B music and photo-to-clip check on the GPU node.
- 2026-12-14: 1.0.0 released (#158-#160, #211-#213); both nodes deployed after backups; on the GPU node a project chat cited its source, the export checksums matched, and 9 of 10 song times fell inside the interval shown.
