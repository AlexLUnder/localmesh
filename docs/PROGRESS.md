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

The owner is asked only for product decisions, irreversible changes, new costs or real risks to data. The 0.7.0
UI work starts only after mockups are agreed.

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

## Next: 0.7.0 (milestone 2), starting with the UI mockups (#137)

The owner reviews mockups of home, top bar, composer, Activity, library and settings on desktop, Fold cover and
Fold opened before any 0.7.0 implementation.

## Later releases

| Milestone | Issues |
|---|---|
| 0.7.0 | #137-#144 (mockups first: #137) |
| 0.8.0 | #145-#147 |
| 0.9.0 | #148-#151 |
| 0.10.0 | #152-#154 |
| 0.11.0 | #155-#157 |
| 1.0.0 | #158-#160 |

## Log

- 2026-12-13: plan approved; plan, decisions and this file added; labels, 7 milestones and 34 issues created.
- 2026-12-13: 0.6.2 fixes landed (#162-#166). An independent review of the five PRs found a blocker where
  Regenerate could delete a media result arriving after the last answer; fixed before merge (Regenerate only
  replaces the plain exchange it was pressed on, 409 otherwise). Verified backups of both nodes' databases
  (`~/.localmesh/backups/pre-0.6.2-*`, integrity and row counts checked, restored on the new code).
