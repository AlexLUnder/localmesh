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

## Current release: 0.6.2 (milestone 1)

| Issue | Change | Status |
|---|---|---|
| #127 | Agent Apply writes only the reviewed diff | open |
| #128 | Regenerate keeps the old answer until the new one is saved | open |
| #129 | Atomic turn save, failed save visible | open |
| #130 | Reading a chat does not change the live session | open |
| #131 | Media-only chats exist; Open chat handles missing chats | open |
| #132 | Knowledge base: stable source identity and removal | open |
| #133 | Two devices, one chat: request id, one generating turn | open |
| #134 | Visible destinations, no silent external fallback | open |
| #135 | No silent failures (song fallback, search errors, Stop, eviction, document coverage) | open |
| #136 | Release 0.6.2: backups, versions, notes, tag | open |

## Next releases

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
