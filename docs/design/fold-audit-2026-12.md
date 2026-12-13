# Galaxy Z Fold 8 touch and keyboard audit (December 2026)

The owner uses a Galaxy Z Fold 8 and saw problems on the real phone that `scripts/ui_viewports.py` did not
catch: that script measures layout (overflow, breakpoints) but never touches the page. The clearest case was
choosing a model from the composer's "Auto" chip menu, which was awkward to scroll. This pass drove the UI the
way a finger does, then fixed what it found. A new CI check (`scripts/ui_touch.py`) keeps it fixed.

## Method

- **Browser.** Playwright with Chromium headless shell, `is_mobile`, `has_touch`, DPR 2.625 and a Samsung
  Internet user agent for Android.
- **Devices** (CSS px):

  | Device state | Size |
  |---|---|
  | Cover screen | 412 × 915 |
  | Inner screen, portrait | 750 × 832 |
  | Inner screen, portrait (lower density) | 884 × 1000 |
  | Inner screen, landscape | 832 × 750 |

- **Keyboard.** Every size was also run with the on-screen keyboard open, emulated as a viewport 40% shorter.
  The page uses `interactive-widget=resizes-content`, so the layout shrinks with the keyboard. The screen size
  stays the full height.
- **Gestures.** Finger drags are real CDP `Input.dispatchTouchEvent` sequences (touchStart, then 8 touchMoves,
  then touchEnd) inside the menu. Taps use `page.touchscreen`.
- **Long lists.** The model list gets 14 fake models and the chat list 24 fake rows. They are added in the
  browser only, by rewriting `/api/system` and `/api/sessions` responses, so scrolling is always exercised.
- **Screenshots.** Stored outside the repo, in the session scratchpad under `fold-audit/before/` and
  `fold-audit/after/`. Names are `<device>[-keyboard]--<flow>.png`.

## Issues found

Severity scale:
- **High:** blocks or seriously hampers a common task.
- **Medium:** awkward, or hides content.
- **Low:** cosmetic, or a rare case.

| # | Device / viewport | Steps | Screenshot (before) | Severity | Status |
|---|---|---|---|---|---|
| 1 | Every size with the keyboard open, plus inner landscape without it | Focus the message box, then tap the "Auto ▾" chip (or +). | `cover-keyboard--model-menu.png`, `inner-landscape--model-menu.png` | High | Fixed |
| 2 | Every size, worst on the cover screen | Open the "Auto ▾" chip. | `cover--model-menu.png` | High | Fixed |
| 3 | Cover screen, ~550 px tall with the keyboard open | Focus the message box. | `cover-keyboard--model-menu.png` | Medium | Fixed |
| 4 | Every size below 1024 px | Press New chat (any toast). | `cover--toast.png`, `inner-*--toast.png` | Medium | Fixed |
| 5 | Every touch layout | Scroll up in a long chat. | — | Low | Fixed |
| 6 | Inner landscape with the keyboard open | Open a chat's ⋯ menu. | `inner-landscape-keyboard--row-menu.png` | Low | Fixed (preventive) |
| 7 | Every size | Open the "Auto ▾" chip. | `cover--model-menu.png` | Low | Left |
| 8 | Every size below 1024 px, drawer open | Show a toast while the drawer is open. | `after/cover--row-menu.png` | Low | Left |
| 9 | Every size | Bottom sheet for the menus below 600 px. | — | — | Considered, not done |

What each issue is:

1. **The menus run under the top bar.** The + menu and the model menu grew upwards to `min(70dvh, 560px)`.
   When the keyboard was open, their top went under the top bar or past the top of the screen. On the cover
   screen it reached −10 px, so the first items ("Mode", "Auto") could not be seen or tapped. This is the
   "hidden under the keyboard / top bar" case from the brief, and the main cause of the awkward scrolling.
2. **The model list sat below the four Mode rows.** On the cover screen only 5 models were visible, so
   choosing one always needed a scroll first. A model chosen further down the list was not scrolled into view
   when the menu opened.
3. **The keyboard did not hide the bottom navigation on tall phones.** The navigation (57 px) stayed on screen
   because the only rule that hides it is `max-height: 520px`. That squeezed the conversation and the menus.
4. **Toasts covered the composer's buttons.** The toast stack sat at `bottom: 72px` on touch layouts, right
   over the composer's + and "Auto" chip, and over the drawer footer. It was the reported "Nuova chat avviata"
   overlap.
5. **The jump-to-bottom button was 34 px**, below the 44 px touch target used everywhere else (WCAG 2.5.8 sets
   a minimum of 24 px).
6. **The ⋯ menu had no height limit.** On a very short screen it could not scroll. With the fix it is capped at
   the screen height and scrolls inside itself.
7. **Two "Auto" entries with a check mark.** The menu shows "Auto" in both the Model and the Mode groups. Each
   is correct on its own (the model picked by the node, the specialist picked by the router), but together
   they read alike.
8. **A toast covers the top of the open drawer.** After the fix a toast sits under the top bar, so it covers the
   top of the drawer when the drawer is open. It lets taps through (`pointer-events: none`) and fades after
   3 s.
9. **Bottom sheet.** See the last section.

Checked and found fine (no change needed):

- **Chat view.**
  - Code blocks scroll sideways inside `.answer pre` and never scroll the page.
  - The composer stays above the keyboard: `100dvh` and `resizes-content`.
- **Drawer and dialogs.**
  - In the chat drawer, the ⋯ menu of the last row opens upwards and stays on screen. Tap-outside and Esc close
    it and give the focus back to ⋯.
  - The New project dialog with the keyboard open (412 × 549): the name field and the footer buttons stay
    visible.
- **Settings.**
  - At 750 px Settings shows the side navigation (200 px), leaving a 550 px content column with no overflow.
  - At 412 px it uses the scrolling tab row.
- **The 600–1023 px band.**
  - The bottom navigation is centred and at most 580 px wide.
  - The Canvas is a sheet.
  - `ui_viewports.py --check` passes on all 14 frames, both before and after this pass.
- **Scrolling inside the menus.**
  - `overscroll-behavior: contain` was already set on the popovers. Dragging to the end of the list moved
    neither the page nor the feed, and did not close the menu.
  - Every item was already ≥ 44 px on touch.
  - Esc closes the menu and returns the focus to its button. Tap-outside closes it.

## Fixes

- **`composer.js`.**
  - New `fitMenu()`. It caps an open popover's height at the free space between the top bar (or the top of the
    visual viewport) and the popover's own bottom edge, through `--menu-fit`. It reads the bottom edge from the
    layout box, because the opening animation moves the popover with a transform. It refits on
    `visualViewport` and window resize while the menu is open.
  - On open, the checked radio item is scrolled into the middle of the list.
  - New `focusChecked` option (used by the model menu): opened from the keyboard, the focus lands on the checked
    item, as in a radio menu.
- **`app.js`.**
  - The model menu now lists **Model first** (Auto, then the chat models with their node) and Mode second.
    `ui_smoke.py` still finds "Auto first" among the model items.
  - The group titles stick to the top while the list scrolls.
- **`layout.js`.** New `watchKeyboard()`, for touch devices only.
  - It sets `html.kb-open` while a text field has the focus and the visible height is below 80% of the tallest
    height seen at this width. If the page opened with the keyboard already up, it falls back to 85% of the
    screen height.
  - Only a text field gaining the focus updates the class at once. A tap on a button waits for the keyboard's
    own resize, so the composer never moves under the finger between touchstart and click.
- **`styles.css`.**
  - The `--menu-fit` cap, plus `touch-action: pan-y` on the popovers.
  - `html.kb-open` hides the bottom navigation and removes its padding.
  - On touch layouts, toasts sit under the top bar, centred, max 560 px wide, with `pointer-events: none`.
  - The jump-to-bottom button is 44 px on touch.
  - The ⋯ menu is capped at `100dvh - 16px` and scrolls inside itself.
- **`sw.js`.** The cache is `localmesh-shell-v100`.
- **No new UI strings**, so there are no i18n additions.

## New check: `scripts/ui_touch.py`

It runs at the 4 Fold sizes × keyboard closed/open, so 8 device states. CI runs it after `ui_viewports.py`,
and again on the token-protected server. For the model menu, the + menu and a chat's ⋯ menu in the drawer, it
asserts that:

- the menu is inside the visual viewport and clear of the top bar, the keyboard and the bottom navigation;
- a finger drag scrolls the menu itself, and dragging past its end scrolls neither the window nor the feed,
  the drawer list or the body;
- the menu stays open while being dragged;
- every item is at least 44 px tall;
- the checked item is visible when the menu opens;
- Esc closes the menu and the focus goes back to its button, and a tap outside closes it;
- no toast overlaps the composer's buttons or the message box.

Every page has `.on("dialog", on_dialog)`, which answers the token prompt. The in-page fetch carries the
`localStorage.getItem('localmesh_token')` header.

## Left, with reasons

- **Bottom sheet below 600 px (considered, not done).** On the cover screen the popover is already as wide as
  the composer, and it opens right above the thumb. With `fitMenu` it always fits and scrolls inside itself. A
  sheet with a scrim would cover the "Auto ▾" chip that toggles it, which breaks tapping the chip again to
  close it (and `ui_smoke.py` relies on that). It would also need a drag handle, plus a non-drag alternative
  for WCAG 2.5.7. If the owner still finds the menu awkward after this pass, the next step would be a sheet
  with a close button.
- **Two "Auto" entries (issue 7).** Renaming the general mode (for example to "General") changes a product
  term that the router and the documentation use. That is for the owner to decide.
- **A toast over the open drawer (issue 8).** Low impact: it lets taps through and fades.
- **Citations and chips in an answer.** Only tapped through the existing smoke test, because the demo server
  produces no web citations. A real-model pass on the phone should cover them.
- **Real hardware.** Emulation cannot reproduce Samsung Internet's own toolbar behaviour, or One UI's
  "screen zoom", which changes the DPR. Check `?debug=viewport` on the device after deploying.

## Overlap with open PRs

- This PR does not touch `projects.js` or `project-sources.js`, so there is no overlap with #188 or #189 there.
- All three PRs bump `sw.js`, which gives a one-line conflict. Whichever PR merges last takes the next number.
- #189 may add toasts ("Added to project"). With this change they appear under the top bar on touch layouts.
