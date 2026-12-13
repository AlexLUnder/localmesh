"""Media made from a chat is part of that chat.

Images, videos, songs and printable parts started from the chat do not go through the chat path, so nothing saved
the user's request or the result in the chat's session: a first request in a new chat made a library item that
pointed at a chat that never existed. Here, when a media job starts, the request is written in its session (the
session is created when it does not exist yet, titled with the request), and when the job ends a short assistant
message refers to the result (its library ids) or says why there is none.

A session deleted while its job runs is not brought back: only the start of a job creates one.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

_log = logging.getLogger("localmesh.media_chat")

#: what the user's request and the result look like in the chat (the UI swaps a result for the library item)
ICONS = {"image": "🖼️", "video": "🎬", "music": "🎵", "part": "🧩"}
FAILED = {"image": "Image not created", "video": "Video not created", "music": "Music not created",
          "part": "Part not created"}


def start(store: Any, session_id: Any, kind: str, prompt: str, project_id: Any = None) -> bool:
    """Record the request in its chat, creating the chat when it does not exist. True when it was recorded.

    `project_id` (#152, the composer's project chip): the project a chat created here is born in (only when this
    request creates the chat, and only a live project), so it is in the project from its first second, whatever the
    page does next (New chat, a reload)."""
    if store is None or not session_id or not (prompt or "").strip():
        return False
    try:
        if not store.session_exists(session_id):
            pid = project_id.strip() if isinstance(project_id, str) else ""
            if pid:
                store.upsert_session(session_id, title=prompt, project_id=pid[:64])
            else:
                store.upsert_session(session_id, title=prompt)
        store.append_message(session_id, "user", prompt.strip(), telemetry={"media": kind})
        return True
    except Exception:
        _log.exception("could not record a %s request in chat %s", kind, session_id)
        return False


def project_of(req: Any) -> Optional[str]:
    """The `project_id` a media request carries (#152): the project its new chat is born in, or None."""
    pid = (getattr(req, "model_extra", None) or {}).get("project_id")
    return (pid.strip()[:64] or None) if isinstance(pid, str) else None


def _append(store: Any, session_id: Any, content: str, telemetry: dict) -> None:
    if store is None or not session_id:
        return
    try:
        if not store.session_exists(session_id):  # deleted while the job ran: it stays deleted
            return
        store.append_message(session_id, "assistant", content, telemetry=telemetry)
    except Exception:
        _log.exception("could not record a %s result in chat %s", telemetry.get("media"), session_id)


def done(store: Any, session_id: Any, kind: str, title: str, library_ids: Iterable[Optional[str]],
         notice: Optional[str] = None) -> None:
    """The result: a short line the chat model also reads later, and the library items the UI shows in its place.
    `notice`: what did not go as asked (e.g. a song composed as an instrumental), kept with the result."""
    ids = [i for i in library_ids if i]
    line = f"{ICONS.get(kind, '')} {(title or '').strip()[:200]}".strip()
    telemetry: dict = {"media": kind, "status": "completed", "library_ids": ids}
    if notice:
        line = f"{line}\n({notice})"
        telemetry["notice"] = notice
    _append(store, session_id, line, telemetry)


def failed(store: Any, session_id: Any, kind: str, error: Optional[str], *, cancelled: bool = False) -> None:
    """No result: why, so reopening the chat does not show a request left without an answer."""
    reason = "stopped" if cancelled else (error or "error").strip()[:300]
    _append(store, session_id, f"{FAILED.get(kind, 'Not created')}: {reason}",
            {"media": kind, "status": "cancelled" if cancelled else "failed", "error": None if cancelled else reason})


def not_copied(store: Any, session_id: Any, kind: str, peer: str, reason: str) -> None:
    """Made on another node, but its files did not reach this one (#151): said as such, never as a result.
    Activity offers Retry copy; a successful copy adds the result line."""
    reason = (reason or "error").strip()[:300]
    _append(store, session_id, f"{ICONS.get(kind, '')} Made on {peer}, not copied here: {reason}".strip(),
            {"media": kind, "status": "not_copied", "error": reason, "node": peer})


def existing_sessions(store: Any, session_ids: Iterable[Optional[str]]) -> set[str]:
    """Which of these chats still exist (one query), for the library and Activity."""
    ids = {s for s in session_ids if s}
    if store is None or not ids:
        return set()
    try:
        return store.existing_sessions(ids)
    except Exception:
        _log.exception("could not check which chats exist")
        return ids  # unknown: do not tell the user a chat is gone
