"""Compressed multi-turn conversation memory and lightweight local document RAG store."""

from __future__ import annotations

import csv
import io
import re
from typing import Optional

from pydantic import BaseModel, Field

from localmesh.orchestrator.handoff import HandoffPacket, _textual_artifact


_WORD_RE = re.compile(r"[a-zA-Z0-9àèéìòù_]{3,}")


class TurnRecord(BaseModel):
    """One conversation turn: short summaries (routing, compaction) and the full texts (the model's history)."""

    user_prompt: str
    assistant_summary: str
    #: the full request and answer (images stripped, very long ones trimmed in the middle): recent turns reach the
    #: model as they were, so a follow-up can refer to what was actually written, not to a 260-character summary
    user_full: str = ""
    assistant_full: str = ""


#: one turn's full text is never longer than this (a whole game or report fits; larger ones keep head and tail)
MAX_TURN_TEXT_CHARS = 16000


def _turn_text(text: str) -> str:
    t = _textual_artifact(text or "").strip()
    if len(t) > MAX_TURN_TEXT_CHARS:
        half = MAX_TURN_TEXT_CHARS // 2
        t = t[:half] + "\n...[middle trimmed]...\n" + t[-half:]
    return t


class AttachedDocument(BaseModel):
    """Text document attached locally to a conversation session."""

    name: str
    content: str
    raw_content: str = ""
    size_bytes: int = Field(ge=0)


class SessionState(BaseModel):
    """In-memory state for one chat session."""

    session_id: str
    turns: list[TurnRecord] = Field(default_factory=list)
    documents: list[AttachedDocument] = Field(default_factory=list)
    images: dict[str, str] = Field(default_factory=dict)
    compacted_turns: int = 0
    compacted_summary: str = ""
    # Full text of the last code block the assistant produced (HTML app, Python, Blender, Mermaid...),
    # so edit follow-ups like "aggiungi un pulsante pausa" modify it instead of starting from scratch.
    last_code_lang: str = ""
    last_code: str = ""


_SOCIAL_REPLY_RE = re.compile(
    r"^\s*(grazie( mille| tante)?|thanks?( you| a lot)?|thx|ty|ok(ay)?|perfetto|perfect|great|ottimo|bene|"
    r"ciao|hi|hello|salve|buongiorno|buonasera|bravo|brava|wow|cool|nice|top|fantastico|awesome|"
    r"va bene|d'accordo|capito|got it|👍|🙏)\s*[!.?]*\s*$",
    re.IGNORECASE,
)


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\r?\n(.*?)```", re.DOTALL)
_EDIT_FOLLOWUP_RE = re.compile(
    r"(?<!\w)(aggiungi|modifica|cambia|sistema|correggi|rendi|togli|rimuovi|migliora|aggiorna|sposta|"
    r"metti|ingrandisci|rimpicciolisci|velocizza|rallenta|colora|traduci|"
    r"add|change|fix|make it|remove|update|improve|move|replace|rename|tweak|adjust|refactor|translate)",
    re.IGNORECASE,
)
_PRIORITY_LANGS = {"html": 3, "python": 2, "py": 2, "mermaid": 2, "javascript": 1, "js": 1}
MAX_CARRIED_CODE_CHARS = 8000


def extract_primary_code(text: str) -> tuple[str, str]:
    """Return (lang, code) of the most important fenced block: HTML app > Python/Mermaid > others, then size."""
    best: tuple[int, int, str, str] = (-1, 0, "", "")
    for lang, body in _FENCE_RE.findall(text or ""):
        body = body.strip()
        if not body:
            continue
        key = lang.strip().lower()
        if not key and ("<!doctype html" in body.lower() or "<html" in body.lower()):
            key = "html"
        score = (_PRIORITY_LANGS.get(key, 0), len(body))
        if score > best[:2]:
            best = (score[0], score[1], key, body)
    return best[2], best[3]


def is_edit_followup(text: str) -> bool:
    return bool(_EDIT_FOLLOWUP_RE.search(text or "")) and not _is_social_reply(text)


def _is_social_reply(text: str) -> bool:
    """Thanks/greetings must not inherit the previous task (e.g. re-generating a game after 'grazie!')."""
    return bool(_SOCIAL_REPLY_RE.match(text or ""))


class ConversationMemory:
    """Keeps multi-turn context and attached local files compact for small consumer models."""

    def __init__(self, *, max_turns: int = 6, max_history_chars: int = 1600, max_doc_chars: int = 2400) -> None:
        self.max_turns = max_turns
        self.max_history_chars = max_history_chars
        self.max_doc_chars = max_doc_chars
        self._sessions: dict[str, SessionState] = {}

    def apply_budget(self, *, max_turns: int, max_history_chars: int, max_doc_chars: int) -> None:
        """Dynamically adjust memory limits when hardware tier or context preset changes."""
        self.max_turns = max(2, max_turns)
        self.max_history_chars = max(800, max_history_chars)
        self.max_doc_chars = max(1000, max_doc_chars)

    #: sessions kept in RAM (documents up to 250 KB and images up to 8 MB each): the least recently used go first;
    #: their history stays in the session database
    max_sessions = 200

    def get_or_create(self, session_id: str) -> SessionState:
        state = self._sessions.pop(session_id, None) or SessionState(session_id=session_id)
        self._sessions[session_id] = state  # most recently used last
        while len(self._sessions) > self.max_sessions:
            self._sessions.pop(next(iter(self._sessions)))
        return state

    def add_document(self, session_id: str, name: str, content: str) -> AttachedDocument:
        state = self.get_or_create(session_id)
        # Replace if same filename uploaded again
        state.documents = [d for d in state.documents if d.name != name]
        clean_raw = content.lstrip("\ufeff")
        processed = self._preprocess_document(name, clean_raw)
        doc = AttachedDocument(
            name=name,
            content=processed,
            raw_content=clean_raw,
            size_bytes=len(clean_raw.encode("utf-8")),
        )
        state.documents.append(doc)
        return doc

    def get_raw_documents(self, session_id: Optional[str]) -> dict[str, str]:
        if not session_id or session_id not in self._sessions:
            return {}
        return {d.name: (d.raw_content or d.content) for d in self._sessions[session_id].documents}

    def add_image(self, session_id: str, name: str, data_url: str) -> None:
        state = self.get_or_create(session_id)
        state.images[name] = data_url

    def remove_image(self, session_id: str, name: str) -> bool:
        state = self._sessions.get(session_id)
        return bool(state and state.images.pop(name, None) is not None)

    def get_images(self, session_id: Optional[str]) -> list[str]:
        if not session_id or session_id not in self._sessions:
            return []
        return list(self._sessions[session_id].images.values())

    @staticmethod
    def _preprocess_document(name: str, content: str) -> str:
        """Turn raw tabular CSVs into compact schema + stats + Top-3 rankings + sample rows."""
        if not name.lower().endswith(".csv"):
            return content

        cleaned = content.strip()
        try:
            reader = csv.DictReader(io.StringIO(cleaned))
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        except Exception:
            return cleaned

        if not fieldnames or not rows:
            return cleaned

        label_cols = fieldnames[:2] if len(fieldnames) >= 2 else fieldnames[:1]

        def _row_label(r: dict[str, str]) -> str:
            parts = [(r.get(c) or "").strip() for c in label_cols]
            return " / ".join(p for p in parts if p) or "row"

        lines = [
            f"File Type: Tabular CSV ({len(rows)} rows, {len(fieldnames)} columns)",
            f"Columns: {', '.join(fieldnames)}",
        ]

        # Compute compact numeric summaries + Top 3 rows per numeric column
        numeric_stats: list[str] = []
        top_rankings: list[str] = []
        for col in fieldnames:
            scored: list[tuple[float, dict[str, str]]] = []
            for r in rows:
                raw_v = (r.get(col) or "").strip()
                if not raw_v:
                    continue
                try:
                    scored.append((float(raw_v), r))
                except ValueError:
                    continue
            if len(scored) >= max(2, len(rows) // 2):
                vals = [v for v, _ in scored]
                total = sum(vals)
                avg = total / len(vals)
                numeric_stats.append(
                    f"  - {col}: sum={total:.2f}, avg={avg:.2f}, min={min(vals):.2f}, max={max(vals):.2f}"
                )
                top3 = sorted(scored, key=lambda x: x[0], reverse=True)[:3]
                top3_str = ", ".join(f"{_row_label(r)} ({v:.2f})" for v, r in top3)
                top_rankings.append(f"  - Top 3 by {col}: {top3_str}")

        if numeric_stats:
            lines.append("Numeric Column Statistics:")
            lines.extend(numeric_stats[:10])
        if top_rankings:
            lines.append("Top 3 Rankings Across Full Dataset:")
            lines.extend(top_rankings[:8])

        # Include first 3 sample rows rounded to 2 decimals
        lines.append("First 3 Sample Rows:")
        for row in rows[:3]:
            formatted = []
            for col in fieldnames:
                val = (row.get(col) or "").strip()
                try:
                    num = float(val)
                    val = f"{num:.2f}" if ("." in val) else str(int(num))
                except ValueError:
                    pass
                formatted.append(f"{col}={val}")
            lines.append("  | " + ", ".join(formatted))

        return "\n".join(lines)

    def remove_document(self, session_id: str, name: str) -> bool:
        state = self._sessions.get(session_id)
        if state is None:
            return False
        before = len(state.documents)
        state.documents = [d for d in state.documents if d.name != name]
        return len(state.documents) < before

    def record_turn(self, session_id: str, user_prompt: str, assistant_answer: str) -> None:
        state = self.get_or_create(session_id)
        state.turns.append(
            TurnRecord(
                user_prompt=HandoffPacket.compress_text(user_prompt, max_chars=180),
                assistant_summary=HandoffPacket.compress_text(assistant_answer, max_chars=260),
                user_full=_turn_text(user_prompt),
                assistant_full=_turn_text(assistant_answer),
            )
        )
        lang, code = extract_primary_code(assistant_answer)
        if code:
            state.last_code_lang, state.last_code = lang, code
        if len(state.turns) > self.max_turns:
            self.compact_session(session_id, keep_recent=max(2, self.max_turns // 2))

    def drop_last_turn(self, session_id: str) -> bool:
        """Forget the most recent exchange (used by Regenerate so the old answer isn't context)."""
        state = self._sessions.get(session_id)
        if not state or not state.turns:
            return False
        state.turns.pop()
        return True

    def pop_last_turn(self, session_id: str, prompt: Optional[str] = None) -> Optional[TurnRecord]:
        """Take the most recent exchange out of the context, to put it back with restore_turn if a
        regeneration does not finish (the old answer must not be lost before the new one exists). With
        `prompt`, only when that exchange is the one being regenerated."""
        state = self._sessions.get(session_id)
        if not state or not state.turns:
            return None
        if prompt is not None and state.turns[-1].user_full != _turn_text(prompt):
            return None
        return state.turns.pop()

    def restore_turn(self, session_id: str, turn: TurnRecord) -> None:
        self.get_or_create(session_id).turns.append(turn)

    def has_history(self, session_id: str) -> bool:
        """Whether this session's conversation is already in memory (then a chat read must not rebuild it)."""
        state = self._sessions.get(session_id)
        return bool(state and (state.turns or state.compacted_turns))

    def document_names(self, session_id: Optional[str]) -> list[tuple[str, int]]:
        if not session_id or session_id not in self._sessions:
            return []
        return [(d.name, d.size_bytes) for d in self._sessions[session_id].documents]

    def compact_session(self, session_id: str, *, keep_recent: int = 2) -> dict:
        """Compact older turns into a concise running summary while preserving recent turns."""
        state = self.get_or_create(session_id)
        if len(state.turns) <= keep_recent:
            return {
                "compacted_turns": state.compacted_turns,
                "compacted_summary": state.compacted_summary,
                "active_turns": len(state.turns),
            }

        older = state.turns[:-keep_recent] if keep_recent > 0 else list(state.turns)
        state.turns = state.turns[-keep_recent:] if keep_recent > 0 else []

        new_bullets = [
            f"• {HandoffPacket.compress_text(t.user_prompt, max_chars=90)} → {HandoffPacket.compress_text(t.assistant_summary, max_chars=130)}"
            for t in older
        ]
        merged = (
            f"{state.compacted_summary}\n" + "\n".join(new_bullets)
            if state.compacted_summary
            else "\n".join(new_bullets)
        ).strip()
        if len(merged) > 900:
            merged = merged[-900:]

        state.compacted_turns += len(older)
        state.compacted_summary = merged
        return {
            "compacted_turns": state.compacted_turns,
            "compacted_summary": state.compacted_summary,
            "active_turns": len(state.turns),
        }

    def compaction_info(self, session_id: Optional[str]) -> dict:
        if not session_id or session_id not in self._sessions:
            return {"compacted_turns": 0, "compacted_summary": "", "context_pct": 0, "used_chars": 0,
                    "max_chars": self.max_history_chars}
        state = self._sessions[session_id]
        used_chars = len(self._history_text(state))
        pct = min(100, int((used_chars / max(1, self.max_history_chars)) * 100))
        return {
            "compacted_turns": state.compacted_turns,
            "compacted_summary": state.compacted_summary,
            "context_pct": pct,
            # what the conversation memory holds and can hold (older turns are summarized past the limit)
            "used_chars": used_chars,
            "max_chars": self.max_history_chars,
        }

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def build_routing_context(self, session_id: Optional[str], current_prompt: str) -> str:
        """For short follow-ups (<= 6 words), include the previous user turn so routing inherits topic intent."""
        if not session_id or session_id not in self._sessions:
            return current_prompt
        state = self._sessions[session_id]
        if not state.turns:
            return current_prompt
        # Edits of previously generated code keep the original intent (HTML app, Blender, chart...) at any length.
        if state.last_code and is_edit_followup(current_prompt):
            return f"{state.turns[-1].user_prompt} | {current_prompt}"
        if len(current_prompt.strip().split()) <= 6 and not _is_social_reply(current_prompt):
            return f"{state.turns[-1].user_prompt} | {current_prompt}"
        return current_prompt

    def build_enriched_prompt(self, session_id: Optional[str], current_prompt: str) -> str:
        """Combine compressed prior turns and relevant local document excerpts with current prompt."""
        if not session_id or session_id not in self._sessions:
            return current_prompt

        state = self._sessions[session_id]
        sections: list[str] = [
            f"CURRENT REQUEST (answer this directly without repeating prior overviews):\n{current_prompt}"
        ]

        if state.documents:
            excerpts = self._extract_relevant_excerpts(state.documents, current_prompt)
            if excerpts:
                sections.append(f"ATTACHED LOCAL DOCUMENTS:\n{excerpts}")

        if state.last_code and is_edit_followup(current_prompt):
            code = state.last_code
            if len(code) > MAX_CARRIED_CODE_CHARS:
                half = MAX_CARRIED_CODE_CHARS // 2
                code = code[:half] + "\n/* ...[middle trimmed]... */\n" + code[-half:]
            fence = state.last_code_lang or ""
            sections.append(
                "PREVIOUS CODE TO MODIFY (apply the requested change and return the COMPLETE updated file "
                f"in a single ```{fence or 'code'}``` block, keeping everything that already works):\n"
                f"```{fence}\n{code}\n```"
            )

        history = self._history_text(state, skip_full_of_last=bool(state.last_code and is_edit_followup(current_prompt)))
        if history:
            sections.append(f"CONVERSATION HISTORY (reference only):\n{history}")

        if len(sections) == 1:
            return current_prompt

        return "\n\n".join(sections)

    def _history_text(self, state: "SessionState", *, skip_full_of_last: bool = False) -> str:
        """The conversation as the model sees it, within max_history_chars: the most recent turns in full, older
        ones as their summary once the full texts no longer fit, the compacted summary of earlier turns first.
        `skip_full_of_last`: the last answer's code is already carried as PREVIOUS CODE TO MODIFY."""
        budget = self.max_history_chars
        head = f"[Compacted Summary of {state.compacted_turns} earlier turns]\n{state.compacted_summary}" if state.compacted_summary else ""
        left = budget - len(head)
        lines: list[str] = []
        full_allowed = True
        for i, t in enumerate(reversed(state.turns)):
            short = f"- User: {t.user_prompt}\n  Assistant: {t.assistant_summary}"
            full = ""
            if full_allowed and (t.user_full or t.assistant_full) and not (i == 0 and skip_full_of_last):
                full = f"- User: {t.user_full or t.user_prompt}\n  Assistant: {t.assistant_full or t.assistant_summary}"
            if full and len(full) <= left:
                lines.append(full)
                left -= len(full) + 1
                continue
            full_allowed = False  # once one turn no longer fits in full, older ones are summaries (keeps order sane)
            if len(short) > left:
                break
            lines.append(short)
            left -= len(short) + 1
        parts = [p for p in (head, "\n".join(reversed(lines))) if p]
        history = "\n".join(parts)
        return history[-budget:] if len(history) > budget else history

    def _extract_relevant_excerpts(self, docs: list[AttachedDocument], query: str) -> str:
        """Select the most query-relevant chunks across attached local files within max_doc_chars."""
        query_terms = set(_WORD_RE.findall(query.lower()))
        scored_chunks: list[tuple[int, str, str]] = []

        for doc in docs:
            chunks = self._chunk_text(doc.content, chunk_size=600)
            for idx, chunk in enumerate(chunks):
                chunk_terms = set(_WORD_RE.findall(chunk.lower()))
                overlap = len(query_terms & chunk_terms) if query_terms else 0
                # Slight boost to opening chunk so file headers/summaries are always considered
                score = overlap * 10 + (2 if idx == 0 else 0)
                scored_chunks.append((score, doc.name, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)

        selected: list[str] = []
        used = 0
        for _, name, chunk in scored_chunks:
            block = f"[{name}]\n{chunk.strip()}"
            if used + len(block) > self.max_doc_chars:
                remaining = self.max_doc_chars - used
                if remaining > 120:
                    selected.append(block[: remaining - 15] + "\n...[truncated]")
                break
            selected.append(block)
            used += len(block) + 2

        return "\n\n".join(selected)

    @staticmethod
    def _chunk_text(text: str, *, chunk_size: int = 600) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= chunk_size:
            return [cleaned]
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = min(len(cleaned), start + chunk_size)
            chunks.append(cleaned[start:end])
            start = end
        return chunks
