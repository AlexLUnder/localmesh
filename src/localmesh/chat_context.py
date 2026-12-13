"""What a chat turn gives the model besides the chat (#152, #153): a project's instructions and the knowledge-base
excerpts, as prompt blocks and as the `message_context` rows saved with the answer. Moved out of api.py (#159)."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional, Sequence

from localmesh.compat import estimate_tokens
from localmesh.storage.db import PROJECT_INSTRUCTIONS_MAX
from localmesh.storage.knowledge import KnowledgeBase, KnowledgeContext

_log = logging.getLogger("localmesh.api")


#: the most of a project's instructions put in the prompt (#152): the store already refuses longer ones, this
#: keeps a row written another way from taking the model's whole context
PROJECT_INSTRUCTIONS_PROMPT_MAX = PROJECT_INSTRUCTIONS_MAX


#: the longest excerpt kept in a `message_context` row (docs/design/0.10.0.md)
CONTEXT_EXCERPT_MAX = 2000


def project_instructions_context(project: Optional[dict]) -> tuple[str, Optional[dict]]:
    """The prompt block for a project's instructions and its `message_context` row (#152): ("", None) for a chat
    with no project or a project with no instructions. Longer instructions are cut at the cap, on a word, and the
    row says `truncated`."""
    text = str((project or {}).get("instructions") or "").strip()
    if not project or not text:
        return "", None
    status = "ok"
    if len(text) > PROJECT_INSTRUCTIONS_PROMPT_MAX:
        cut = text[:PROJECT_INSTRUCTIONS_PROMPT_MAX]
        space = cut.rfind(" ")
        text = (cut[:space] if space > PROJECT_INSTRUCTIONS_PROMPT_MAX // 2 else cut).rstrip()
        status = "truncated"
    block = f"Project instructions (\"{project.get('name') or ''}\"), follow them in every answer:\n{text}"
    row = {
        "kind": "instructions",
        "status": status,
        "ref": str(project.get("project_id") or ""),
        "label": str(project.get("name") or ""),
        "excerpt": text[:CONTEXT_EXCERPT_MAX],  # the design's cap for a stored excerpt; the hash covers it all
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokens": estimate_tokens(block),
    }
    return block, row


def knowledge_context(
    kb: Optional[KnowledgeBase],
    prompt: str,
    *,
    project: Optional[dict],
    use_kb: bool,
    kb_scope: Optional[set[str]] = None,
    kb_unreadable: Sequence[tuple[str, str]] = (),
) -> Optional[KnowledgeContext]:
    """The knowledge-base part of a turn (#153), or None when the turn does not consult it. A project chat searches
    only its project's readable sources (whether or not the Knowledge base switch is on; nothing when it has none
    and none is unreadable); a chat with no project searches the global KB when `use_kb` is on, as before. A
    retrieval that fails never fails the turn: it is the `unreachable` outcome, said to the model."""
    if project is not None:
        if not kb_scope and not kb_unreadable:
            return None
    elif not use_kb:
        return None
    in_project = project is not None
    if kb is None:
        return KnowledgeContext.unreachable_ctx("kb_unavailable", unreadable=kb_unreadable, project=in_project)
    try:
        if in_project:
            return kb.format_context(prompt, top_k=4, scope=set(kb_scope or ()), unreadable=kb_unreadable,
                                     searched=len(kb_scope or ()))
        found = kb.format_context(prompt, top_k=4)
        # a chat with no project keeps the global KB as before: nothing found adds nothing to the prompt (no
        # "your files do not cover it" on every turn of someone who never indexed anything)
        return None if found.status == "no_results" else found
    except Exception as exc:
        _log.warning("the knowledge base search failed: %s", type(exc).__name__, exc_info=True)
        return KnowledgeContext.unreachable_ctx("index_error", unreadable=kb_unreadable, project=in_project)


def knowledge_context_rows(kctx: Optional[KnowledgeContext]) -> list[dict]:
    """The `message_context` rows of a turn's knowledge-base part (#153): one row with the outcome (`detail` says
    why, which sources were unreadable, how many were searched), then one row per numbered excerpt, with the text
    the model saw (capped at CONTEXT_EXCERPT_MAX) and the sha256 of the whole chunk. No absolute path is stored."""
    if kctx is None:
        return []
    excerpt_rows = [
        {
            "kind": "kb",
            "status": "ok",
            "cite_n": e.n,
            "ref": e.ref,
            "label": e.label,
            "chunk_index": e.chunk_index,
            "excerpt": e.text[:CONTEXT_EXCERPT_MAX],
            "content_hash": e.content_hash,  # covers the whole chunk, not only the stored part
            "detail": json.dumps({k: v for k, v in (("name", e.name), ("page", e.page), ("sheet", e.sheet),
                                                     ("file_sha256", e.file_sha256)) if v is not None},
                                 ensure_ascii=False),
            "tokens": estimate_tokens(e.text),
        }
        for e in kctx.excerpts
    ]
    summary = {
        "scope": "project" if kctx.project else "global",
        "excerpts": len(kctx.excerpts),
        **({"reason": kctx.reason} if kctx.reason else {}),
        **({"where": kctx.where} if kctx.where else {}),
        **({"searched": kctx.searched} if kctx.searched is not None else {}),
        **({"unreadable": [{"name": n, "reason": r} for n, r in kctx.unreadable]} if kctx.unreadable else {}),
    }
    status_row = {
        "kind": "kb",
        "status": kctx.status,
        "label": "project" if kctx.project else "global",
        "detail": json.dumps(summary, ensure_ascii=False),
        "tokens": max(0, estimate_tokens(kctx.text) - sum(estimate_tokens(e.text) for e in kctx.excerpts)),
    }
    return [status_row, *excerpt_rows]


def knowledge_context_event(kctx: Optional[KnowledgeContext]) -> Optional[dict]:
    """What the chat's `done` event says about the knowledge base (#153): the outcome and the excerpts given."""
    if kctx is None:
        return None
    out: dict[str, Any] = {"status": kctx.status, "scope": "project" if kctx.project else "global",
                           "excerpts": len(kctx.excerpts), "citations": kctx.citations()}
    if kctx.reason:
        out["reason"] = kctx.reason
    if kctx.unreadable:
        out["unreadable"] = [n for n, _r in kctx.unreadable]
    if kctx.searched is not None:
        out["searched"] = kctx.searched
    return out
