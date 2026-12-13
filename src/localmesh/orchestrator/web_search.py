"""Optional zero-API-key Web Search helper (opt-in only; LocalMesh stays offline by default).

The question is sent to an external service, DuckDuckGo: the UI says so next to the switch. A search that fails
raises WebSearchError, so the chat can say "the search did not work" instead of "the web has nothing on it"."""

from __future__ import annotations

import html
import re
from typing import Optional

import httpx
from pydantic import BaseModel


_RESULT_LINK_RE = re.compile(
    r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_SNIPPET_RE = re.compile(
    r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


#: the external service the question is sent to (shown in the UI and in the chat context)
SEARCH_SERVICE = "DuckDuckGo"


class WebSearchError(RuntimeError):
    """The search could not be done (network, timeout, an error page): not the same as no results."""


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str


def _clean_html(raw: str) -> str:
    text = _TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    return " ".join(text.split()).strip()


def parse_ddg_html(raw_html: str, *, max_results: int = 5) -> list[WebSearchResult]:
    """Parse DuckDuckGo HTML search results cleanly without external HTML parser deps."""
    links = _RESULT_LINK_RE.findall(raw_html)
    snippets = [(_clean_html(a or b)) for a, b in _SNIPPET_RE.findall(raw_html)]
    results: list[WebSearchResult] = []
    for idx, (href, raw_title) in enumerate(links[:max_results]):
        title = _clean_html(raw_title)
        if not title:
            continue
        snippet = snippets[idx] if idx < len(snippets) else ""
        results.append(WebSearchResult(title=title, url=html.unescape(href), snippet=snippet))
    return results


def search_web_local(
    query: str,
    *,
    max_results: int = 5,
    timeout_s: float = 5.0,
    client: Optional[httpx.Client] = None,
) -> list[WebSearchResult]:
    """Perform an opt-in web search via DuckDuckGo HTML endpoint (no API key required).

    An empty list means the search worked and found nothing; a failure raises WebSearchError."""
    q = query.strip()
    if not q:
        return []
    owns = client is None
    http = client or httpx.Client(
        timeout=timeout_s,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; LocalMesh/0.2)"},
    )
    try:
        resp = http.post("https://html.duckduckgo.com/html/", data={"q": q})
        resp.raise_for_status()
        return parse_ddg_html(resp.text, max_results=max_results)
    except Exception as exc:
        raise WebSearchError(f"{type(exc).__name__}: {exc}"[:300]) from exc
    finally:
        if owns:
            http.close()


def format_search_context(results: list[WebSearchResult]) -> str:
    if not results:
        return ""
    lines = ["WEB SEARCH RESULTS (use these up-to-date facts and cite URLs when helpful):"]
    for idx, r in enumerate(results, start=1):
        lines.append(f"{idx}. {r.title} ({r.url})\n   {r.snippet}")
    return "\n".join(lines)


def web_search_context(query: str, *, max_results: int = 5, client: Optional[httpx.Client] = None) -> str:
    """What the chat model is told about the web search for `query`: the results, or plainly that there were none
    or that the search failed, so it never answers as if it had searched when it could not."""
    try:
        results = search_web_local(query, max_results=max_results, client=client)
    except WebSearchError as exc:
        return (f"WEB SEARCH FAILED: the web search ({SEARCH_SERVICE}) could not be done ({exc}). Tell the user at "
                "the start of your answer that the web search did not work, so the answer is not based on current "
                "web results; do not say the web has no information about this.")
    if not results:
        return (f"WEB SEARCH: the web search ({SEARCH_SERVICE}) worked but found no results for this question. "
                "Tell the user briefly that the search found nothing.")
    return format_search_context(results)
