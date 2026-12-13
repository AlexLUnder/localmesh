"""No silent failures (#135): a failed web search, a job list at its limit and a long document all say what
happened instead of looking like "nothing found", a lost job or the whole file."""

from __future__ import annotations

import io

import httpx
import pytest

from localmesh.orchestrator import web_search as ws
from localmesh.orchestrator.doc_parser import MAX_PDF_PAGES, MAX_XLSX_ROWS, parse_binary_document
from localmesh.runtime.media import evict_finished

_DDG_HIT = ('<a class="result__a" href="https://example.org/ai">Local AI Guide</a>'
            '<a class="result__snippet">Run open-weight models privately.</a>')


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# -- web search -------------------------------------------------------------------------------------------------

def test_a_failed_web_search_raises_instead_of_looking_like_no_results() -> None:
    def down(request):
        raise httpx.ConnectError("no network", request=request)

    with pytest.raises(ws.WebSearchError):
        ws.search_web_local("meteo", client=_client(down))
    with pytest.raises(ws.WebSearchError):
        ws.search_web_local("meteo", client=_client(lambda r: httpx.Response(503, text="busy")))
    # nothing found is an empty list, not an error
    assert ws.search_web_local("meteo", client=_client(lambda r: httpx.Response(200, text="<html></html>"))) == []
    assert ws.search_web_local("   ") == []


def test_the_chat_context_tells_failure_no_results_and_results_apart() -> None:
    def down(request):
        raise httpx.ReadTimeout("timed out", request=request)

    failed = ws.web_search_context("meteo", client=_client(down))
    assert failed.startswith("WEB SEARCH FAILED") and "DuckDuckGo" in failed and "did not work" in failed
    empty = ws.web_search_context("meteo", client=_client(lambda r: httpx.Response(200, text="")))
    assert empty.startswith("WEB SEARCH:") and "no results" in empty
    found = ws.web_search_context("meteo", client=_client(lambda r: httpx.Response(200, text=_DDG_HIT)))
    assert found.startswith("WEB SEARCH RESULTS") and "example.org/ai" in found


def test_the_streamed_chat_tells_the_model_the_search_failed(monkeypatch) -> None:
    from localmesh.api import StreamRunRequest, iter_pipeline_sse

    def down(query, **kw):
        raise ws.WebSearchError("ConnectError: no network")

    monkeypatch.setattr(ws, "search_web_local", down)
    seen: list[str] = []

    class Pipeline:
        def run(self, prompt, **kw):
            seen.append(prompt)
            raise RuntimeError("stop here")

    list(iter_pipeline_sse(Pipeline(), StreamRunRequest(prompt="che tempo fa a Roma?", web_search=True)))  # type: ignore[arg-type]
    assert seen and "WEB SEARCH FAILED" in seen[0] and "che tempo fa a Roma?" in seen[0]


# -- job eviction -----------------------------------------------------------------------------------------------

def test_only_finished_jobs_are_evicted() -> None:
    jobs = {"a": {"status": "in_progress"}, "b": {"status": "completed"}, "c": {"status": "queued"},
            "d": {"status": "failed"}, "e": {"status": "writing"}, "f": {"status": "cancelled"}}
    evict_finished(jobs, 4)
    assert list(jobs) == ["a", "c", "e", "f"]  # the two oldest finished ones went
    evict_finished(jobs, 1)
    assert list(jobs) == ["a", "c", "e"]  # over the limit, but nothing else is finished
    evict_finished(jobs, 10)
    assert list(jobs) == ["a", "c", "e"]


def test_a_running_video_is_not_evicted_by_new_ones(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    app = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    ctx = app.state.ctx
    monkeypatch.setattr(ctx, "_run_video", lambda job, body: None)  # the job stays queued
    monkeypatch.setattr(ctx, "_video_tenant", lambda: object())
    client = TestClient(app)
    ctx.video_jobs["video_old"] = {"id": "video_old", "status": "in_progress", "prompt": "x"}
    for i in range(100):
        ctx.video_jobs[f"video_done{i}"] = {"id": f"video_done{i}", "status": "completed", "prompt": "x"}
    r = client.post("/v1/videos", json={"prompt": "a cat"})
    assert r.status_code == 200, r.text
    assert "video_old" in ctx.video_jobs and "video_done0" not in ctx.video_jobs
    assert len(ctx.video_jobs) == 100


# -- documents --------------------------------------------------------------------------------------------------

def _xlsx(sheets: dict[str, list[list]]) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        sheet = wb.create_sheet(name)
        for row in rows:
            sheet.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_every_sheet_of_a_workbook_is_read_and_named() -> None:
    text, kind = parse_binary_document("book.xlsx", _xlsx({
        "Sales": [["Region", "Total"], ["North", 10]],
        "Empty": [],
        "Costs": [["Item", "Euro"], ["Rent", 900]],
    }))
    assert kind == "document"
    assert "--- Sheet: Sales ---\nRegion,Total\nNorth,10" in text
    assert "--- Sheet: Costs ---\nItem,Euro\nRent,900" in text
    assert "Empty" not in text and "[Note" not in text


def test_a_single_sheet_stays_plain_csv() -> None:
    text, kind = parse_binary_document("one.xlsx", _xlsx({"Data": [["A", "B"], ["x", 1]]}))
    assert (text, kind) == ("A,B\nx,1", "csv")


def test_rows_and_sheets_left_out_are_noted(monkeypatch) -> None:
    import csv

    import localmesh.orchestrator.doc_parser as dp

    monkeypatch.setattr(dp, "MAX_XLSX_ROWS", 3)
    text, kind = parse_binary_document("big.xlsx", _xlsx({
        "First": [["h"], [1], [2], [3], [4]],
        "Second": [["k"], ["v"]],
    }))
    assert kind == "document"
    assert "--- Sheet: First ---\nh\n1\n2" in text and "\n3" not in text
    assert "Second" in text.splitlines()[-1]  # only in the note
    note = text.splitlines()[-1]
    assert "[Note: only the first 3 rows were read" in note and "'First'" in note and "sheets not read: 'Second'" in note
    assert len(next(csv.reader([note]))) == 1  # one CSV cell, not extra columns

    # one sheet cut short stays CSV, with the note as its last single-cell row
    text, kind = parse_binary_document("one.xlsx", _xlsx({"Only": [["h"], [1], [2], [3], [4]]}))
    assert kind == "csv" and text.splitlines()[:3] == ["h", "1", "2"]
    assert "only the first 3 rows were read" in text.splitlines()[-1]
    assert MAX_XLSX_ROWS == 5000  # the real budget is unchanged


def test_a_pdf_cut_at_the_page_limit_says_so(monkeypatch) -> None:
    pypdf = pytest.importorskip("pypdf")

    class Page:
        def __init__(self, n: int) -> None:
            self.n = n

        def extract_text(self) -> str:
            return f"text of page {self.n}"

    class Reader:
        def __init__(self, stream) -> None:
            self.pages = [Page(i) for i in range(1, MAX_PDF_PAGES + 21)]

    monkeypatch.setattr(pypdf, "PdfReader", Reader)
    text, kind = parse_binary_document("long.pdf", b"%PDF")
    assert kind == "document" and f"text of page {MAX_PDF_PAGES}" in text and f"page {MAX_PDF_PAGES + 1}" not in text
    assert text.endswith(f"[Note: only the first {MAX_PDF_PAGES} pages of {MAX_PDF_PAGES + 20} were read]")

    class Short(Reader):
        def __init__(self, stream) -> None:
            self.pages = [Page(1), Page(2)]

    monkeypatch.setattr(pypdf, "PdfReader", Short)
    text, _ = parse_binary_document("short.pdf", b"%PDF")
    assert "[Note" not in text
