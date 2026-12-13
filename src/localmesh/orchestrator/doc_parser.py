"""Binary document parsers for PDF (pypdf) and Excel .xlsx (openpyxl) files.

Both have limits (pages, rows): when one cuts the document short, the text ends with a note that says so, so
neither the model nor the person takes part of a file for all of it."""

from __future__ import annotations

import csv
import io
from typing import Any, Literal

#: pages read from a PDF
MAX_PDF_PAGES = 40
#: rows read from a workbook, all sheets together
MAX_XLSX_ROWS = 5000


def parse_binary_document(filename: str, raw_bytes: bytes) -> tuple[str, Literal["csv", "document"]]:
    """Extract clean text (for PDF) or CSV text (for XLSX) from binary uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install PDF support with: pip install pypdf") from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        total_pages = len(reader.pages)
        pages: list[str] = []
        for idx, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"--- Page {idx} ---\n{text}")
        extracted = "\n\n".join(pages).strip()
        if not extracted:
            raise ValueError("This PDF contains no extractable text (it may be a scanned image).")
        if total_pages > MAX_PDF_PAGES:
            extracted += f"\n\n[Note: only the first {MAX_PDF_PAGES} pages of {total_pages} were read]"
        return extracted, "document"

    if lower.endswith(".xlsx"):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Install Excel support with: pip install openpyxl") from exc

        wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        try:
            return _workbook_text(wb)
        finally:
            wb.close()

    # Fallback: UTF-8 text
    return raw_bytes.decode("utf-8", errors="replace"), "document"


def _workbook_text(wb: Any) -> tuple[str, Literal["csv", "document"]]:
    """Every sheet with data, within MAX_XLSX_ROWS rows in all. One sheet stays plain CSV (the data tools read it
    as a table); several become one text with a `--- Sheet: name ---` line before each. Rows or sheets left out
    are named in a closing note."""
    sheets: list[tuple[str, list[list[str]]]] = []
    budget = MAX_XLSX_ROWS
    cut_sheet = ""  # the sheet the row budget stopped in
    unread: list[str] = []  # sheets never reached
    for ws in wb.worksheets:
        if budget <= 0:
            if _has_data(ws):
                unread.append(ws.title)
            continue
        rows: list[list[str]] = []
        for row in ws.iter_rows(values_only=True):
            if not any(cell is not None and str(cell).strip() != "" for cell in row):
                continue
            if budget <= 0:
                cut_sheet = ws.title
                break
            rows.append(["" if cell is None else str(cell) for cell in row])
            budget -= 1
        if rows:
            sheets.append((ws.title, rows))

    if not sheets:
        raise ValueError("The Excel workbook is empty.")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    several = len(sheets) > 1 or bool(unread)
    for idx, (title, rows) in enumerate(sheets):
        if several:
            buf.write(("\n" if idx else "") + f"--- Sheet: {title} ---\n")
        writer.writerows(rows)
    text = buf.getvalue().strip()
    notes = []
    if cut_sheet:
        notes.append(f"only the first {MAX_XLSX_ROWS} rows were read; the rest of sheet '{cut_sheet}' was left out")
    if unread:
        notes.append("sheets not read: " + ", ".join(f"'{t}'" for t in unread))
    if notes:
        note = "[Note: " + "; ".join(notes) + "]"
        # a single quoted field, so a CSV reader sees one cell and not extra columns
        buf2 = io.StringIO()
        csv.writer(buf2, lineterminator="\n").writerow([note])
        text += "\n" + buf2.getvalue().strip()
    return text, ("document" if several else "csv")


def _has_data(ws: Any) -> bool:
    return any(any(cell is not None and str(cell).strip() != "" for cell in row) for row in ws.iter_rows(values_only=True))
