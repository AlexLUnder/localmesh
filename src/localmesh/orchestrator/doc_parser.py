"""Binary document parsers for PDF (pypdf) and Excel .xlsx (openpyxl) files.

Both have limits (pages, rows): when one cuts the document short, the text ends with a note that says so, so
neither the model nor the person takes part of a file for all of it."""

from __future__ import annotations

import csv
import io
import zipfile
from typing import Any, Literal, Optional

#: pages read from a PDF
MAX_PDF_PAGES = 40
#: rows read from a workbook, all sheets together
MAX_XLSX_ROWS = 5000
#: rows looked at in all (read or only counted, so the coverage can say "5,000 of 7,200"): past this the count stops
#: and the coverage says "more than"
MAX_XLSX_SCAN_ROWS = 200_000
#: uncompressed size of a workbook's parts, all together: above it the workbook is not opened (a zip bomb, or a
#: workbook far past what is read anyway)
MAX_XLSX_UNPACKED_BYTES = 200 * 1024 * 1024


def parse_binary_document(filename: str, raw_bytes: bytes) -> tuple[str, Literal["csv", "document"]]:
    """Extract clean text (for PDF) or CSV text (for XLSX) from binary uploads."""
    text, kind, _coverage = parse_document_coverage(filename, raw_bytes)
    return text, kind


class UnreadableDocument(ValueError):
    """A document with no text to index. `reason` is a stable code: scanned_pdf, encrypted, empty, parse_error."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def parse_document_coverage(
    filename: str, raw_bytes: bytes
) -> tuple[str, Literal["csv", "document"], Optional[dict[str, Any]]]:
    """parse_binary_document, plus what part of the document the text covers when a limit cut it short (None when
    it is all there): `{"pages_read", "pages_total"}` for a PDF, `{"rows_read", "rows_total", "sheets_read",
    "sheets_unread"}` for a workbook. A PDF with no text raises UnreadableDocument("scanned_pdf"), an encrypted one
    "encrypted", one pypdf cannot open "parse_error"; an empty workbook "empty"."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install PDF support with: pip install pypdf") from exc

        pages: list[str] = []
        encrypted = False
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            encrypted = bool(getattr(reader, "is_encrypted", False))
            if encrypted:
                try:
                    reader.decrypt("")  # an empty user password still opens many "protected" PDFs
                except Exception:
                    pass
            total_pages = len(reader.pages)
            for idx, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(f"--- Page {idx} ---\n{text}")
        except Exception as exc:
            if encrypted or "Decrypt" in type(exc).__name__:
                raise UnreadableDocument("encrypted", "This PDF is encrypted.") from exc
            raise UnreadableDocument("parse_error", f"This PDF could not be read ({type(exc).__name__}).") from exc
        extracted = "\n\n".join(pages).strip()
        if not extracted:
            raise UnreadableDocument("scanned_pdf",
                                     "This PDF contains no extractable text (it may be a scanned image).")
        pdf_cov: Optional[dict[str, Any]] = None
        if total_pages > MAX_PDF_PAGES:
            extracted += f"\n\n[Note: only the first {MAX_PDF_PAGES} pages of {total_pages} were read]"
            pdf_cov = {"pages_read": MAX_PDF_PAGES, "pages_total": total_pages}
        return extracted, "document", pdf_cov

    if lower.endswith(".xlsx"):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Install Excel support with: pip install openpyxl") from exc

        _check_unpacked_size(raw_bytes)
        try:
            wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        except Exception as exc:
            raise UnreadableDocument("parse_error", f"This workbook could not be read ({type(exc).__name__}).") from exc
        try:
            return _workbook_text(wb)
        finally:
            wb.close()

    # Fallback: UTF-8 text
    return raw_bytes.decode("utf-8", errors="replace"), "document", None


def _check_unpacked_size(raw_bytes: bytes) -> None:
    """Refuse a workbook whose parts unpack to more than MAX_XLSX_UNPACKED_BYTES, before it is opened. The sizes are
    the ones the zip declares; zipfile never unpacks a part past its declared size, so they bound what is read."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            unpacked = sum(max(0, info.file_size) for info in zf.infolist())
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise UnreadableDocument("parse_error", f"This workbook could not be read ({type(exc).__name__}).") from exc
    if unpacked > MAX_XLSX_UNPACKED_BYTES:
        raise UnreadableDocument("too_large", f"This workbook unpacks to more than "
                                              f"{MAX_XLSX_UNPACKED_BYTES // (1024 * 1024)} MB: it is not read.")


def _filled(row: Any) -> bool:
    return any(cell is not None and str(cell).strip() != "" for cell in row)


def _workbook_text(wb: Any) -> tuple[str, Literal["csv", "document"], Optional[dict[str, Any]]]:
    """Every sheet with data, within MAX_XLSX_ROWS rows in all. One sheet stays plain CSV (the data tools read it
    as a table); several become one text with a `--- Sheet: name ---` line before each. Rows or sheets left out
    are named in a closing note."""
    sheets: list[tuple[str, list[list[str]]]] = []
    budget = MAX_XLSX_ROWS
    cut_sheet = ""  # the sheet the row budget stopped in
    unread: list[str] = []  # sheets never reached
    rows_left_out = 0  # filled rows past the budget, counted so the coverage can say "5,000 of 7,200"
    seen = 0  # filled rows looked at, read or counted: the count stops at MAX_XLSX_SCAN_ROWS
    count_stopped = False
    for ws in wb.worksheets:
        if count_stopped:  # never looked at: whether it has data is not known, so it is named as not read
            unread.append(ws.title)
            continue
        rows: list[list[str]] = []
        left = 0
        for row in ws.iter_rows(values_only=True):
            if not _filled(row):
                continue
            if seen >= MAX_XLSX_SCAN_ROWS:
                count_stopped = True
                break
            seen += 1
            if budget <= 0:
                left += 1
                continue
            rows.append(["" if cell is None else str(cell) for cell in row])
            budget -= 1
        rows_left_out += left
        if rows:
            sheets.append((ws.title, rows))
            if left:
                cut_sheet = ws.title
        elif left or count_stopped:
            unread.append(ws.title)

    if not sheets:
        raise UnreadableDocument("empty", "The Excel workbook is empty.")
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
    if count_stopped:
        notes.append(f"the workbook has more than {MAX_XLSX_SCAN_ROWS} rows")
    if unread:
        notes.append("sheets not read: " + ", ".join(f"'{t}'" for t in unread))
    if notes:
        note = "[Note: " + "; ".join(notes) + "]"
        # a single quoted field, so a CSV reader sees one cell and not extra columns
        buf2 = io.StringIO()
        csv.writer(buf2, lineterminator="\n").writerow([note])
        text += "\n" + buf2.getvalue().strip()
    coverage: Optional[dict[str, Any]] = None
    if rows_left_out or count_stopped:
        read = sum(len(rows) for _t, rows in sheets)
        coverage = {"rows_read": read, "rows_total": read + rows_left_out,
                    "sheets_read": [t for t, _rows in sheets], "sheets_unread": unread}
        if count_stopped:  # rows_total is a floor: the count stopped there
            coverage["rows_total_more"] = True
    return text, ("document" if several else "csv"), coverage
