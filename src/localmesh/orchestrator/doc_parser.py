"""Binary document parsers for PDF (pypdf) and Excel .xlsx (openpyxl) files."""

from __future__ import annotations

import csv
import io
from typing import Literal


def parse_binary_document(filename: str, raw_bytes: bytes) -> tuple[str, Literal["csv", "document"]]:
    """Extract clean text (for PDF) or CSV text (for XLSX) from binary uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install PDF support with: pip install pypdf") from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages[:40], start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"--- Page {idx} ---\n{text}")
        extracted = "\n\n".join(pages).strip()
        if not extracted:
            raise ValueError("This PDF contains no extractable text (it may be a scanned image).")
        return extracted, "document"

    if lower.endswith(".xlsx"):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Install Excel support with: pip install openpyxl") from exc

        wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        ws = wb.active
        buf = io.StringIO()
        writer = csv.writer(buf)
        row_count = 0
        for row in ws.iter_rows(values_only=True):
            if any(cell is not None and str(cell).strip() != "" for cell in row):
                writer.writerow(["" if cell is None else str(cell) for cell in row])
                row_count += 1
            if row_count >= 5000:
                break
        wb.close()
        csv_text = buf.getvalue().strip()
        if not csv_text:
            raise ValueError("The Excel workbook is empty.")
        return csv_text, "csv"

    # Fallback: UTF-8 text
    return raw_bytes.decode("utf-8", errors="replace"), "document"
