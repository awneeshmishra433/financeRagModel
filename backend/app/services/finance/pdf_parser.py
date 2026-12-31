"""PDF parser with pdfplumber tables, camelot fallback, and OCR for scanned files.

Reuses PyMuPDF + pdfplumber logic from financeRagAi/backend/app/ingestion/pdf_parser.py
and adds:
- ``camelot`` fallback (lattice, then stream) when pdfplumber finds zero tables on a page.
- ``pytesseract`` OCR fallback when a PDF page (or image) yields no embedded text.

Optional system/Python dependencies (``pdfplumber``, ``camelot-py``, ``pytesseract`` +
``tesseract`` binary) are imported lazily so the app runs cleanly and logs an explicit
warning instead of failing silently or inventing text when an optional binary is missing.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import fitz  # PyMuPDF

from app.services.finance.html_parser import ParsedProseBlock, ParsedTable, ParsedTableRow

logger = logging.getLogger(__name__)


def _clean_matrix(raw_rows: list[list[object]]) -> list[list[str]]:
    cleaned: list[list[str]] = []
    for row in raw_rows:
        cells = [
            str(c).strip().replace("\n", " ")
            for c in row
            if c is not None and str(c).strip()
        ]
        if cells:
            cleaned.append(cells)
    return cleaned


def ocr_image_bytes(image_bytes: bytes) -> str:
    """Run pytesseract OCR on raw image bytes if pytesseract + tesseract binary exist."""
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "OCR requires pytesseract (and the tesseract system binary), which is not installed."
        ) from exc

    if not shutil.which("tesseract"):
        raise RuntimeError("The 'tesseract' OCR binary is not installed on PATH.")

    with Image.open(io.BytesIO(image_bytes)) as img:
        return pytesseract.image_to_string(img).strip()


class PDFParser:
    """Extracts tables (pdfplumber → camelot) and prose (PyMuPDF → OCR) with page numbers."""

    def _extract_tables_pdfplumber(self, pdf_path: Path) -> tuple[list[ParsedTable], set[int]]:
        tables: list[ParsedTable] = []
        pages_with_tables: set[int] = set()
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber is not installed; skipping pdfplumber table extraction.")
            return tables, pages_with_tables

        table_index = 0
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    page_num = page_idx + 1
                    for raw_table in page.extract_tables() or []:
                        if not raw_table or len(raw_table) < 2:
                            continue
                        cleaned_rows = _clean_matrix(raw_table)
                        if len(cleaned_rows) < 2:
                            continue
                        pages_with_tables.add(page_num)
                        tables.append(
                            ParsedTable(
                                table_index=table_index,
                                section=f"PDF Page {page_num}",
                                title=f"Table on Page {page_num}",
                                unit_note="",
                                column_headers=cleaned_rows[0],
                                rows=[
                                    ParsedTableRow(label=r[0], values=r[1:])
                                    for r in cleaned_rows[1:]
                                ],
                                anchor=f"page-{page_num}-table-{table_index}",
                            )
                        )
                        table_index += 1
        except Exception as exc:
            logger.warning("pdfplumber table extraction error: %s", exc)
        return tables, pages_with_tables

    def _extract_tables_camelot_fallback(
        self, pdf_path: Path, skip_pages: set[int], start_index: int
    ) -> list[ParsedTable]:
        tables: list[ParsedTable] = []
        try:
            import camelot
        except ImportError:
            logger.warning("camelot is not installed; skipping camelot table fallback.")
            return tables

        table_index = start_index
        for flavor in ("lattice", "stream"):
            try:
                found = camelot.read_pdf(str(pdf_path), pages="all", flavor=flavor)
            except Exception as exc:
                logger.warning("camelot (%s) fallback failed: %s", flavor, exc)
                continue
            for item in found:
                page_num = int(getattr(item, "page", 0) or 0)
                if page_num in skip_pages:
                    continue
                matrix = item.df.values.tolist()
                cleaned_rows = _clean_matrix(matrix)
                if len(cleaned_rows) < 2:
                    continue
                skip_pages.add(page_num)
                tables.append(
                    ParsedTable(
                        table_index=table_index,
                        section=f"PDF Page {page_num}",
                        title=f"Table on Page {page_num} (camelot-{flavor})",
                        unit_note="",
                        column_headers=cleaned_rows[0],
                        rows=[
                            ParsedTableRow(label=r[0], values=r[1:]) for r in cleaned_rows[1:]
                        ],
                        anchor=f"page-{page_num}-table-{table_index}",
                    )
                )
                table_index += 1
        return tables

    def parse_pdf(
        self, pdf_path: Path, *, enable_ocr: bool = False
    ) -> tuple[list[ParsedTable], list[ParsedProseBlock]]:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        parsed_tables, pages_with_tables = self._extract_tables_pdfplumber(pdf_path)
        if not parsed_tables:
            parsed_tables.extend(
                self._extract_tables_camelot_fallback(
                    pdf_path, pages_with_tables, start_index=len(parsed_tables)
                )
            )

        parsed_prose: list[ParsedProseBlock] = []
        doc = fitz.open(pdf_path)
        try:
            block_idx = 0
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                text = page.get_text("text").strip()
                used_ocr = False
                if not text and enable_ocr:
                    try:
                        pix = page.get_pixmap(dpi=250)
                        text = ocr_image_bytes(pix.tobytes("png"))
                        used_ocr = bool(text)
                    except RuntimeError as exc:
                        logger.warning("OCR skipped on page %d: %s", page_num, exc)
                for para in (p.strip().replace("\n", " ") for p in text.split("\n\n")):
                    if len(para) < 40:
                        continue
                    section_label = (
                        f"PDF Page {page_num} (Unverified OCR)"
                        if used_ocr
                        else f"PDF Page {page_num}"
                    )
                    para_text = f"[UNVERIFIED OCR] {para}" if used_ocr else para
                    parsed_prose.append(
                        ParsedProseBlock(
                            block_index=block_idx,
                            section=section_label,
                            heading=f"Page {page_num}",
                            text=para_text,
                            anchor=f"page-{page_num}",
                            is_ocr=used_ocr,
                        )
                    )
                    block_idx += 1
        finally:
            doc.close()

        return parsed_tables, parsed_prose
