"""Metadata-rich filing chunker capped strictly at 256 word pieces per chunk.

Every chunk carries a repeated context header (company, filing, fiscal period,
period end date, section, and table title/units for tables). Tables are never
silently truncated — when a table exceeds ``max_wordpieces`` it splits across
multiple chunks with the full table header repeated on every chunk (and the
metric label repeated if a single wide row must split).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from app.core.config import settings
from app.services.finance.html_parser import ParsedProseBlock, ParsedTable, ParsedTableRow

logger = logging.getLogger(__name__)


@dataclass
class FilingChunkDraft:
    chunk_key: str
    chunk_type: str  # "prose" or "table"
    section: str
    page_or_anchor: str | None
    fiscal_year: int
    fiscal_quarter: int | None
    period_end: date
    text: str
    metadata_json: dict[str, Any]
    token_count: int = 0


def _load_minilm_tokenizer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Callable[[str], int]:
    """Load the exact WordPiece tokenizer used by all-MiniLM-L6-v2."""
    from transformers import AutoTokenizer

    cache_dir = str(settings.MODELS_CACHE_DIR)
    settings.MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

    def count_tokens(text: str) -> int:
        # Include [CLS]/[SEP] special tokens so total sequence fits the model limit.
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

    return count_tokens


class FilingChunker:
    """Chunks parsed SEC tables and prose strictly within ``max_wordpieces`` (default 256)."""

    def __init__(
        self,
        max_wordpieces: int | None = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self.max_wordpieces = max_wordpieces or settings.CHUNK_MAX_WORDPIECES
        self._token_counter = token_counter

    def count_tokens(self, text: str) -> int:
        if self._token_counter is None:
            self._token_counter = _load_minilm_tokenizer()
        return self._token_counter(text)

    @staticmethod
    def _fiscal_label(fiscal_year: int, fiscal_quarter: int | None) -> str:
        return f"FY{fiscal_year} Q{fiscal_quarter}" if fiscal_quarter else f"FY{fiscal_year}"

    def _fit_header(self, lines: list[str], max_header_tokens: int) -> str:
        header = "\n".join(line for line in lines if line).strip()
        if self.count_tokens(header) <= max_header_tokens:
            return header
        # Trim longest metadata line defensively so content always has room.
        trimmed = list(lines)
        while self.count_tokens("\n".join(trimmed)) > max_header_tokens and trimmed:
            longest_idx = max(range(len(trimmed)), key=lambda i: len(trimmed[i]))
            cur = trimmed[longest_idx]
            if len(cur) <= 24:
                break
            trimmed[longest_idx] = cur[: max(16, int(len(cur) * 0.7))].rstrip() + "..."
        return "\n".join(line for line in trimmed if line).strip()

    def _split_long_piece(self, header: str, piece: str) -> list[str]:
        """Split an oversized text piece along sentence/word boundaries, repeating header."""
        words = piece.split()
        if not words:
            return []

        chunks: list[str] = []
        current: list[str] = []

        for word in words:
            candidate_body = " ".join([*current, word])
            candidate = f"{header}\n\n{candidate_body}"
            if self.count_tokens(candidate) <= self.max_wordpieces:
                current.append(word)
                continue

            if current:
                chunks.append(f"{header}\n\n{' '.join(current)}")
                current = []

            # Single word still exceeds budget (e.g. giant unbroken hash/string) — hard slice.
            single = f"{header}\n\n{word}"
            if self.count_tokens(single) <= self.max_wordpieces:
                current = [word]
            else:
                remaining = word
                while remaining:
                    lo, hi = 1, len(remaining)
                    best = 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        if self.count_tokens(f"{header}\n\n{remaining[:mid]}") <= self.max_wordpieces:
                            best = mid
                            lo = mid + 1
                        else:
                            hi = mid - 1
                    chunks.append(f"{header}\n\n{remaining[:best]}")
                    remaining = remaining[best:]

        if current:
            chunks.append(f"{header}\n\n{' '.join(current)}")
        return chunks

    @staticmethod
    def _is_non_monetary_context(metric_label: str, col_header: str, val: str) -> bool:
        """Return True when a cell must NOT get a '$... million' suffix from table units."""
        v = val.strip()
        if not v or not any(ch.isdigit() for ch in v):
            return True  # e.g. "N/A", "—", "-", text labels
        low_v = v.lower()
        if v.endswith("%") or "million" in low_v or "billion" in low_v or "thousand" in low_v:
            return True
        low_lbl = metric_label.lower()
        low_col = col_header.lower()
        if any(tok in low_col for tok in ("%", "change", "margin", "ratio", "bps", "basis point")):
            return True
        return any(
            tok in low_lbl
            for tok in (
                "per share",
                "per diluted share",
                "per basic share",
                "earnings per share",
                "loss per share",
                "eps",
                "weighted-average shares",
                "weighted average shares",
                "number of shares",
                "shares used",
                "diluted shares",
                "basic shares",
                "percent",
                "margin",
                "ratio",
                "basis point",
                "employees",
                "headcount",
                "y/y %",
                "% change",
                "effective tax rate",
            )
        )

    def _format_row_lines(self, table: ParsedTable, row: ParsedTableRow) -> list[str]:
        if not row.values:
            heading_label = row.label
            if "net sales" in heading_label.lower():
                heading_label += " (Revenue)"
            return [f"[{heading_label}]"]

        metric_label = row.label
        if "total net sales" in metric_label.lower():
            metric_label += " (Total Revenue)"
        elif "net sales" in metric_label.lower():
            metric_label += " (Revenue)"

        lines = [f"Metric: {metric_label}"]
        table_in_millions = "million" in table.unit_note.lower()
        for idx, val in enumerate(row.values):
            col_header = table.column_headers[idx] if idx < len(table.column_headers) else f"Col {idx + 1}"
            formatted_val = val
            if table_in_millions and not self._is_non_monetary_context(metric_label, col_header, val):
                if "$" not in val:
                    formatted_val = f"${val} million"
                elif "million" not in val.lower():
                    formatted_val = f"{val} million"
            lines.append(f"  - {col_header}: {formatted_val}")
        return lines

    def _pack_table_blocks(self, header: str, rows: list[ParsedTableRow], table: ParsedTable) -> list[str]:
        chunks: list[str] = []
        current_lines: list[str] = []

        def flush() -> None:
            if current_lines:
                chunks.append(f"{header}\n\n" + "\n".join(current_lines))
                current_lines.clear()

        for row in rows:
            row_lines = self._format_row_lines(table, row)
            candidate_body = "\n".join([*current_lines, *row_lines])
            if self.count_tokens(f"{header}\n\n{candidate_body}") <= self.max_wordpieces:
                current_lines.extend(row_lines)
                continue

            flush()
            # Does this single row fit by itself with the repeated header?
            single_row_text = f"{header}\n\n" + "\n".join(row_lines)
            if self.count_tokens(single_row_text) <= self.max_wordpieces:
                current_lines.extend(row_lines)
                continue

            # Split wide single row across chunks, repeating BOTH header and Metric label.
            metric_head = row_lines[0]
            sub_lines: list[str] = [metric_head]
            for val_line in row_lines[1:]:
                cand = f"{header}\n\n" + "\n".join([*sub_lines, val_line])
                if self.count_tokens(cand) <= self.max_wordpieces:
                    sub_lines.append(val_line)
                else:
                    if len(sub_lines) > 1:
                        chunks.append(f"{header}\n\n" + "\n".join(sub_lines))
                    sub_lines = [metric_head]
                    if self.count_tokens(f"{header}\n\n{metric_head}\n{val_line}") <= self.max_wordpieces:
                        sub_lines.append(val_line)
                    else:
                        chunks.extend(self._split_long_piece(f"{header}\n\n{metric_head}", val_line))
            if len(sub_lines) > 1:
                chunks.append(f"{header}\n\n" + "\n".join(sub_lines))

        flush()
        return chunks

    def chunk_tables(
        self,
        tables: list[ParsedTable],
        *,
        company_name: str,
        ticker: str,
        form: str,
        accession_number: str,
        filing_date: date,
        fiscal_year: int,
        fiscal_quarter: int | None,
        period_end: date,
        source_url: str,
    ) -> list[FilingChunkDraft]:
        drafts: list[FilingChunkDraft] = []
        period_label = self._fiscal_label(fiscal_year, fiscal_quarter)
        max_header_tokens = max(48, self.max_wordpieces // 2)
        seq = 0

        for table in tables:
            if not any(r.values for r in table.rows):
                continue

            unit_line = f"Units: {table.unit_note}" if table.unit_note else "Units: As indicated"
            header = self._fit_header(
                [
                    f"Company: {company_name} ({ticker.upper()})",
                    f"Filing: {form} | {period_label} (period end {period_end.isoformat()}) | Filed {filing_date.isoformat()}",
                    f"Section: {table.section}",
                    f"Table: {table.title}",
                    unit_line,
                ],
                max_header_tokens=max_header_tokens,
            )

            parts = self._pack_table_blocks(header, table.rows, table)
            for part_idx, text in enumerate(parts):
                tok_count = self.count_tokens(text)
                drafts.append(
                    FilingChunkDraft(
                        chunk_key=f"{accession_number}_table_{seq:05d}",
                        chunk_type="table",
                        section=f"{table.section} - {table.title}".strip(" -")[:255],
                        page_or_anchor=table.anchor or f"table-{table.table_index}",
                        fiscal_year=fiscal_year,
                        fiscal_quarter=fiscal_quarter,
                        period_end=period_end,
                        text=text,
                        token_count=tok_count,
                        metadata_json={
                            "ticker": ticker.upper(),
                            "company_name": company_name,
                            "form": form,
                            "accession_number": accession_number,
                            "filing_date": filing_date.isoformat(),
                            "fiscal_period": period_label,
                            "period_end": period_end.isoformat(),
                            "source_url": source_url,
                            "source_ref": f"{company_name} {form} ({period_label}, ended {period_end.isoformat()}), {table.title}",
                            "table_index": table.table_index,
                            "table_part": part_idx,
                            "table_parts_total": len(parts),
                            "token_count": tok_count,
                        },
                    )
                )
                seq += 1

        return drafts

    def chunk_prose(
        self,
        prose_blocks: list[ParsedProseBlock],
        *,
        company_name: str,
        ticker: str,
        form: str,
        accession_number: str,
        filing_date: date,
        fiscal_year: int,
        fiscal_quarter: int | None,
        period_end: date,
        source_url: str,
    ) -> list[FilingChunkDraft]:
        drafts: list[FilingChunkDraft] = []
        period_label = self._fiscal_label(fiscal_year, fiscal_quarter)
        max_header_tokens = max(36, self.max_wordpieces // 3)
        seq = 0

        # Group consecutive prose blocks by (section, heading, is_ocr).
        groups: list[tuple[str, str, str | None, bool, list[str]]] = []
        for block in prose_blocks:
            block_is_ocr = bool(getattr(block, "is_ocr", False))
            if (
                groups
                and groups[-1][0] == block.section
                and groups[-1][1] == block.heading
                and groups[-1][3] == block_is_ocr
            ):
                groups[-1][4].append(block.text)
            else:
                groups.append((block.section, block.heading, block.anchor, block_is_ocr, [block.text]))

        for section, heading, anchor, is_ocr, texts in groups:
            header_lines = [
                f"Company: {company_name} ({ticker.upper()})",
                f"Filing: {form} | {period_label} (period end {period_end.isoformat()})",
                f"Section: {section}",
            ]
            if heading and heading != section:
                header_lines.append(f"Topic: {heading}")
            if is_ocr:
                header_lines.append("Verification: UNVERIFIED OCR (never use for headline figures)")
            header = self._fit_header(header_lines, max_header_tokens=max_header_tokens)

            # Split into sentences first for cleaner chunk boundaries.
            units: list[str] = []
            for para in texts:
                for sent in re.split(r"(?<=[.!?])\s+", para.strip()):
                    if sent.strip():
                        units.append(sent.strip())

            packed: list[str] = []
            cur: list[str] = []
            for unit in units:
                candidate = f"{header}\n\n{' '.join([*cur, unit])}"
                if self.count_tokens(candidate) <= self.max_wordpieces:
                    cur.append(unit)
                else:
                    if cur:
                        packed.append(f"{header}\n\n{' '.join(cur)}")
                        cur = []
                    if self.count_tokens(f"{header}\n\n{unit}") <= self.max_wordpieces:
                        cur.append(unit)
                    else:
                        packed.extend(self._split_long_piece(header, unit))
            if cur:
                packed.append(f"{header}\n\n{' '.join(cur)}")

            for part_idx, text in enumerate(packed):
                tok_count = self.count_tokens(text)
                drafts.append(
                    FilingChunkDraft(
                        chunk_key=f"{accession_number}_prose_{seq:05d}",
                        chunk_type="prose",
                        section=(f"{section} - {heading}".strip(" -") if heading and heading != section else section)[:255],
                        page_or_anchor=anchor or f"prose-{seq}",
                        fiscal_year=fiscal_year,
                        fiscal_quarter=fiscal_quarter,
                        period_end=period_end,
                        text=text,
                        token_count=tok_count,
                        metadata_json={
                            "ticker": ticker.upper(),
                            "company_name": company_name,
                            "form": form,
                            "accession_number": accession_number,
                            "filing_date": filing_date.isoformat(),
                            "fiscal_period": period_label,
                            "period_end": period_end.isoformat(),
                            "source_url": source_url,
                            "source_ref": f"{company_name} {form} ({period_label}, ended {period_end.isoformat()}), {section}",
                            "prose_part": part_idx,
                            "prose_parts_total": len(packed),
                            "token_count": tok_count,
                            "unverified_ocr": is_ocr,
                            "source_method": "ocr_unverified" if is_ocr else "parsed_text",
                        },
                    )
                )
                seq += 1

        return drafts

    def create_chunks(
        self,
        *,
        tables: list[ParsedTable],
        prose_blocks: list[ParsedProseBlock],
        company_name: str,
        ticker: str,
        form: str,
        accession_number: str,
        filing_date: date,
        fiscal_year: int,
        fiscal_quarter: int | None,
        period_end: date,
        source_url: str,
    ) -> list[FilingChunkDraft]:
        common = {
            "company_name": company_name,
            "ticker": ticker,
            "form": form,
            "accession_number": accession_number,
            "filing_date": filing_date,
            "fiscal_year": fiscal_year,
            "fiscal_quarter": fiscal_quarter,
            "period_end": period_end,
            "source_url": source_url,
        }
        table_chunks = self.chunk_tables(tables, **common)
        prose_chunks = self.chunk_prose(prose_blocks, **common)
        all_chunks = table_chunks + prose_chunks

        # Hard invariant: no chunk may ever exceed max_wordpieces.
        for c in all_chunks:
            if c.token_count > self.max_wordpieces:
                raise ValueError(
                    f"Chunk {c.chunk_key} has {c.token_count} word pieces (> {self.max_wordpieces})."
                )
        logger.info(
            "Chunked %s (%s): %d table chunks, %d prose chunks (max_tokens=%d)",
            ticker.upper(),
            accession_number,
            len(table_chunks),
            len(prose_chunks),
            max((c.token_count for c in all_chunks), default=0),
        )
        return all_chunks
