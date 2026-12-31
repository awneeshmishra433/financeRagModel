"""HTML/iXBRL parser for SEC filings (reused from financeRagAi, hardened in Phase 4).

Phase 4 fixes over financeRagAi/backend/app/ingestion/html_parser.py:
- Expands HTML ``colspan`` and ``rowspan`` into a true 2D grid instead of dropping
  empty cells and guessing header ratios (fixes misaligned MSFT and GOOGL columns
  and preserves "Three/Six/Nine Months Ended" labels).
- Detects logical value columns so standalone ``$``, ``(``, ``)``, ``%`` cells stay
  aligned with their exact column headers (including reversed 2022-before-2023 order).
- Captures inline table unit notes (e.g. MSFT "(In millions, except per share amounts)").
- Strips inline-XBRL hidden metadata (``ix:header``, ``ix:hidden``, ``display:none``).
- Extracts dedicated Risk Factors (Item 1A) and MD&A (Item 2 on 10-Q, Item 7 on 10-K)
  sections while skipping Table of Contents links.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

logger = logging.getLogger(__name__)

_HEADER_TIME_KEYWORDS = (
    "three months ended",
    "six months ended",
    "nine months ended",
    "twelve months ended",
    "year ended",
    "months ended",
    "as of",
    "ended",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

_UNIT_NOTE_KEYWORDS = (
    "in millions",
    "in thousands",
    "dollars in millions",
    "dollars in thousands",
    "except per share",
    "share amounts",
)

_STATEMENT_TITLE_KEYWORDS = (
    "CONSOLIDATED STATEMENTS OF",
    "CONDENSED CONSOLIDATED STATEMENTS OF",
    "CONSOLIDATED BALANCE SHEETS",
    "CONDENSED CONSOLIDATED BALANCE SHEETS",
    "INCOME STATEMENTS",
    "STATEMENTS OF INCOME",
    "STATEMENTS OF OPERATIONS",
    "STATEMENTS OF CASH FLOWS",
    "NOTE ",
    "NET SALES BY",
    "GROSS MARGIN",
    "SEGMENT INFORMATION",
)

_SYMBOL_ONLY_RE = re.compile(r"^[\$€£%\(\)\-\u2014\u2013\*†‡\s]+$")
_ITEM_HEADER_RE = re.compile(
    r"^\s*(?:PART\s+[IVX]+\s*[\.\-\u2014\u2013:]?\s*)?ITEM\s+(1A|1B|1C|1|2|3|4|5|6|7A|7|8|9A|9)\s*[\.\-\u2014\u2013:]\s*(.+?)\s*$",
    re.IGNORECASE,
)


@dataclass
class ParsedTableRow:
    label: str
    values: list[str]


@dataclass
class ParsedTable:
    table_index: int
    section: str
    title: str
    unit_note: str
    column_headers: list[str]
    rows: list[ParsedTableRow]
    anchor: str | None = None


@dataclass
class ParsedProseBlock:
    block_index: int
    section: str
    heading: str
    text: str
    anchor: str | None = None
    is_ocr: bool = False


def _safe_span(val: str | list[str] | None) -> int:
    if val is None:
        return 1
    raw = val[0] if isinstance(val, list) else val
    try:
        parsed = int(str(raw).strip())
        return max(1, min(parsed, 100))
    except (ValueError, TypeError):
        return 1


class HTMLFilingParser:
    """Parses SEC HTML/iXBRL filings into aligned tables, prose, and key sections."""

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.replace("\xa0", " ").replace("&nbsp;", " ")
        text = text.replace("\u200b", "")
        return re.sub(r"\s+", " ", text).strip()

    def _cell_text(self, cell: Tag) -> str:
        # Join adjacent inline tags cleanly so "INCOME STA" + "TEMENTS" stays intact.
        return self.clean_text(cell.get_text(" ", strip=True))

    def _expand_table_grid(self, table: Tag) -> tuple[list[list[str]], list[bool]]:
        """Expand ``tr``/``td``/``th`` elements respecting ``colspan`` and ``rowspan``."""
        grid: list[list[str]] = []
        is_th_row: list[bool] = []
        active_rowspans: dict[int, tuple[int, str]] = {}  # col -> (rows_left, text)

        for tr in table.find_all("tr"):
            cells = tr.find_all(["td", "th"], recursive=False)
            if not cells:
                cells = tr.find_all(["td", "th"])
            if not cells and not active_rowspans:
                continue

            row_vals: dict[int, str] = {}
            # Place carried-over rowspans first.
            next_rowspans: dict[int, tuple[int, str]] = {}
            for col, (left, txt) in active_rowspans.items():
                row_vals[col] = txt
                if left > 1:
                    next_rowspans[col] = (left - 1, txt)

            col = 0
            all_th = bool(cells)
            for cell in cells:
                while col in row_vals:
                    col += 1
                if cell.name != "th":
                    all_th = False
                cspan = _safe_span(cell.get("colspan"))
                rspan = _safe_span(cell.get("rowspan"))
                txt = self._cell_text(cell)
                for offset in range(cspan):
                    # Store text only in first cell of a colspan? For row alignment,
                    # store text once at col and "" in spanned continuation OR tag separately.
                    row_vals[col + offset] = txt if offset == 0 else ""
                    if rspan > 1:
                        next_rowspans[col + offset] = (rspan - 1, txt if offset == 0 else "")
                col += cspan

            active_rowspans = next_rowspans
            if row_vals:
                width = max(row_vals) + 1
                row_list = [row_vals.get(c, "") for c in range(width)]
                # Keep non-empty rows only (spacer rows have no content).
                if any(row_list):
                    grid.append(row_list)
                    is_th_row.append(all_th)

        if not grid:
            return [], []

        max_w = max(len(r) for r in grid)
        normalized = [r + [""] * (max_w - len(r)) for r in grid]
        return normalized, is_th_row

    def _expand_header_spans(self, table: Tag) -> list[list[tuple[int, int, str]]]:
        """Return per-row list of ``(col_start, col_end_excl, text)`` spans for header merging."""
        rows_spans: list[list[tuple[int, int, str]]] = []
        active_rowspans: dict[int, tuple[int, int, str]] = {}  # col_start -> (rows_left, col_end, text)

        for tr in table.find_all("tr"):
            cells = tr.find_all(["td", "th"], recursive=False)
            if not cells:
                cells = tr.find_all(["td", "th"])
            occupied: set[int] = set()
            spans: list[tuple[int, int, str]] = []
            next_rowspans: dict[int, tuple[int, int, str]] = {}

            for cs, (left, ce, txt) in active_rowspans.items():
                spans.append((cs, ce, txt))
                occupied.update(range(cs, ce))
                if left > 1:
                    next_rowspans[cs] = (left - 1, ce, txt)

            col = 0
            for cell in cells:
                while col in occupied:
                    col += 1
                cspan = _safe_span(cell.get("colspan"))
                rspan = _safe_span(cell.get("rowspan"))
                txt = self._cell_text(cell)
                spans.append((col, col + cspan, txt))
                occupied.update(range(col, col + cspan))
                if rspan > 1:
                    next_rowspans[col] = (rspan - 1, col + cspan, txt)
                col += cspan

            active_rowspans = next_rowspans
            if any(t for _, _, t in spans):
                spans.sort(key=lambda s: s[0])
                rows_spans.append(spans)
        return rows_spans

    def _looks_like_header_row(self, spans: list[tuple[int, int, str]]) -> bool:
        texts = [t for _, _, t in spans if t]
        if not texts:
            return True
        joined = " ".join(texts).lower()

        # Pure unit-note row inside header (e.g., MSFT row 1).
        if len(texts) == 1 and any(u in joined for u in _UNIT_NOTE_KEYWORDS):
            return True

        # Check if any cell beyond the label looks like a financial data value (comma number or $number).
        # Years (1990-2099) are allowed in header rows!
        has_header_date = any(kw in joined for kw in _HEADER_TIME_KEYWORDS) or bool(
            re.search(r"\b20\d{2}\b", joined)
        )
        non_year_numbers = 0
        for _, _, t in spans[1:]:
            if not t:
                continue
            if re.fullmatch(r"\(?20\d{2}\)?", t.strip()):
                continue
            if re.search(r"\d{1,3}(?:,\d{3})+|\$\s*\d|\d+\.\d+%", t):
                non_year_numbers += 1
        if non_year_numbers > 0:
            return False
        return has_header_date

    def _detect_value_groups(
        self,
        data_rows: list[list[tuple[int, int, str]]],
        label_end_col: int,
    ) -> list[tuple[int, int]]:
        """Group adjacent numeric columns (attaching nearby ``$``, ``%``, ``)`` symbols)."""
        # Track which grid columns hold digits vs only symbols/blanks in data rows.
        num_cols: set[int] = set()
        max_col = label_end_col
        for spans in data_rows:
            for cs, ce, txt in spans:
                max_col = max(max_col, ce)
                if cs >= label_end_col and txt and re.search(r"\d", txt):
                    # Use the start col of the cell holding digits as anchor.
                    num_cols.add(cs)

        if not num_cols:
            return []

        sorted_anchors = sorted(num_cols)
        # Merge anchors only if they overlap inside the exact same data cell interval (rare).
        # Usually each anchor represents one numeric column!
        groups: list[tuple[int, int]] = []
        for idx, anchor in enumerate(sorted_anchors):
            # Include any symbol cell immediately left (e.g. '$') up to prev anchor's end,
            # and any symbol cell immediately right (e.g. '%', ')') before next anchor.
            left_bound = label_end_col if idx == 0 else sorted_anchors[idx - 1] + 1
            right_bound = max_col if idx + 1 == len(sorted_anchors) else sorted_anchors[idx + 1]
            # Tighten left_bound so it starts right at anchor or one column left if '$' lives there.
            g_start = anchor
            g_end = anchor + 1
            for spans in data_rows:
                for cs, ce, txt in spans:
                    if not txt:
                        continue
                    if cs == anchor:
                        g_end = max(g_end, ce)
                    elif left_bound <= cs < anchor and _SYMBOL_ONLY_RE.match(txt) and txt.strip() in {"$", "(", "€", "£"}:
                        g_start = min(g_start, cs)
                    elif anchor < cs < right_bound and _SYMBOL_ONLY_RE.match(txt) and txt.strip() in {"%", ")"}:
                        g_end = max(g_end, ce)
            groups.append((g_start, g_end))

        # Merge overlapping value intervals (e.g. a colspan=2 number cell spanning a '$' + num sub-column).
        merged: list[tuple[int, int]] = []
        for gs, ge in sorted(groups):
            if merged and gs < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], ge))
            else:
                merged.append((gs, ge))
        return merged

    def _assemble_value_from_group(
        self, spans: list[tuple[int, int, str]], g_start: int, g_end: int
    ) -> str:
        parts = [txt for cs, ce, txt in spans if txt and cs < g_end and ce > g_start]
        if not parts:
            return ""
        joined = " ".join(parts)
        joined = re.sub(r"\$\s+", "$", joined)
        joined = re.sub(r"\s+%", "%", joined)
        joined = re.sub(r"\(\s+", "(", joined)
        joined = re.sub(r"\s+\)", ")", joined)
        return joined.strip()

    def _assemble_column_headers(
        self,
        header_rows: list[list[tuple[int, int, str]]],
        groups: list[tuple[int, int]],
    ) -> list[str]:
        headers: list[str] = []
        for g_start, g_end in groups:
            parts: list[str] = []
            for spans in header_rows:
                non_empty = [
                    (cs, ce, re.sub(r"\s+", " ", txt).strip())
                    for cs, ce, txt in spans
                    if txt and not (cs == 0 and any(u in txt.lower() for u in _UNIT_NOTE_KEYWORDS))
                ]
                # If a header row contains a single non-year period cell (e.g. AMZN/GOOGL Q1 where
                # colspan stops over the first year column instead of covering both), apply it to all columns.
                single_row_period = ""
                if len(non_empty) == 1:
                    _, _, only_txt = non_empty[0]
                    only_low = only_txt.lower()
                    if (
                        any(kw in only_low for kw in _HEADER_TIME_KEYWORDS)
                        and not re.fullmatch(r"\(?20\d{2}\)?", only_txt)
                    ):
                        single_row_period = only_txt

                row_period_prefix = ""
                if single_row_period:
                    if single_row_period not in parts:
                        parts.append(single_row_period)
                    continue
                for cs, ce, clean in non_empty:
                    low = clean.lower()
                    # MSFT Q1 puts "Three Months Ended September 30," in column 0 on the same row as the years.
                    if cs == 0 and any(kw in low for kw in _HEADER_TIME_KEYWORDS):
                        row_period_prefix = clean
                        continue
                    if cs < g_end and ce > g_start and clean and (not parts or parts[-1] != clean):
                        parts.append(clean)
                if row_period_prefix and row_period_prefix not in parts:
                    parts.insert(0, row_period_prefix)
            header_text = " ".join(parts)
            # Tidy ", 2023" / "March 31, 2023" spacing cleanly.
            header_text = re.sub(r"\s+,", ",", header_text)
            headers.append(header_text.strip() or f"Col {len(headers) + 1}")
        return headers

    def _extract_table_context(self, table: Tag) -> tuple[str, str, str]:
        section = "Financial Information"
        title = ""
        unit_note = ""

        curr: Tag | None = table
        for _ in range(50):
            curr = curr.find_previous()
            if not curr:
                break
            # Collapse split inline spans cleanly without inserting mid-word spaces.
            txt = self.clean_text(curr.get_text("", strip=True))
            if not txt:
                continue

            if not unit_note and any(u in txt.lower() for u in _UNIT_NOTE_KEYWORDS) and len(txt) < 250:
                unit_note = txt

            if not title and any(st in txt.upper() for st in _STATEMENT_TITLE_KEYWORDS) and len(txt) < 180:
                title = txt

            if (
                any(
                    item in txt.upper()
                    for item in ["PART I", "PART II", "ITEM 1.", "ITEM 1A.", "ITEM 2.", "ITEM 3.", "ITEM 4.", "ITEM 7."]
                )
                and len(txt) < 120
            ):
                section = txt
                if title:
                    break

        return section, title, unit_note

    def _parse_single_table(self, idx: int, table: Tag) -> ParsedTable | None:
        rows_spans = self._expand_header_spans(table)
        if len(rows_spans) < 2:
            return None

        # Quick numeric check (skip pure layout tables).
        has_num = any(re.search(r"\d", txt) for r in rows_spans for _, _, txt in r[1:])
        if not has_num:
            return None

        header_rows: list[list[tuple[int, int, str]]] = []
        data_rows: list[list[tuple[int, int, str]]] = []
        inline_unit_note = ""
        in_headers = True

        for spans in rows_spans:
            if in_headers and self._looks_like_header_row(spans):
                # Capture inline unit notes (e.g. MSFT "(In millions, except per share amounts)").
                first_txt = spans[0][2] if spans else ""
                if first_txt and any(u in first_txt.lower() for u in _UNIT_NOTE_KEYWORDS) and len(first_txt) < 200:
                    inline_unit_note = first_txt
                header_rows.append(spans)
            else:
                in_headers = False
                data_rows.append(spans)

        if not data_rows:
            return None

        # Determine where the row-label column ends (smallest first non-empty numeric column).
        # Fall back to first cell end when a table has only text or unusual formatting.
        label_end_candidates = [
            cs
            for spans in data_rows
            for cs, _, txt in spans
            if cs > 0 and txt and (re.search(r"\d", txt) or txt.strip() in {"$", "€", "£"})
        ]
        if not label_end_candidates:
            return None
        label_end_col = min(label_end_candidates)

        groups = self._detect_value_groups(data_rows, label_end_col)
        if not groups:
            return None

        column_headers = self._assemble_column_headers(header_rows, groups)
        parsed_rows: list[ParsedTableRow] = []

        for spans in data_rows:
            label_parts = [txt for cs, _, txt in spans if cs < label_end_col and txt]
            label = self.clean_text(" ".join(label_parts))
            values = [self._assemble_value_from_group(spans, gs, ge) for gs, ge in groups]
            if not label and not any(values):
                continue
            # If row is a subheading (label with no values), keep values=[].
            if not any(values):
                parsed_rows.append(ParsedTableRow(label=label, values=[]))
            else:
                parsed_rows.append(ParsedTableRow(label=label, values=values))

        if not any(r.values for r in parsed_rows):
            return None

        section, title, ctx_unit_note = self._extract_table_context(table)
        unit_note = inline_unit_note or ctx_unit_note
        anchor = table.get("id")

        return ParsedTable(
            table_index=idx,
            section=section,
            title=title or f"Financial Table {idx}",
            unit_note=unit_note,
            column_headers=column_headers,
            rows=parsed_rows,
            anchor=str(anchor) if anchor else f"table-{idx}",
        )

    def parse_tables(self, soup: BeautifulSoup) -> list[ParsedTable]:
        parsed_tables: list[ParsedTable] = []
        for idx, table in enumerate(soup.find_all("table")):
            parsed = self._parse_single_table(idx, table)
            if parsed is not None:
                parsed_tables.append(parsed)
        return parsed_tables

    def _strip_non_content(self, soup: BeautifulSoup) -> None:
        # Preserve small non-TOC layout tables used by issuers like AMZN for "Item 1A. Risk Factors" headers.
        for tbl in list(soup.find_all("table")):
            rows = tbl.find_all("tr")
            if len(rows) <= 2 and not tbl.find("a", href=re.compile(r"^#")):
                txt = self.clean_text(tbl.get_text(" ", strip=True))
                if (
                    txt
                    and len(txt) < 160
                    and _ITEM_HEADER_RE.match(txt)
                    and not re.search(r"\b\d{1,3}$", txt)
                ):
                    p_tag = soup.new_tag("p")
                    p_tag.string = txt
                    tbl.replace_with(p_tag)
                    continue
            tbl.extract()
        for element in soup(["script", "style"]):
            element.extract()
        for tag in list(soup.find_all(True)):
            name = (tag.name or "").lower()
            if name.startswith("ix:") and name.split(":", 1)[1] in {
                "header",
                "hidden",
                "references",
                "resources",
            }:
                tag.decompose()
                continue
            if tag.attrs is None:
                continue
            style = str(tag.get("style", "")).replace(" ", "").lower()
            if "display:none" in style or "visibility:hidden" in style:
                tag.decompose()

    def parse_prose(self, soup: BeautifulSoup) -> list[ParsedProseBlock]:
        prose_blocks: list[ParsedProseBlock] = []
        self._strip_non_content(soup)

        current_section = "General Filing Information"
        current_heading = ""
        block_idx = 0

        for el in soup.find_all(["p", "div", "h1", "h2", "h3", "h4"]):
            # Skip wrapper divs that contain child blocks so paragraphs aren't duplicated.
            if el.name == "div" and el.find(["p", "div", "h1", "h2", "h3", "h4"]):
                continue
            txt = self.clean_text(el.get_text(" ", strip=True))
            if not txt:
                continue

            item_match = _ITEM_HEADER_RE.match(txt)
            if item_match and len(txt) < 160 and not re.search(r"\b\d{1,3}$", txt):
                current_section = f"Item {item_match.group(1).upper()}. {item_match.group(2).strip()}"
                current_heading = current_section
                continue

            if len(txt) < 40:
                if el.name in ["h1", "h2", "h3", "h4"] or txt.isupper():
                    current_heading = txt
                continue

            if el.name in ["h1", "h2", "h3", "h4"] or (len(txt) < 100 and txt.isupper()):
                current_heading = txt
                continue

            anchor = el.get("id")
            prose_blocks.append(
                ParsedProseBlock(
                    block_index=block_idx,
                    section=current_section,
                    heading=current_heading,
                    text=txt,
                    anchor=str(anchor) if anchor else f"prose-{block_idx}",
                )
            )
            block_idx += 1

        return prose_blocks

    def extract_key_sections(
        self, html_content: str, *, form_type: str | None = None
    ) -> dict[str, list[ParsedProseBlock]]:
        """Extract Risk Factors (Item 1A) and MD&A (Item 2 on 10-Q, Item 7 on 10-K).

        On Form 10-K, Item 2 is Properties — never misclassify Item 2. Properties as MD&A.
        """
        _, prose = self.parse(html_content)
        risk_factors: list[ParsedProseBlock] = []
        mda: list[ParsedProseBlock] = []
        is_10k = (form_type or "").upper() == "10-K"

        for block in prose:
            sec_upper = block.section.upper()
            if sec_upper.startswith("ITEM 1A.") or "RISK FACTOR" in sec_upper:
                risk_factors.append(block)
            elif (
                sec_upper.startswith("ITEM 7.")
                or "MANAGEMENT'S DISCUSSION" in sec_upper
                or "MANAGEMENTS DISCUSSION" in sec_upper
                or "MD&A" in sec_upper
                or (not is_10k and sec_upper.startswith("ITEM 2.") and "PROPERT" not in sec_upper)
            ):
                mda.append(block)

        return {"risk_factors": risk_factors, "mda": mda}

    def parse(self, html_content: str) -> tuple[list[ParsedTable], list[ParsedProseBlock]]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
            soup = BeautifulSoup(html_content, "lxml")
        tables = self.parse_tables(soup)
        prose = self.parse_prose(soup)
        return tables, prose
