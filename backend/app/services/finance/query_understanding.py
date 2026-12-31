"""Intent classification, query rewriting, and temporal period resolution.

Reuses and fixes ``financeRagAi/backend/app/retrieval/temporal_parser.py``:
- Removes hardcoded ``Q1 2023..Q3 2023`` fallbacks.
- Supports ``FY YYYY`` (including Q4), ``trailing twelve months`` / ``TTM``,
  ``recent`` / ``latest``, and ``last N quarters``.
- Validates every requested period strictly against the actual ``filings``
  table for each company and explicitly reports ``missing_periods`` without
  falling back to other periods.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

IntentType = Literal["lookup", "trend", "comparison", "risk", "sentiment"]

QUARTER_PHRASE_MAP: dict[str, int] = {
    "q1": 1,
    "first quarter": 1,
    "1st quarter": 1,
    "q2": 2,
    "second quarter": 2,
    "2nd quarter": 2,
    "q3": 3,
    "third quarter": 3,
    "3rd quarter": 3,
    "q4": 4,
    "fourth quarter": 4,
    "4th quarter": 4,
}

_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("revenue", "net sales", "total revenue", "total net sales"),
    ("eps", "earnings per share"),
    ("operating income", "income from operations"),
    ("gross margin", "gross profit"),
    ("net income", "net earnings"),
    ("r&d", "research and development"),
    ("capex", "capital expenditures"),
    ("free cash flow", "operating cash flow"),
)

_RISK_TERMS = (
    "risk",
    "risk factor",
    "litigation",
    "lawsuit",
    "antitrust",
    "regulatory",
    "headwind",
    "uncertainty",
    "tariff",
    "cybersecurity",
    "competition",
    "supply chain",
    "concentration",
)
_SENTIMENT_TERMS = (
    "sentiment",
    "tone",
    "outlook",
    "guidance",
    "optimistic",
    "cautious",
    "pessimistic",
    "commentary",
    "confidence",
    "management view",
    "news",
)
_COMPARISON_TERMS = (
    "compare",
    "comparison",
    "versus",
    " vs ",
    "vs.",
    "better than",
    "higher than",
    "lower than",
    "difference between",
    "outperform",
    "relative to",
    "peer",
)
_TREND_TERMS = (
    "trend",
    "over time",
    "trajectory",
    "growth",
    "yoy",
    "year over year",
    "year-over-year",
    "qoq",
    "quarter over quarter",
    "sequential",
    "last ",
    "past ",
    "history",
    "progression",
    "change from",
)


@dataclass(frozen=True)
class FiscalPeriodRef:
    """Normalized fiscal period reference (e.g. FY2023 Q4 or FY2023 annual)."""

    fiscal_year: int
    fiscal_quarter: int | None  # None represents full fiscal year (10-K)

    @property
    def label(self) -> str:
        if self.fiscal_quarter is None:
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year} Q{self.fiscal_quarter}"

    def sort_key(self) -> tuple[int, int]:
        return (self.fiscal_year, self.fiscal_quarter if self.fiscal_quarter is not None else 5)


@dataclass
class TemporalResolution:
    """Outcome of checking requested periods against a company's indexed filings."""

    requested: list[FiscalPeriodRef] = field(default_factory=list)
    available_matched: list[FiscalPeriodRef] = field(default_factory=list)
    missing: list[FiscalPeriodRef] = field(default_factory=list)
    is_ttm: bool = False
    is_recent: bool = False
    last_n_quarters: int | None = None
    explicit_year_range: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_explicit_filter(self) -> bool:
        return bool(self.requested or self.is_ttm or self.last_n_quarters or self.is_recent)


def classify_intent(question: str, *, entity_count: int = 1) -> IntentType:
    """Classify a financial question into lookup, trend, comparison, risk, or sentiment."""
    q = f" {question.lower()} "
    if entity_count >= 2 or any(t in q for t in _COMPARISON_TERMS):
        return "comparison"
    if any(t in q for t in _RISK_TERMS):
        return "risk"
    if any(t in q for t in _SENTIMENT_TERMS):
        return "sentiment"
    if (
        any(t in q for t in _TREND_TERMS)
        or re.search(r"\b(?:last|past)\s+\d+\s+quarters?\b", q)
        or re.search(r"\b(?:ttm|trailing\s+(?:twelve|12)\s+months?)\b", q)
    ):
        return "trend"
    return "lookup"


def rewrite_query_for_fts(question: str) -> str:
    """Expand common financial synonyms for PostgreSQL full-text keyword search."""
    q_lower = question.lower()
    expansions: list[str] = []
    for group in _SYNONYM_GROUPS:
        if any(re.search(rf"\b{re.escape(term)}\b", q_lower) for term in group):
            for term in group:
                if term not in q_lower and term not in expansions:
                    expansions.append(term)
    if expansions:
        return f"{question} {' '.join(expansions)}"
    return question


_FINANCE_ROUTING_TERMS = (
    "revenue", "net sales", "net income", "operating income", "gross profit",
    "gross margin", "operating margin", "net margin", "earnings", "eps",
    "earnings per share", "cash flow", "balance sheet", "income statement",
    "10-k", "10-q", "8-k", "sec filing", "xbrl", "edgar", "fiscal",
    "quarter", "q1", "q2", "q3", "q4", "fy20", "ttm", "trailing twelve",
    "risk factor", "md&a", "dividend", "buyback", "guidance", "outlook",
    "capex", "r&d", "ebitda", "assets", "liabilities", "debt", "equity",
    "aapl", "msft", "googl", "goog", "amzn", "meta", "apple", "microsoft",
    "alphabet", "google", "amazon", "facebook", "nvidia", "nvda", "tesla",
    "tsla", "zephyr", "compare",
)


def is_financial_research_question(message: str) -> bool:
    """Return True when a chat message asks a public-company/SEC financial question.

    Used by ``AgentSession`` to deterministically route financial questions through
    our grounded retrieval + XBRL + Phase 6 verification pipeline rather than model memory.
    """
    q = message.strip().lower()
    if not q:
        return False
    return any(re.search(rf"\b{re.escape(term)}\b", q) for term in _FINANCE_ROUTING_TERMS) or bool(
        re.search(r"\b(?:10-[kq]|8-k|fy\s*'?\d{2,4}|q[1-4]\s*20\d{2})\b", q)
    )


_UPLOAD_REF_TERMS = (
    "uploaded", "upload", "attached", "attachment", "this pdf", "that pdf", "the pdf",
    "this document", "that document", "the document", "this file", "that file", "the file",
    "this transcript", "that transcript", "the transcript", "summarize this", "summarise this",
    "summarize the", "summarise the", "from the pdf", "in the pdf", "in this pdf",
    "in that pdf", "from the doc", "in the doc", "from my file", "in my file",
)

_KNOWN_SEC_MENTIONS_RE = re.compile(
    r"\b(?:aapl|msft|googl|goog|amzn|meta|apple|microsoft|alphabet|google|amazon|facebook|10-[kq]|8-k|sec|edgar|xbrl)\b",
    re.IGNORECASE,
)


def is_uploaded_file_question(
    message: str,
    *,
    has_attached_files: bool = False,
    conversation_has_files: bool = False,
) -> bool:
    """Return True when a question refers to a user's private uploaded file.

    Uploaded files are strictly private to their owner and must NEVER route through
    the SEC filing pipeline (even if they mention revenue, net income, or margins).
    """
    if has_attached_files:
        return True
    q = message.strip().lower()
    if any(term in q for term in _UPLOAD_REF_TERMS):
        return True
    return bool(conversation_has_files and not _KNOWN_SEC_MENTIONS_RE.search(q))


_FOLLOWUP_TRIGGER_RE = re.compile(
    r"^(?:what|how)\s+about\b|^(?:and|also|now)\b|^(?:q[1-4]|fy\s*'?\d{2,4}|20\d{2})\b|"
    r"\b(?:same\s+period|previous\s+quarter|next\s+quarter|prior\s+year|that\s+quarter|that\s+company)\b",
    re.IGNORECASE,
)


def resolve_followup_question(
    message: str,
    history: list[dict[str, str]],
) -> tuple[str, str | None]:
    """Expand short elliptical follow-ups (e.g. 'What about Q2?') using prior user turns.

    Returns ``(effective_question, context_note_or_None)``.
    """
    q = message.strip()
    if not q or not history:
        return q, None

    # Only expand when the current message looks like a follow-up OR omits a company mention.
    has_company = bool(_KNOWN_SEC_MENTIONS_RE.search(q))
    has_metric = bool(
        re.search(
            r"\b(?:revenue|sales|net income|operating income|gross profit|margin|eps|earnings|profit|risk)\b",
            q,
            re.IGNORECASE,
        )
    )
    has_year = bool(re.search(r"\b20\d{2}\b", q))

    if has_company and has_metric:
        return q, None
    if not _FOLLOWUP_TRIGGER_RE.search(q) and len(q.split()) > 6:
        return q, None

    # Walk backwards through recent user turns to recover entity, metric, and year.
    prev_user_turns = [m["content"] for m in reversed(history) if m.get("role") == "user" and m.get("content")]
    prev_company = None
    prev_metric = None
    prev_year = None
    for prev in prev_user_turns[:4]:
        if prev_company is None:
            mc = _KNOWN_SEC_MENTIONS_RE.search(prev)
            if mc and mc.group(0).lower() not in ("10-k", "10-q", "8-k", "sec", "edgar", "xbrl"):
                prev_company = mc.group(0)
        if prev_metric is None:
            mm = re.search(
                r"\b(revenue|net sales|net income|operating income|gross profit|gross margin|operating margin|net margin|diluted eps|eps|earnings per share|risk factors?)\b",
                prev,
                re.IGNORECASE,
            )
            if mm:
                prev_metric = mm.group(1)
        if prev_year is None:
            my = re.search(r"\b(20\d{2})\b", prev)
            if my:
                prev_year = my.group(1)

    if not prev_company and not prev_metric:
        return q, None

    extras: list[str] = []
    if not has_company and prev_company:
        extras.append(prev_company)
    if not has_metric and prev_metric:
        extras.append(prev_metric)
    if not has_year and prev_year and re.search(r"\bq[1-4]\b", q, re.IGNORECASE):
        extras.append(prev_year)

    if not extras:
        return q, None

    expanded = f"{q} (Context from previous question: {' '.join(extras)})"
    note = f"Follow-up context carried forward: {' '.join(extras)}"
    return expanded, note


def _month_name_to_num(name: str) -> int | None:
    months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    return months.get(name.strip().lower())


def calendar_date_to_fiscal_period(
    target_date: date, fiscal_year_end: str | None
) -> FiscalPeriodRef:
    """Map a period-end date to a company's fiscal year and quarter using FYE (MMDD).

    Handles 52/53-week fiscal calendars (e.g. Apple) where a quarter end can spill
    up to 7 days into the following calendar month (such as April 1 -> Q2 or July 1 -> Q3).
    """
    eff_year = target_date.year
    eff_month = target_date.month
    if target_date.day <= 7:
        eff_month -= 1
        if eff_month == 0:
            eff_month = 12
            eff_year -= 1

    if not fiscal_year_end or len(fiscal_year_end) != 4 or not fiscal_year_end.isdigit():
        fq = (eff_month - 1) // 3 + 1
        return FiscalPeriodRef(fiscal_year=eff_year, fiscal_quarter=fq)

    fye_month = int(fiscal_year_end[:2])
    fy = eff_year if eff_month <= fye_month else eff_year + 1
    # Offset in months after the start of the fiscal year (0..11).
    months_into_fy = (eff_month - (fye_month % 12) - 1) % 12
    fq = months_into_fy // 3 + 1
    return FiscalPeriodRef(fiscal_year=fy, fiscal_quarter=fq)


class TemporalParser:
    """Extracts and validates temporal/fiscal-period references against indexed filings."""

    def extract_requested_periods(
        self,
        query: str,
        *,
        fiscal_year_end: str | None = None,
    ) -> TemporalResolution:
        """Parse period intent from a natural-language question without inventing missing data."""
        q_lower = query.lower()
        res = TemporalResolution()

        # 1. Trailing twelve months (TTM)
        if re.search(r"\b(?:ttm|trailing\s+(?:twelve|12)\s+months?|ltm|last\s+(?:twelve|12)\s+months?)\b", q_lower):
            res.is_ttm = True
            res.last_n_quarters = 4

        # 2. "last N quarters" / "past N quarters"
        m_last = re.search(r"\b(?:last|past)\s+(\d+)\s+quarters?\b", q_lower)
        if m_last:
            n = int(m_last.group(1))
            if n > 0:
                res.last_n_quarters = n

        # 3. "recent" / "latest" / "most recent"
        if re.search(r"\b(?:most\s+recent|latest|recently|recent\s+quarter|current\s+quarter)\b", q_lower):
            res.is_recent = True

        seen: set[FiscalPeriodRef] = set()

        def _add(ref: FiscalPeriodRef) -> None:
            if ref not in seen:
                seen.add(ref)
                res.requested.append(ref)

        # 4. Explicit quarter + year: "Q3 2023", "FY2023 Q3", "FY23 Q4", "2023 Q2"
        for m in re.finditer(r"\bfy\s*'?(\d{2,4})\s*(q[1-4])\b", q_lower):
            yr = int(m.group(1))
            yr = yr + 2000 if yr < 100 else yr
            fq = int(m.group(2)[1])
            _add(FiscalPeriodRef(fiscal_year=yr, fiscal_quarter=fq))

        for m in re.finditer(r"\b(q[1-4])\s*(?:of\s+)?(?:fy\s*'?)?(20\d{2})\b", q_lower):
            fq = int(m.group(1)[1])
            yr = int(m.group(2))
            _add(FiscalPeriodRef(fiscal_year=yr, fiscal_quarter=fq))

        for m in re.finditer(r"\b(20\d{2})\s+(q[1-4])\b", q_lower):
            yr = int(m.group(1))
            fq = int(m.group(2)[1])
            _add(FiscalPeriodRef(fiscal_year=yr, fiscal_quarter=fq))

        # 5. Phrase quarter + year: "third quarter of 2023", "4th quarter FY2022"
        for phrase, fq in QUARTER_PHRASE_MAP.items():
            if len(phrase) == 2:
                continue  # handled above
            pat = rf"\b{re.escape(phrase)}\s+(?:of\s+)?(?:fy\s*'?)?(20\d{2})\b"
            for yr_str in re.findall(pat, q_lower):
                _add(FiscalPeriodRef(fiscal_year=int(yr_str), fiscal_quarter=fq))

        # 6. Explicit quarter-end month + year (e.g. "ended June 30, 2023", "September 2022 quarter")
        if fiscal_year_end and len(fiscal_year_end) == 4:
            for m in re.finditer(
                r"\b(?:ended|ending|quarter\s+ended|period\s+ended)?\s*"
                r"(january|february|march|april|may|june|july|august|september|october|november|december)"
                r"\s+(?:(\d{1,2}),?\s+)?(20\d{2})\b",
                q_lower,
            ):
                month = _month_name_to_num(m.group(1))
                day = int(m.group(2)) if m.group(2) else 28
                yr = int(m.group(3))
                if month and day <= 31:
                    try:
                        ref = calendar_date_to_fiscal_period(date(yr, month, min(day, 28)), fiscal_year_end)
                        # Only map if user specifically mentioned period/quarter end or month+day
                        if m.group(2) or "quarter" in q_lower or "ended" in q_lower:
                            _add(ref)
                    except ValueError:
                        pass

        # 7. Full fiscal year: "FY 2023", "FY2022", "fiscal year 2023", "fiscal 2023"
        for m in re.finditer(r"\b(?:fy\s*'?(20\d{2})|fiscal\s+(?:year\s+)?(20\d{2}))\b", q_lower):
            yr = int(m.group(1) or m.group(2))
            # Avoid adding full-year if user already specified a specific quarter for that exact FY
            if not any(r.fiscal_year == yr and r.fiscal_quarter is not None for r in res.requested):
                _add(FiscalPeriodRef(fiscal_year=yr, fiscal_quarter=None))

        # 8. "since YYYY" or "YYYY to YYYY" / "YYYY-YYYY"
        m_range = re.search(r"\b(20\d{2})\s*(?:to|through|-|\u2013)\s*(20\d{2})\b", q_lower)
        if m_range:
            y1, y2 = int(m_range.group(1)), int(m_range.group(2))
            if y1 <= y2 and (y2 - y1) <= 10:
                res.explicit_year_range = (y1, y2)
                for y in range(y1, y2 + 1):
                    if not any(r.fiscal_year == y for r in res.requested):
                        _add(FiscalPeriodRef(fiscal_year=y, fiscal_quarter=None))

        # 9. Standalone 4-digit year (e.g. "Apple revenue in 2023") if nothing more specific matched.
        if not res.requested and not res.last_n_quarters and not res.is_ttm:
            for yr_str in re.findall(r"\b(20\d{2})\b", q_lower):
                _add(FiscalPeriodRef(fiscal_year=int(yr_str), fiscal_quarter=None))

        res.requested.sort(key=lambda r: r.sort_key())
        return res

    def resolve_against_indexed(
        self,
        query: str,
        *,
        indexed_quarters: list[FiscalPeriodRef],
        indexed_annuals: list[FiscalPeriodRef],
        fiscal_year_end: str | None = None,
    ) -> TemporalResolution:
        """Check parsed periods against the company's actual indexed filings.

        Strictly never substitutes a missing requested period with a different period.
        """
        res = self.extract_requested_periods(query, fiscal_year_end=fiscal_year_end)
        q_set = set(indexed_quarters)
        a_set = set(indexed_annuals)
        # Note: a 10-K gives us derived Q4 flow metrics (marked derived), so check availability carefully.
        q_sorted = sorted(q_set, key=lambda r: r.sort_key())
        a_sorted = sorted(a_set, key=lambda r: r.sort_key())

        if res.requested:
            for req in res.requested:
                if req.fiscal_quarter is None:
                    if req in a_set:
                        res.available_matched.append(req)
                    else:
                        # Also match quarters belonging to that fiscal year if no 10-K exists
                        fy_qs = [q for q in q_sorted if q.fiscal_year == req.fiscal_year]
                        if fy_qs:
                            res.available_matched.extend(fy_qs)
                            res.notes.append(
                                f"{req.label} 10-K is not indexed; only quarterly filings "
                                f"{', '.join(q.label for q in fy_qs)} are available."
                            )
                        else:
                            res.missing.append(req)
                else:
                    if req in q_set:
                        res.available_matched.append(req)
                    elif req.fiscal_quarter == 4 and FiscalPeriodRef(req.fiscal_year, None) in a_set:
                        # Derived Q4 is backed by the 10-K + Q3 10-Q.
                        res.available_matched.append(req)
                        res.notes.append(
                            f"{req.label} is not a standalone 10-Q; additive flow metrics are "
                            f"derived from the FY{req.fiscal_year} 10-K minus 9M Q3 10-Q (labeled derived)."
                        )
                    else:
                        res.missing.append(req)
        elif res.is_ttm:
            if len(q_sorted) >= 4:
                res.available_matched = q_sorted[-4:]
                res.notes.append(
                    f"TTM computed from latest 4 indexed quarters: "
                    f"{', '.join(p.label for p in res.available_matched)}."
                )
            elif a_sorted:
                res.available_matched = [a_sorted[-1]]
                res.notes.append(
                    f"Fewer than 4 standalone quarters indexed; using latest annual 10-K {a_sorted[-1].label}."
                )
            else:
                res.notes.append("Insufficient indexed quarters to compute trailing twelve months.")
        elif res.last_n_quarters:
            n = res.last_n_quarters
            if q_sorted:
                res.available_matched = q_sorted[-n:]
                if len(q_sorted) < n:
                    res.notes.append(
                        f"Only {len(q_sorted)} quarters are indexed (requested last {n})."
                    )
            else:
                res.notes.append(f"No quarters are indexed to fulfill 'last {n} quarters'.")
        elif res.is_recent:
            if q_sorted:
                res.available_matched = [q_sorted[-1]]
                res.notes.append(f"Most recent indexed quarter is {q_sorted[-1].label}.")
            elif a_sorted:
                res.available_matched = [a_sorted[-1]]
                res.notes.append(f"Most recent indexed filing is {a_sorted[-1].label} 10-K.")

        # Deduplicate preserving chronological order
        dedup: list[FiscalPeriodRef] = []
        seen: set[FiscalPeriodRef] = set()
        for p in sorted(res.available_matched, key=lambda x: x.sort_key()):
            if p not in seen:
                seen.add(p)
                dedup.append(p)
        res.available_matched = dedup
        return res
