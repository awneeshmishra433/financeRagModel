"""Extract the reported fiscal period from SEC 8-K Exhibit 99.1 earnings releases.

Never assigns the 8-K filing/event date as the financial quarter being reported.
Instead parses the Exhibit 99.1 document itself (and optionally cross-checks the
exhibit filename) and explicitly classifies each release as:
- ``earnings`` (high-confidence reported quarter & period-end date)
- ``non_earnings`` (e.g. blog post, recast, operational update without quarterly results)
- ``unclear`` (ambiguous or missing period reference — requires manual review)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from bs4 import BeautifulSoup

from app.services.finance.query_understanding import calendar_date_to_fiscal_period

ClassificationType = Literal["earnings", "non_earnings", "unclear"]

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_NON_EARNINGS_MARKERS = (
    "blog post",
    "blogpost",
    "segment recast",
    "reclassification",
    "change in reporting",
    "notice of",
    "executive transition",
    "restatement",
)

_EARNINGS_MARKERS = (
    "financial results",
    "reports first quarter",
    "reports second quarter",
    "reports third quarter",
    "reports fourth quarter",
    "announces first quarter",
    "announces second quarter",
    "announces third quarter",
    "announces fourth quarter",
    "earnings release",
    "quarterly results",
    "statements of operations",
    "statements of income",
    "income statements",
    "results for the quarter",
    "results for its fiscal",
    "results for its first quarter",
    "results for its second quarter",
    "results for its third quarter",
    "results for its fourth quarter",
)

_ORDINAL_Q = {
    "first": 1, "1st": 1, "q1": 1,
    "second": 2, "2nd": 2, "q2": 2,
    "third": 3, "3rd": 3, "q3": 3,
    "fourth": 4, "4th": 4, "q4": 4,
}


@dataclass(frozen=True)
class ReleasePeriodResult:
    classification: ClassificationType
    fiscal_year: int | None
    fiscal_quarter: int | None
    period_end: date | None
    method: str
    evidence: str


def _parse_date(month_str: str, day_str: str, year_str: str) -> date | None:
    m = _MONTHS.get(month_str.lower())
    if not m:
        return None
    try:
        return date(int(year_str), m, int(day_str))
    except ValueError:
        return None


def _extract_from_filename(filename: str, fiscal_year_end: str | None) -> tuple[int, int, date | None] | None:
    low = filename.lower()
    # Pattern 1: YYYYMMDD embedded right in filename (e.g. amzn-20220930xex991.htm, a8-kex991q1202212252021.htm)
    m_ymd = re.search(r"(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])", low)
    if m_ymd:
        # Check for MMDDYYYY at end too (Apple uses a8-kex991q1202212252021.htm -> q12022 + 12252021!)
        m_aapl = re.search(r"q([1-4])(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(20\d{2})", low)
        if m_aapl:
            fq, fy = int(m_aapl.group(1)), int(m_aapl.group(2))
            d_end = date(int(m_aapl.group(5)), int(m_aapl.group(3)), int(m_aapl.group(4)))
            return fy, fq, d_end
        try:
            d = date(int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3)))
            if d.month in (3, 6, 9, 12) and d.day >= 20:
                ref = calendar_date_to_fiscal_period(d, fiscal_year_end)
                if ref.fiscal_quarter is not None:
                    return ref.fiscal_year, ref.fiscal_quarter, d
        except ValueError:
            pass

    # Pattern 2: MMDDYYYY (e.g. meta03312022-exhibit991.htm, fb-12312021xexhibit991.htm)
    m_mdy = re.search(r"(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(20\d{2})", low)
    if m_mdy:
        try:
            d = date(int(m_mdy.group(3)), int(m_mdy.group(1)), int(m_mdy.group(2)))
            ref = calendar_date_to_fiscal_period(d, fiscal_year_end)
            if ref.fiscal_quarter is not None:
                return ref.fiscal_year, ref.fiscal_quarter, d
        except ValueError:
            pass

    # Pattern 3: q[1-4]YYYY (e.g. googexhibit991q42021.htm)
    m_qy = re.search(r"q([1-4])(20\d{2})", low)
    if m_qy:
        return int(m_qy.group(2)), int(m_qy.group(1)), None
    return None


def extract_8k_reported_period(
    html_text: str,
    *,
    filing_date: date,
    fiscal_year_end: str | None,
    exhibit_filename: str = "",
) -> ReleasePeriodResult:
    """Parse an 8-K Exhibit 99.1 HTML release to identify the exact quarter it reports on."""
    soup = BeautifulSoup(html_text, "lxml")
    full_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    head = full_text[:4000]
    head_low = head.lower()
    fname_low = exhibit_filename.lower()

    # Check non-earnings markers first (e.g., GOOGL 2023-04-20 blogpost / recast updates).
    # Only flag "blog post" from text when the document lacks actual earnings markers — a real
    # earnings release may reference an earlier blog post in its body (e.g., GOOGL 2023-04-25).
    is_earnings_doc = any(m in head_low for m in _EARNINGS_MARKERS) or any(
        m in full_text[:12000].lower() for m in ("statements of operations", "statements of income", "income statements")
    )
    if "blogpost" in fname_low or (not is_earnings_doc and "blog post" in head_low):
        return ReleasePeriodResult(
            classification="non_earnings",
            fiscal_year=None,
            fiscal_quarter=None,
            period_end=None,
            method="non_earnings_marker",
            evidence="Filename/text identifies this Exhibit 99.1 as a blog post / non-earnings release.",
        )

    if not is_earnings_doc and any(m in head_low for m in _NON_EARNINGS_MARKERS):
        return ReleasePeriodResult(
            classification="non_earnings",
            fiscal_year=None,
            fiscal_quarter=None,
            period_end=None,
            method="non_earnings_marker",
            evidence="Release lacks earnings markers and matches non-earnings update phrasing.",
        )

    # 1. Highest trust: explicit period-end date in the release header/lead ("ended <Month> <Day>, <Year>").
    date_pattern = re.compile(
        r"\b(?:quarter|three months|period|fiscal year|year)\s+(?:and\s+(?:full\s+)?(?:fiscal\s+)?year\s+)?ended\s+"
        r"(january|february|march|april|may|june|july|august|september|october|november|december)"
        r"\s+(\d{1,2}),?\s+(20\d{2})\b",
        re.IGNORECASE,
    )
    m_end = date_pattern.search(full_text[:10000])
    if m_end:
        parsed_end = _parse_date(m_end.group(1), m_end.group(2), m_end.group(3))
        if parsed_end and parsed_end <= filing_date:
            # Make sure a "year ended" match isn't misread when a quarter ended date appears too.
            matched_phrase = m_end.group(0)
            ref = calendar_date_to_fiscal_period(parsed_end, fiscal_year_end)
            if ref.fiscal_quarter is not None:
                return ReleasePeriodResult(
                    classification="earnings" if is_earnings_doc else "unclear",
                    fiscal_year=ref.fiscal_year,
                    fiscal_quarter=ref.fiscal_quarter,
                    period_end=parsed_end,
                    method="text_period_end_date",
                    evidence=matched_phrase[:140],
                )

    # 2. Second priority: explicit fiscal quarter + year phrase in the release lead/headline.
    #    Handles "Reports First Quarter Fiscal Year 2023 Results", "Q4 2022 Earnings", etc.
    q_patterns = (
        re.compile(
            r"\b(first|second|third|fourth|1st|2nd|3rd|4th|q[1-4])\s+quarter\s+(?:of\s+)?(?:fiscal\s+(?:year\s+)?)?(20\d{2})\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:fiscal\s+(?:year\s+)?|fy\s?)(20\d{2})\s+(first|second|third|fourth|1st|2nd|3rd|4th|q[1-4])(?:\s+quarter)?\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(q[1-4])\s+(20\d{2})\b", re.IGNORECASE),
    )
    for idx, pat in enumerate(q_patterns):
        mq = pat.search(head)
        if mq:
            if idx == 1:
                fy_val = int(mq.group(1))
                fq_val = _ORDINAL_Q[mq.group(2).lower()]
            else:
                fq_val = _ORDINAL_Q[mq.group(1).lower()]
                fy_val = int(mq.group(2))
            # Cross-check against filename if it provides an exact period-end date.
            fn_info = _extract_from_filename(exhibit_filename, fiscal_year_end)
            p_end = fn_info[2] if fn_info and fn_info[0] == fy_val and fn_info[1] == fq_val else None
            return ReleasePeriodResult(
                classification="earnings" if is_earnings_doc else "unclear",
                fiscal_year=fy_val,
                fiscal_quarter=fq_val,
                period_end=p_end,
                method="text_quarter_label",
                evidence=mq.group(0)[:140],
            )

    # 3. Third priority: filename convention (only when the document IS an earnings release).
    if is_earnings_doc and exhibit_filename:
        fn_info = _extract_from_filename(exhibit_filename, fiscal_year_end)
        if fn_info is not None:
            fy_val, fq_val, p_end = fn_info
            return ReleasePeriodResult(
                classification="earnings",
                fiscal_year=fy_val,
                fiscal_quarter=fq_val,
                period_end=p_end,
                method="exhibit_filename",
                evidence=f"filename={exhibit_filename}",
            )

    # 4. Cannot determine reported period cleanly — flag explicitly rather than guessing filing date.
    return ReleasePeriodResult(
        classification="non_earnings" if not is_earnings_doc else "unclear",
        fiscal_year=None,
        fiscal_quarter=None,
        period_end=None,
        method="unresolved",
        evidence=head[:140],
    )
