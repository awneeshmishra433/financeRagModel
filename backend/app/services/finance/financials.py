"""Headline XBRL figures, derived Q4, TTM, margins, and growth calculated in code.

Reuses and extends ``financeRagAi/backend/app/generation/financials.py``:
- Primary source of truth is PostgreSQL ``xbrl_facts`` (single-quarter 75-105d
  for 10-Q, annual 340-380d for 10-K, and derived Q4 flow facts labeled
  ``is_derived=True`` — never derived EPS or share counts).
- TTM is calculated strictly in code from 4 consecutive quarters (never guessed).
- Margins and YoY/QoQ growth are calculated strictly in code with formula and
  input provenance so Phase 6 verification can audit every figure.
- Table fallback explicitly skips any chunk flagged ``unverified_ocr=True``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.finance import Chunk, Company, Filing, XBRLFact
from app.services.finance.query_understanding import FiscalPeriodRef
from app.services.finance.xbrl_facts import (
    ANNUAL_MAX_DAYS,
    ANNUAL_MIN_DAYS,
    NET_INCOME_CONCEPTS,
    QUARTER_MAX_DAYS,
    QUARTER_MIN_DAYS,
    REVENUE_CONCEPTS,
)

logger = logging.getLogger(__name__)

METRICS: dict[str, dict[str, Any]] = {
    "revenue": {
        "label": "Revenue",
        "ask": ("revenue", "revenues", "net sales", "sales", "top line"),
        "concepts": REVENUE_CONCEPTS,
        "unit": "USD",
        "rows": ("total net sales", "total revenue", "total revenues", "revenues"),
    },
    "gross_profit": {
        "label": "Gross Profit",
        "ask": ("gross profit", "gross margin"),
        "concepts": ("GrossProfit",),
        "unit": "USD",
        "rows": ("gross margin", "gross profit"),
    },
    "operating_income": {
        "label": "Operating Income",
        "ask": ("operating income", "operating profit", "operating margin"),
        "concepts": ("OperatingIncomeLoss",),
        "unit": "USD",
        "rows": ("operating income", "income from operations"),
    },
    "net_income": {
        "label": "Net Income",
        "ask": ("net income", "net profit", "net earnings", "net margin", "earnings", "profit"),
        "concepts": NET_INCOME_CONCEPTS,
        "unit": "USD",
        "rows": ("net income", "net income (loss)"),
    },
    "diluted_eps": {
        "label": "Diluted EPS",
        "ask": ("eps", "earnings per share", "diluted eps"),
        "concepts": ("EarningsPerShareDiluted",),
        "unit": "USD/shares",
        "rows": (),  # XBRL only; never parse from tables or derive Q4!
    },
}

# Questions about a segment/product must not silently return consolidated company totals.
PARTIAL_TERMS: tuple[str, ...] = (
    "iphone", "ipad", "mac", "wearables", "services", "segment", "americas",
    "europe", "china", "japan", "aws", "cloud", "azure", "youtube", "product",
    "advertising", "reality labs", "nine months", "six months", "year to date", "ytd",
)


@dataclass
class FinancialFigure:
    ticker: str
    company_name: str
    metric: str
    label: str
    value: Decimal
    unit: str  # "USD", "USD/shares", "%"
    period_label: str
    period_start: date | None
    period_end: date
    form: str
    accession_number: str
    source_url: str
    concept: str
    method: str  # "SEC XBRL", "SEC XBRL (derived)", "calculated", "filing table"
    is_derived: bool = False
    formula: str | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)

    def formatted_value(self) -> str:
        if self.unit == "USD/shares":
            return f"${float(self.value):,.2f}/share"
        if self.unit == "%":
            return f"{float(self.value):,.2f}%"
        val = float(self.value)
        if abs(val) >= 1e9:
            return f"${val / 1e9:,.3f}B (${val:,.0f})"
        if abs(val) >= 1e6:
            return f"${val / 1e6:,.1f}M (${val:,.0f})"
        return f"${val:,.2f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "metric": self.metric,
            "label": self.label,
            "value": str(self.value),
            "formatted_value": self.formatted_value(),
            "unit": self.unit,
            "period_label": self.period_label,
            "period_start": self.period_start.isoformat() if self.period_start else None,
            "period_end": self.period_end.isoformat(),
            "form": self.form,
            "accession_number": self.accession_number,
            "source_url": self.source_url,
            "concept": self.concept,
            "method": self.method,
            "is_derived": self.is_derived,
            "formula": self.formula,
            "inputs": self.inputs,
        }


def requested_metrics(question: str) -> list[str]:
    """Identify consolidated headline metrics asked in the question."""
    q = question.lower()
    if any(re.search(rf"\b{re.escape(t)}s?\b", q) for t in PARTIAL_TERMS):
        return []
    q_norm = q.replace("earnings per share", "eps")
    found: list[str] = [
        key
        for key, meta in METRICS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", q_norm) for term in meta["ask"])
    ]
    # Avoid double-returning net_income when user only asked for EPS.
    if "diluted_eps" in found and "net income" not in q_norm and "net profit" not in q_norm and "net margin" not in q_norm:
        found = [m for m in found if m != "net_income"]
    # If user asked broadly for "margin" / "profitability", include revenue + margins inputs.
    if ("margin" in q_norm or "profitability" in q_norm) and "revenue" not in found:
        found.insert(0, "revenue")
    if not found and any(k in q_norm for k in ("compare", "performance", "results", "how did", "financials")):
        return ["revenue", "net_income"]
    return found


def wants_growth(question: str) -> bool:
    q = question.lower()
    return any(
        t in q for t in ("growth", "yoy", "year over year", "year-over-year", "qoq", "change", "increase", "decrease", "trend")
    )


def wants_margin(question: str) -> bool:
    q = question.lower()
    return any(t in q for t in ("margin", "profitability"))


def _duration_match(
    facts: Sequence[XBRLFact],
    concepts: Sequence[str],
    *,
    unit: str,
    period_end: date,
    min_days: int,
    max_days: int,
    prefer_non_derived: bool = True,
    require_derived: bool | None = None,
) -> XBRLFact | None:
    for concept in concepts:
        matches = [
            f
            for f in facts
            if f.concept == concept
            and f.unit == unit
            and f.period_start is not None
            and f.period_end == period_end
            and min_days <= (f.period_end - f.period_start).days <= max_days
            and (require_derived is None or f.is_derived == require_derived)
        ]
        if matches:
            if prefer_non_derived:
                matches.sort(key=lambda f: f.is_derived)
            return matches[0]
    return None


def _table_fallback_figure(
    chunks: Sequence[Chunk],
    *,
    company: Company,
    filing: Filing,
    metric: str,
    period_label: str,
) -> FinancialFigure | None:
    """Fallback to parsed income-statement table chunks ONLY (strictly skips OCR chunks!)."""
    meta = METRICS[metric]
    if not meta["rows"]:
        return None  # EPS is XBRL-only

    for chunk in chunks:
        # NEVER use unverified OCR text for headline figures!
        if (chunk.metadata_json or {}).get("unverified_ocr"):
            continue
        if chunk.chunk_type != "table":
            continue
        if not re.search(
            r"STATEMENTS? OF (OPERATIONS|INCOME)\b|INCOME STATEMENTS", chunk.section or "", re.IGNORECASE
        ):
            continue
        if "COMPREHENSIVE" in (chunk.section or "").upper():
            continue
        if "in millions" not in chunk.text.lower():
            continue

        row_label: str | None = None
        cols: list[tuple[date, Decimal]] = []
        for line in [*chunk.text.split("\n"), "Metric: end"]:
            if line.startswith("Metric: "):
                if row_label in meta["rows"] and cols:
                    best_date, best_val = max(cols, key=lambda x: x[0])
                    return FinancialFigure(
                        ticker=company.ticker,
                        company_name=company.name,
                        metric=metric,
                        label=meta["label"],
                        value=best_val * Decimal("1000000"),
                        unit="USD",
                        period_label=period_label,
                        period_start=None,
                        period_end=best_date,
                        form=filing.form,
                        accession_number=filing.accession_number,
                        source_url=filing.source_url,
                        concept=f"table:{row_label}",
                        method="filing table",
                        is_derived=False,
                    )
                row_label = re.sub(r"\s*\(.*?\)", "", line[8:]).strip().lower()
                cols = []
                continue
            m = re.match(r"\s+- (.+?):\s*(\(?\$?\(?[\d,]+)", line)
            if m and "Three Months Ended" in m.group(1):
                dm = re.search(r"Three Months Ended\s+([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", m.group(1))
                if dm:
                    from datetime import datetime

                    try:
                        cd = datetime.strptime(" ".join(dm.groups()), "%B %d %Y").date()
                        raw = m.group(2)
                        val = Decimal(raw.replace("$", "").replace("(", "").replace(",", ""))
                        if "(" in line.split(": ", 1)[1]:
                            val = -val
                        cols.append((cd, val))
                    except ValueError:
                        pass
    return None


class FinancialsService:
    """Fetches XBRL headline metrics and calculates TTM, margins, and growth in code."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_company_index_summary(
        self, company_id: Any
    ) -> tuple[list[FiscalPeriodRef], list[FiscalPeriodRef], list[Filing]]:
        """Return (indexed_quarters, indexed_annuals, filings) for 10-Q/10-K filings."""
        filings = list(
            (
                await self.db.execute(
                    select(Filing)
                    .where(
                        Filing.company_id == company_id,
                        Filing.form.in_(["10-Q", "10-K"]),
                        Filing.status == "indexed",
                    )
                    .order_by(Filing.period_end)
                )
            )
            .scalars()
            .all()
        )
        quarters: list[FiscalPeriodRef] = []
        annuals: list[FiscalPeriodRef] = []
        for f in filings:
            if f.form == "10-Q" and f.fiscal_quarter in (1, 2, 3):
                quarters.append(FiscalPeriodRef(f.fiscal_year, f.fiscal_quarter))
            elif f.form == "10-K":
                annuals.append(FiscalPeriodRef(f.fiscal_year, None))
                # Derived Q4 exists if derived facts were saved for this 10-K
                has_q4 = (
                    await self.db.execute(
                        select(XBRLFact.id)
                        .where(XBRLFact.filing_id == f.id, XBRLFact.is_derived.is_(True))
                        .limit(1)
                    )
                ).first()
                if has_q4:
                    quarters.append(FiscalPeriodRef(f.fiscal_year, 4))
        return quarters, annuals, filings

    async def get_indexed_8k_quarters(self, company_id: Any) -> list[FiscalPeriodRef]:
        """Return distinct ``(fiscal_year, fiscal_quarter)`` covered by indexed 8-K earnings releases."""
        rows = (
            await self.db.execute(
                select(Filing.fiscal_year, Filing.fiscal_quarter)
                .where(
                    Filing.company_id == company_id,
                    Filing.form == "8-K",
                    Filing.status == "indexed",
                    Filing.fiscal_quarter.in_([1, 2, 3, 4]),
                )
                .distinct()
                .order_by(Filing.fiscal_year, Filing.fiscal_quarter)
            )
        ).all()
        return [FiscalPeriodRef(int(fy), int(fq)) for fy, fq in rows if fy is not None and fq is not None]

    async def get_figure_for_period(
        self,
        company: Company,
        metric: str,
        period: FiscalPeriodRef,
    ) -> tuple[FinancialFigure | None, str | None]:
        """Return ``(figure, note_if_unavailable)`` for a single metric and period."""
        if metric not in METRICS:
            return None, f"Unknown metric '{metric}'."
        meta = METRICS[metric]

        # Determine backing filing (Q4 uses the 10-K for that fiscal year).
        if period.fiscal_quarter in (1, 2, 3):
            filing = (
                await self.db.execute(
                    select(Filing).where(
                        Filing.company_id == company.id,
                        Filing.form == "10-Q",
                        Filing.fiscal_year == period.fiscal_year,
                        Filing.fiscal_quarter == period.fiscal_quarter,
                    )
                )
            ).scalar_one_or_none()
            min_d, max_d = QUARTER_MIN_DAYS, QUARTER_MAX_DAYS
            require_derived: bool | None = False
        else:
            filing = (
                await self.db.execute(
                    select(Filing).where(
                        Filing.company_id == company.id,
                        Filing.form == "10-K",
                        Filing.fiscal_year == period.fiscal_year,
                    )
                )
            ).scalar_one_or_none()
            if period.fiscal_quarter == 4:
                min_d, max_d = QUARTER_MIN_DAYS, QUARTER_MAX_DAYS
                require_derived = True
            else:
                min_d, max_d = ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS
                require_derived = False

        if filing is None:
            # Check if an indexed 8-K earnings release covers this quarter (no XBRL, cite 8-K tables/prose).
            if period.fiscal_quarter in (1, 2, 3, 4):
                filing_8k = (
                    await self.db.execute(
                        select(Filing)
                        .where(
                            Filing.company_id == company.id,
                            Filing.form == "8-K",
                            Filing.status == "indexed",
                            Filing.fiscal_year == period.fiscal_year,
                            Filing.fiscal_quarter == period.fiscal_quarter,
                        )
                        .order_by(Filing.filing_date.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
                if filing_8k is not None:
                    return (
                        None,
                        f"{company.ticker} {period.label} has no 10-Q/10-K XBRL yet, but is covered by "
                        f"indexed 8-K earnings release {filing_8k.accession_number} "
                        f"(period end {filing_8k.period_end.isoformat() if filing_8k.period_end else 'unknown'}, "
                        f"filed {filing_8k.filing_date.isoformat() if filing_8k.filing_date else 'unknown'}). "
                        "Use the retrieved 8-K tables/prose and label them as unaudited 8-K.",
                    )
            return None, f"{company.ticker} {period.label} filing is not indexed."

        # Per-share EPS is NEVER derived for Q4.
        if period.fiscal_quarter == 4 and meta["unit"] != "USD":
            return (
                None,
                f"{company.ticker} {period.label} {meta['label']} is not derived by subtraction "
                f"(per-share values are not additive across quarters).",
            )

        facts = list(
            (await self.db.execute(select(XBRLFact).where(XBRLFact.filing_id == filing.id)))
            .scalars()
            .all()
        )
        hit = _duration_match(
            facts,
            meta["concepts"],
            unit=meta["unit"],
            period_end=filing.period_end,
            min_days=min_d,
            max_days=max_d,
            require_derived=require_derived,
        )
        if hit is not None:
            method = "SEC XBRL (derived)" if hit.is_derived else "SEC XBRL"
            formula = None
            if hit.is_derived:
                formula = f"FY{period.fiscal_year} 10-K {hit.concept} - 9M Q3 10-Q {hit.concept}"
            return (
                FinancialFigure(
                    ticker=company.ticker,
                    company_name=company.name,
                    metric=metric,
                    label=meta["label"],
                    value=hit.value,
                    unit=hit.unit,
                    period_label=f"{period.label} (derived)" if hit.is_derived else period.label,
                    period_start=hit.period_start,
                    period_end=hit.period_end,
                    form=filing.form,
                    accession_number=filing.accession_number,
                    source_url=filing.source_url,
                    concept=hit.concept,
                    method=method,
                    is_derived=hit.is_derived,
                    formula=formula,
                ),
                None,
            )

        # Table fallback only for non-Q4 single quarters (strictly skips unverified OCR).
        if period.fiscal_quarter in (1, 2, 3):
            chunks = list(
                (await self.db.execute(select(Chunk).where(Chunk.filing_id == filing.id)))
                .scalars()
                .all()
            )
            tf = _table_fallback_figure(
                chunks, company=company, filing=filing, metric=metric, period_label=period.label
            )
            if tf is not None:
                return tf, None

        return None, f"{company.ticker} {period.label} {meta['label']} not found in SEC XBRL facts."

    async def compute_ttm(
        self,
        company: Company,
        metric: str,
        quarters: Sequence[FiscalPeriodRef],
    ) -> tuple[FinancialFigure | None, str | None]:
        """Compute Trailing Twelve Months strictly in code from 4 consecutive quarters."""
        if METRICS[metric]["unit"] != "USD":
            return None, f"TTM {METRICS[metric]['label']} is not computed by summing per-share values."
        if len(quarters) != 4:
            return None, f"Need exactly 4 quarters for TTM (got {len(quarters)})."

        parts: list[FinancialFigure] = []
        for q in quarters:
            fig, note = await self.get_figure_for_period(company, metric, q)
            if fig is None:
                return None, f"Cannot compute TTM {METRICS[metric]['label']}: {note}"
            parts.append(fig)

        total = sum((p.value for p in parts), Decimal("0"))
        any_derived = any(p.is_derived for p in parts)
        p_label = f"TTM ({quarters[0].label}..{quarters[-1].label})"
        return (
            FinancialFigure(
                ticker=company.ticker,
                company_name=company.name,
                metric=f"{metric}_ttm",
                label=f"{METRICS[metric]['label']} (TTM)",
                value=total,
                unit="USD",
                period_label=f"{p_label} (includes derived Q4)" if any_derived else p_label,
                period_start=parts[0].period_start,
                period_end=parts[-1].period_end,
                form="TTM",
                accession_number=parts[-1].accession_number,
                source_url=parts[-1].source_url,
                concept=parts[-1].concept,
                method="calculated",
                is_derived=any_derived,
                formula=" + ".join(p.period_label for p in parts),
                inputs=[
                    {"period": p.period_label, "value": str(p.value), "accession": p.accession_number}
                    for p in parts
                ],
            ),
            None,
        )

    @staticmethod
    def compute_margins(figures: Sequence[FinancialFigure]) -> list[FinancialFigure]:
        """Calculate gross/operating/net margins in code whenever numerator + revenue exist."""
        by_key: dict[tuple[str, str], FinancialFigure] = {
            (f.ticker, f.period_label): f for f in figures if f.metric == "revenue" and f.value != 0
        }
        margins: list[FinancialFigure] = []
        for f in figures:
            if f.metric not in ("gross_profit", "operating_income", "net_income"):
                continue
            rev = by_key.get((f.ticker, f.period_label))
            if rev is None:
                continue
            pct = (f.value / rev.value) * Decimal("100")
            label_map = {
                "gross_profit": "Gross Margin",
                "operating_income": "Operating Margin",
                "net_income": "Net Margin",
            }
            margins.append(
                FinancialFigure(
                    ticker=f.ticker,
                    company_name=f.company_name,
                    metric=f"{f.metric}_margin",
                    label=label_map[f.metric],
                    value=pct.quantize(Decimal("0.01")),
                    unit="%",
                    period_label=f.period_label,
                    period_start=f.period_start,
                    period_end=f.period_end,
                    form=f.form,
                    accession_number=f.accession_number,
                    source_url=f.source_url,
                    concept="calculated:margin",
                    method="calculated",
                    is_derived=f.is_derived or rev.is_derived,
                    formula=f"({f.label} / Revenue) * 100",
                    inputs=[
                        {"label": f.label, "value": str(f.value), "period": f.period_label},
                        {"label": "Revenue", "value": str(rev.value), "period": rev.period_label},
                    ],
                )
            )
        return margins

    @staticmethod
    def compute_yoy_growth(figures: Sequence[FinancialFigure]) -> list[FinancialFigure]:
        """Calculate YoY growth in code for matching (ticker, metric, fiscal_quarter)."""
        # Map (ticker, metric, fy, fq) -> FinancialFigure
        indexed: dict[tuple[str, str, int, int | None], FinancialFigure] = {}
        for f in figures:
            m = re.match(r"FY(\d{4})(?:\s+Q([1-4]))?", f.period_label)
            if not m or f.unit != "USD":
                continue
            fy = int(m.group(1))
            fq = int(m.group(2)) if m.group(2) else None
            indexed[(f.ticker, f.metric, fy, fq)] = f

        out: list[FinancialFigure] = []
        for (ticker, metric, fy, fq), cur in indexed.items():
            prev = indexed.get((ticker, metric, fy - 1, fq))
            if prev is None or prev.value == 0:
                continue
            pct = ((cur.value - prev.value) / abs(prev.value)) * Decimal("100")
            q_part = f" Q{fq}" if fq else ""
            out.append(
                FinancialFigure(
                    ticker=ticker,
                    company_name=cur.company_name,
                    metric=f"{metric}_yoy_growth",
                    label=f"{cur.label} YoY Growth",
                    value=pct.quantize(Decimal("0.01")),
                    unit="%",
                    period_label=f"FY{fy}{q_part} vs FY{fy - 1}{q_part}",
                    period_start=prev.period_start,
                    period_end=cur.period_end,
                    form=cur.form,
                    accession_number=cur.accession_number,
                    source_url=cur.source_url,
                    concept="calculated:yoy_growth",
                    method="calculated",
                    is_derived=cur.is_derived or prev.is_derived,
                    formula=f"((FY{fy}{q_part} - FY{fy - 1}{q_part}) / |FY{fy - 1}{q_part}|) * 100",
                    inputs=[
                        {"period": cur.period_label, "value": str(cur.value)},
                        {"period": prev.period_label, "value": str(prev.value)},
                    ],
                )
            )
        return out
