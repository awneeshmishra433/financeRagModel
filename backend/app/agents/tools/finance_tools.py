"""PydanticAI agent tools exposing Phase 5 finance capabilities."""

from __future__ import annotations

import logging
from typing import Any

from app.db.session import async_session_maker
from app.services.finance.entity_resolver import DynamicEntityResolver
from app.services.finance.financials import FinancialsService
from app.services.finance.ingestion import FinanceIngestionService
from app.services.finance.qa import FinanceQAService
from app.services.finance.query_understanding import FiscalPeriodRef
from app.services.finance.retrieval import HybridFinanceRetriever

logger = logging.getLogger(__name__)


async def tool_resolve_company(query: str) -> dict[str, Any]:
    """Resolve any SEC company name or ticker dynamically via DB + SEC EDGAR."""
    async with async_session_maker() as db:
        res = await DynamicEntityResolver(db).resolve_all(query)
        return {
            "resolved": [e.__dict__ for e in res.resolved],
            "unresolved_mentions": res.unresolved_mentions,
        }


async def tool_get_financial_figures(
    ticker: str,
    metric: str,
    fiscal_year: int,
    fiscal_quarter: int | None = None,
) -> dict[str, Any]:
    """Get a single headline metric strictly from SEC XBRL (incl. derived Q4 labeled derived)."""
    async with async_session_maker() as db:
        from sqlalchemy import select

        from app.db.models.finance import Company

        comp = (
            await db.execute(select(Company).where(Company.ticker == ticker.strip().upper()))
        ).scalar_one_or_none()
        if comp is None:
            return {"found": False, "note": f"Ticker '{ticker}' is not indexed."}
        fig, note = await FinancialsService(db).get_figure_for_period(
            comp, metric, FiscalPeriodRef(fiscal_year, fiscal_quarter)
        )
        if fig is None:
            return {"found": False, "note": note or "not found"}
        return {"found": True, "figure": fig.to_dict()}


async def tool_search_filings(
    ticker: str,
    query: str,
    fiscal_year: int | None = None,
    fiscal_quarter: int | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Hybrid prose + table search (pgvector + FTS + RRF + CrossEncoder), pre-filtered by company/period."""
    async with async_session_maker() as db:
        from sqlalchemy import select

        from app.db.models.finance import Company

        comp = (
            await db.execute(select(Company).where(Company.ticker == ticker.strip().upper()))
        ).scalar_one_or_none()
        if comp is None:
            return {"found": False, "note": f"Ticker '{ticker}' is not indexed.", "prose": [], "table": []}
        periods = [FiscalPeriodRef(fiscal_year, fiscal_quarter)] if fiscal_year else None
        hits = await HybridFinanceRetriever(db).retrieve_for_company(
            company_id=comp.id,
            query=query,
            periods=periods,
            prose_top_k=top_k,
            table_top_k=top_k,
        )
        return {
            "found": True,
            "prose": [c.to_citation_dict(i) for i, c in enumerate(hits["prose"], start=1)],
            "table": [c.to_citation_dict(i) for i, c in enumerate(hits["table"], start=1)],
        }


async def tool_answer_finance_question(question: str, tickers: list[str] | None = None) -> dict[str, Any]:
    """Run full Phase 5 grounded QA (entity resolution, temporal validation, XBRL, hybrid RAG, citations)."""
    async with async_session_maker() as db:
        return await FinanceQAService(db).answer_question(question, tickers=tickers)


async def tool_get_filing_coverage(ticker: str | None = None) -> list[dict[str, Any]]:
    """Return indexed filing coverage table (optionally filtered by ticker)."""
    async with async_session_maker() as db:
        return await FinanceIngestionService(db).get_coverage_table(ticker=ticker)
