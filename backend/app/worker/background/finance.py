"""In-process background task runner for SEC EDGAR ingestion."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.db.session import get_db_context
from app.services.finance.ingestion import FinanceIngestionService

logger = logging.getLogger(__name__)


async def ingest_filings_in_background(
    *,
    tickers: Sequence[str],
    form_type: str = "10-Q",
    fiscal_year: int = 2023,
    quarters: Sequence[int] = (1, 2, 3),
) -> None:
    """Ingest requested companies/quarters asynchronously in a dedicated DB session."""
    for ticker in tickers:
        try:
            async with get_db_context() as db:
                svc = FinanceIngestionService(db)
                results = await svc.ingest_company_quarters(
                    ticker,
                    form_type=form_type,
                    fiscal_year=fiscal_year,
                    quarters=quarters,
                )
            logger.info("Background ingestion finished for %s: %d filings", ticker, len(results))
        except Exception as exc:
            logger.exception("Background ingestion failed for %s: %s", ticker, exc)
