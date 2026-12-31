"""Finance ingestion & filing coverage endpoints."""

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Query, status

from app.api.deps import CurrentAdmin, CurrentUser, DBSession
from app.schemas.finance import (
    FilingCoverageResponse,
    FinanceIngestAccepted,
    FinanceIngestRequest,
    FinanceQueryRequest,
    FinanceQueryResponse,
)
from app.services.finance.ingestion import FinanceIngestionService
from app.services.finance.qa import FinanceQAService
from app.worker.background.finance import ingest_filings_in_background

router = APIRouter()


@router.post(
    "/ingest",
    response_model=FinanceIngestAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def queue_finance_ingestion(
    body: FinanceIngestRequest,
    background_tasks: BackgroundTasks,
    current_admin: CurrentAdmin,
) -> Any:
    """Queue SEC EDGAR filing ingestion as a background task (admin only)."""
    tickers = [t.strip().upper() for t in body.tickers if t.strip()]
    background_tasks.add_task(
        ingest_filings_in_background,
        tickers=tickers,
        form_type=body.form_type,
        fiscal_year=body.fiscal_year,
        quarters=body.quarters,
    )
    return {
        "status": "queued",
        "tickers": tickers,
        "form_type": body.form_type,
        "fiscal_year": body.fiscal_year,
        "quarters": body.quarters,
    }


@router.get("/coverage", response_model=FilingCoverageResponse)
async def get_filing_coverage(
    db: DBSession,
    current_user: CurrentUser,
    ticker: str | None = Query(default=None),
) -> Any:
    """Return filing coverage table with single-quarter XBRL revenue & net income."""
    items = await FinanceIngestionService(db).get_coverage_table(ticker=ticker)
    return {"items": items, "total": len(items)}


@router.post("/query", response_model=FinanceQueryResponse)
async def query_financial_research(
    body: FinanceQueryRequest,
    db: DBSession,
    current_user: CurrentUser,
) -> Any:
    """Answer a financial question using XBRL facts, hybrid prose/table RAG, and citations."""
    svc = FinanceQAService(
        db,
        use_reranker=body.use_reranker,
        synthesize=body.synthesize,
        run_verification=body.run_verification,
        run_llm_judge=body.run_llm_judge,
    )
    return await svc.answer_question(
        body.question,
        tickers=body.tickers,
        prose_top_k=body.prose_top_k,
        table_top_k=body.table_top_k,
    )
