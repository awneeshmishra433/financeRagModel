"""Pydantic schemas for finance ingestion and coverage endpoints."""

from pydantic import BaseModel, Field


class FinanceIngestRequest(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=10)
    form_type: str = Field(default="10-Q")
    fiscal_year: int = Field(default=2023, ge=2000, le=2100)
    quarters: list[int] = Field(default=[1, 2, 3], min_length=1, max_length=4)


class FinanceIngestAccepted(BaseModel):
    status: str = "queued"
    tickers: list[str]
    form_type: str
    fiscal_year: int
    quarters: list[int]


class FilingCoverageRow(BaseModel):
    ticker: str
    company_name: str
    cik: str
    fiscal_year_end: str | None = None
    form: str
    fiscal_period: str
    period_start: str | None = None
    period_end: str
    filing_date: str
    accession_number: str
    source_url: str
    table_count: int
    prose_chunk_count: int
    table_chunk_count: int
    xbrl_fact_count: int
    revenue_usd: str | None = None
    revenue_concept: str | None = None
    net_income_usd: str | None = None
    net_income_concept: str | None = None
    derived_q4_revenue_usd: str | None = None
    derived_q4_net_income_usd: str | None = None
    is_derived: bool = False
    status: str
    missing_items: list[str] = Field(default_factory=list)


class FilingCoverageResponse(BaseModel):
    items: list[FilingCoverageRow]
    total: int


class FinanceQueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    tickers: list[str] | None = None
    prose_top_k: int = Field(default=4, ge=1, le=12)
    table_top_k: int = Field(default=4, ge=1, le=12)
    use_reranker: bool = True
    synthesize: bool = True
    run_verification: bool = True
    run_llm_judge: bool = True


class FinanceCitation(BaseModel):
    id: int
    chunk_key: str
    chunk_type: str
    ticker: str
    company_name: str
    form: str
    accession_number: str
    fiscal_period: str
    period_end: str | None = None
    filing_date: str | None = None
    section: str
    page_or_anchor: str | None = None
    source_url: str
    unverified_ocr: bool = False
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_sources: list[str] = Field(default_factory=list)
    excerpt: str


class FinanceQueryResponse(BaseModel):
    answer: str
    intent: str
    resolved_entities: list[dict]
    unresolved_mentions: list[str]
    detected_periods: list[str]
    missing_periods: list[str]
    figures: list[dict]
    citations: list[FinanceCitation]
    notes: list[str]
    verification: dict | None = None
    chart_data: dict | None = None
    llm_error: str | None = None
    model: str
    latency_ms: float
    timings_ms: dict[str, float] = Field(default_factory=dict)
