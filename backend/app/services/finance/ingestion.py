"""Finance ingestion orchestrator & coverage report service."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.repositories.finance import (
    ChunkRepository,
    CompanyRepository,
    FilingRepository,
    XBRLFactRepository,
)
from app.services.finance.chunker import FilingChunker
from app.services.finance.edgar_client import EdgarClient
from app.services.finance.filing_downloader import FilingDownloader
from app.services.finance.html_parser import HTMLFilingParser
from app.services.finance.period_8k import extract_8k_reported_period
from app.services.finance.xbrl_facts import (
    ANNUAL_MAX_DAYS,
    ANNUAL_MIN_DAYS,
    NET_INCOME_CONCEPTS,
    QUARTER_MAX_DAYS,
    QUARTER_MIN_DAYS,
    REVENUE_CONCEPTS,
    XBRLFactsClient,
)
from app.services.rag.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class FinanceIngestionService:
    """Ingests SEC EDGAR filings (10-Q, 10-K, 8-K Ex 99.1) and XBRL facts idempotently."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        edgar_client: EdgarClient | None = None,
        downloader: FilingDownloader | None = None,
        xbrl_client: XBRLFactsClient | None = None,
        html_parser: HTMLFilingParser | None = None,
        chunker: FilingChunker | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.db = db
        self.companies = CompanyRepository(db)
        self.filings = FilingRepository(db)
        self.chunks = ChunkRepository(db)
        self.xbrl_facts = XBRLFactRepository(db)

        self.edgar_client = edgar_client or EdgarClient()
        self.downloader = downloader or FilingDownloader(edgar_client=self.edgar_client)
        self.xbrl_client = xbrl_client or XBRLFactsClient(edgar_client=self.edgar_client)
        self.html_parser = html_parser or HTMLFilingParser()
        self.chunker = chunker or FilingChunker(max_wordpieces=settings.CHUNK_MAX_WORDPIECES)
        self.embedder = embedder or EmbeddingService(settings=settings.rag)

    def _embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        self.embedder.warmup()
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_vecs = self.embedder.provider.embed_queries(batch)
            for v in batch_vecs:
                if len(v) != self.embedder.expected_dim:
                    raise ValueError(
                        f"Embedding dim mismatch: expected {self.embedder.expected_dim}, got {len(v)}"
                    )
            vectors.extend(batch_vecs)
        return vectors

    async def _ingest_single_filing(
        self,
        *,
        company: Any,
        company_facts: dict[str, Any],
        form_type: str,
        accession_number: str,
        period_end: date,
        filing_date: date,
        source_url: str,
        primary_document_name: str,
        fy: int,
        fq: int | None,
        is_derived: bool = False,
        extra_facts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        _local_path, raw_bytes, file_hash = self.downloader.download(
            cik=company.cik,
            form=form_type,
            accession_number=accession_number,
            source_url=source_url,
            primary_document_name=primary_document_name,
        )
        html_text = raw_bytes.decode("utf-8", errors="replace")

        fact_rows: list[dict[str, Any]] = []
        period_start: date | None = None
        if form_type in ("10-Q", "10-K"):
            fact_rows = self.xbrl_client.extract_facts_for_filing(
                company_facts, accession_number=accession_number
            )
            if form_type == "10-Q":
                _, _, period_start = self.xbrl_client.pick_single_quarter_fact(
                    fact_rows, REVENUE_CONCEPTS, period_end
                )
                if period_start is None:
                    _, _, period_start = self.xbrl_client.pick_single_quarter_fact(
                        fact_rows, NET_INCOME_CONCEPTS, period_end
                    )
            else:
                _, _, period_start = self.xbrl_client.pick_annual_fact(
                    fact_rows, REVENUE_CONCEPTS, period_end
                )
                if period_start is None:
                    _, _, period_start = self.xbrl_client.pick_annual_fact(
                        fact_rows, NET_INCOME_CONCEPTS, period_end
                    )

        if extra_facts:
            fact_rows.extend(extra_facts)

        tables, prose = self.html_parser.parse(html_text)
        drafts = self.chunker.create_chunks(
            tables=tables,
            prose_blocks=prose,
            company_name=company.name,
            ticker=company.ticker,
            form=form_type,
            accession_number=accession_number,
            filing_date=filing_date,
            fiscal_year=fy,
            fiscal_quarter=fq,
            period_end=period_end,
            source_url=source_url,
        )
        embeddings = self._embed_texts([d.text for d in drafts])

        filing = await self.filings.upsert(
            company_id=company.id,
            accession_number=accession_number,
            form=form_type,
            fiscal_year=fy,
            fiscal_quarter=fq,
            period_start=period_start,
            period_end=period_end,
            filing_date=filing_date,
            source_url=source_url,
            file_hash=file_hash,
            status="indexed",
            table_count=len(tables),
            error_message=None,
            is_derived=is_derived,
        )

        chunk_payload = [
            {
                "chunk_key": d.chunk_key,
                "chunk_type": d.chunk_type,
                "section": d.section,
                "page_or_anchor": d.page_or_anchor,
                "fiscal_year": d.fiscal_year,
                "fiscal_quarter": d.fiscal_quarter,
                "period_end": d.period_end,
                "text": d.text,
                "embedding": embeddings[i],
                "metadata_json": d.metadata_json,
            }
            for i, d in enumerate(drafts)
        ]
        chunk_count = await self.chunks.upsert_for_filing(
            filing_id=filing.id,
            company_id=company.id,
            rows=chunk_payload,
        )
        fact_count = await self.xbrl_facts.upsert_many(
            company_id=company.id,
            filing_id=filing.id,
            facts=fact_rows,
        )
        return {
            "ticker": company.ticker,
            "form": form_type,
            "accession_number": accession_number,
            "fiscal_period": f"FY{fy} Q{fq}" if fq else f"FY{fy}",
            "period_end": period_end.isoformat(),
            "table_count": len(tables),
            "chunk_count": chunk_count,
            "xbrl_fact_count": fact_count,
            "derived_q4_facts": len(extra_facts or []),
            "max_wordpieces": max((d.token_count for d in drafts), default=0),
            "status": "indexed",
        }

    async def ingest_company_quarters(
        self,
        ticker: str,
        *,
        form_type: str = "10-Q",
        fiscal_year: int = 2023,
        quarters: Sequence[int] = (1, 2, 3),
        min_report_date: date = date(2022, 7, 1),
        max_report_date: date = date(2023, 12, 31),
    ) -> list[dict[str, Any]]:
        """Ingest specified fiscal quarters of 10-Q filings for one ticker (idempotent)."""
        company_info = self.edgar_client.resolve_company(ticker)
        company = await self.companies.upsert(
            cik=str(company_info["cik"]),
            ticker=str(company_info["ticker"]),
            name=str(company_info["name"]),
            fiscal_year_end=company_info["fiscal_year_end"],
        )
        company_facts = self.xbrl_client.get_company_facts(company.cik)
        candidate_filings = self.edgar_client.list_filings(
            ticker=company.ticker,
            form_type=form_type,
            min_report_date=min_report_date,
            max_report_date=max_report_date,
        )

        target_quarters = set(quarters)
        selected: list[tuple[dict[str, Any], int, int | None]] = []
        for meta in candidate_filings:
            fy, fq = self.xbrl_client.infer_fiscal_period(
                company_facts,
                meta["accession_number"],
                meta["report_date"],
                fiscal_year_end=company.fiscal_year_end,
            )
            if fy == fiscal_year and fq in target_quarters:
                selected.append((meta, fy, fq))

        selected.sort(key=lambda item: (item[1], item[2] or 0))
        results: list[dict[str, Any]] = []
        for meta, fy, fq in selected:
            try:
                res = await self._ingest_single_filing(
                    company=company,
                    company_facts=company_facts,
                    form_type=form_type,
                    accession_number=meta["accession_number"],
                    period_end=meta["report_date"],
                    filing_date=meta["filing_date"],
                    source_url=meta["source_url"],
                    primary_document_name=meta["primary_document"],
                    fy=fy,
                    fq=fq,
                )
                results.append(res)
            except Exception as exc:
                logger.exception("Failed ingesting %s %s (%s)", company.ticker, form_type, meta["accession_number"])
                await self.filings.upsert(
                    company_id=company.id,
                    accession_number=meta["accession_number"],
                    form=form_type,
                    fiscal_year=fy,
                    fiscal_quarter=fq,
                    period_start=None,
                    period_end=meta["report_date"],
                    filing_date=meta["filing_date"],
                    source_url=meta["source_url"],
                    file_hash=None,
                    status="error",
                    table_count=0,
                    error_message=str(exc),
                )
                results.append(
                    {
                        "ticker": company.ticker,
                        "form": form_type,
                        "accession_number": meta["accession_number"],
                        "status": "error",
                        "error": str(exc),
                    }
                )
        return results

    async def ingest_company_fiscal_years(
        self,
        ticker: str,
        *,
        fiscal_years: Sequence[int] = (2022, 2023),
        include_8k_earnings: bool = True,
        min_report_date: date = date(2021, 7, 1),
        max_report_date: date = date(2024, 3, 15),
    ) -> list[dict[str, Any]]:
        """Ingest 10-Q (Q1-Q3), 10-K (FY + derived Q4 flow facts), and 8-K Ex 99.1 earnings releases."""
        company_info = self.edgar_client.resolve_company(ticker)
        company = await self.companies.upsert(
            cik=str(company_info["cik"]),
            ticker=str(company_info["ticker"]),
            name=str(company_info["name"]),
            fiscal_year_end=company_info["fiscal_year_end"],
        )
        company_facts = self.xbrl_client.get_company_facts(company.cik)
        target_years = set(fiscal_years)
        results: list[dict[str, Any]] = []
        q3_facts_by_fy: dict[int, list[dict[str, Any]]] = {}

        # 1. 10-Q filings for FY2022 Q1-Q3 and FY2023 Q1-Q3
        q_filings = self.edgar_client.list_filings(
            ticker=company.ticker,
            form_type="10-Q",
            min_report_date=min_report_date,
            max_report_date=max_report_date,
        )
        selected_10q: list[tuple[dict[str, Any], int, int | None]] = []
        for meta in q_filings:
            if not meta.get("report_date"):
                continue
            fy, fq = self.xbrl_client.infer_fiscal_period(
                company_facts,
                meta["accession_number"],
                meta["report_date"],
                fiscal_year_end=company.fiscal_year_end,
            )
            if fy in target_years and fq in (1, 2, 3):
                selected_10q.append((meta, fy, fq))

        selected_10q.sort(key=lambda item: (item[1], item[2] or 0))
        for meta, fy, fq in selected_10q:
            acc = meta["accession_number"]
            if fq == 3:
                q3_facts_by_fy[fy] = self.xbrl_client.extract_facts_for_filing(
                    company_facts, accession_number=acc
                )
            try:
                results.append(
                    await self._ingest_single_filing(
                        company=company,
                        company_facts=company_facts,
                        form_type="10-Q",
                        accession_number=acc,
                        period_end=meta["report_date"],
                        filing_date=meta["filing_date"],
                        source_url=meta["source_url"],
                        primary_document_name=meta["primary_document"],
                        fy=fy,
                        fq=fq,
                    )
                )
            except Exception as exc:
                logger.exception("Failed 10-Q %s %s", company.ticker, acc)
                results.append({"ticker": company.ticker, "form": "10-Q", "accession_number": acc, "status": "error", "error": str(exc)})

        # 2. 10-K filings for FY2022 & FY2023 + derived Q4 additive flow facts (NO EPS derivation!)
        k_filings = self.edgar_client.list_filings(
            ticker=company.ticker,
            form_type="10-K",
            min_report_date=min_report_date,
            max_report_date=max_report_date,
        )
        selected_10k: list[tuple[dict[str, Any], int]] = []
        for meta in k_filings:
            if not meta.get("report_date"):
                continue
            fy, _fq = self.xbrl_client.infer_fiscal_period(
                company_facts,
                meta["accession_number"],
                meta["report_date"],
                fiscal_year_end=company.fiscal_year_end,
            )
            if fy in target_years:
                selected_10k.append((meta, fy))

        selected_10k.sort(key=lambda item: item[1])
        for meta, fy in selected_10k:
            acc = meta["accession_number"]
            fy_end = meta["report_date"]
            annual_facts = self.xbrl_client.extract_facts_for_filing(
                company_facts, accession_number=acc
            )
            q3_facts = q3_facts_by_fy.get(fy, [])
            derived_q4 = (
                self.xbrl_client.derive_q4_facts(annual_facts, q3_facts, fy_end=fy_end)
                if q3_facts
                else []
            )
            try:
                results.append(
                    await self._ingest_single_filing(
                        company=company,
                        company_facts=company_facts,
                        form_type="10-K",
                        accession_number=acc,
                        period_end=fy_end,
                        filing_date=meta["filing_date"],
                        source_url=meta["source_url"],
                        primary_document_name=meta["primary_document"],
                        fy=fy,
                        fq=None,
                        extra_facts=derived_q4,
                    )
                )
            except Exception as exc:
                logger.exception("Failed 10-K %s %s", company.ticker, acc)
                results.append({"ticker": company.ticker, "form": "10-K", "accession_number": acc, "status": "error", "error": str(exc)})

        # 3. 8-K Item 2.02 Exhibit 99.1 earnings releases in window
        if include_8k_earnings:
            e8_filings = self.edgar_client.list_filings(
                ticker=company.ticker,
                form_type="8-K",
                min_report_date=date(2021, 12, 1),
                max_report_date=date(2024, 3, 15),
            )
            for meta in e8_filings:
                items = meta.get("items") or []
                if not any("2.02" in str(it) for it in items):
                    continue
                acc = meta["accession_number"]
                # Keep only earnings releases filed between early 2022 and early 2024.
                fdate = meta.get("filing_date")
                if fdate and not (date(2022, 1, 1) <= fdate <= date(2024, 3, 15)):
                    continue
                try:
                    ex = self.edgar_client.find_exhibit_99_1(company.cik, acc)
                    if ex is None:
                        results.append(
                            {
                                "ticker": company.ticker,
                                "form": "8-K",
                                "accession_number": acc,
                                "filing_date": fdate.isoformat() if fdate else None,
                                "status": "skipped_no_exhibit_99_1",
                            }
                        )
                        continue
                    ex_fname, ex_url = ex
                    _lp, raw_bytes, _fh = self.downloader.download(
                        cik=company.cik,
                        form="8-K",
                        accession_number=acc,
                        source_url=ex_url,
                        primary_document_name=ex_fname,
                    )
                    html_text = raw_bytes.decode("utf-8", errors="replace")
                    rdate = meta.get("report_date") or fdate
                    pinfo = extract_8k_reported_period(
                        html_text,
                        filing_date=fdate or rdate,
                        fiscal_year_end=company.fiscal_year_end,
                        exhibit_filename=ex_fname,
                    )
                    if pinfo.classification != "earnings" or pinfo.fiscal_year is None:
                        results.append(
                            {
                                "ticker": company.ticker,
                                "form": "8-K",
                                "accession_number": acc,
                                "filing_date": fdate.isoformat() if fdate else None,
                                "status": f"skipped_{pinfo.classification}",
                                "reason": pinfo.evidence,
                            }
                        )
                        continue
                    results.append(
                        await self._ingest_single_filing(
                            company=company,
                            company_facts={},
                            form_type="8-K",
                            accession_number=acc,
                            period_end=pinfo.period_end or rdate,
                            filing_date=fdate,
                            source_url=ex_url,
                            primary_document_name=ex_fname,
                            fy=pinfo.fiscal_year,
                            fq=pinfo.fiscal_quarter,
                        )
                    )
                except Exception as exc:
                    logger.warning("Failed 8-K %s %s: %s", company.ticker, acc, exc)
                    results.append({"ticker": company.ticker, "form": "8-K", "accession_number": acc, "status": "error", "error": str(exc)})

        return results

    async def get_coverage_table(self, ticker: str | None = None) -> list[dict[str, Any]]:
        """Return filing coverage rows with XBRL headline figures (incl. derived Q4 on 10-K)."""
        rows = await self.filings.list_with_company(ticker=ticker)
        coverage: list[dict[str, Any]] = []

        for filing, company in rows:
            prose_chunks, table_chunks = await self.chunks.count_by_filing(filing.id)
            facts = await self.xbrl_facts.list_for_filing(filing.id)

            rev_usd = rev_concept = ni_usd = ni_concept = None
            derived_q4_rev = derived_q4_ni = None
            missing: list[str] = []

            if filing.form == "10-Q":
                rev_usd, rev_concept = XBRLFactRepository.pick_single_quarter_value(
                    facts, REVENUE_CONCEPTS, filing.period_end, unit="USD"
                )
                ni_usd, ni_concept = XBRLFactRepository.pick_single_quarter_value(
                    facts, NET_INCOME_CONCEPTS, filing.period_end, unit="USD"
                )
                if rev_usd is None:
                    missing.append("single_quarter_revenue_xbrl")
                if ni_usd is None:
                    missing.append("single_quarter_net_income_xbrl")
            elif filing.form == "10-K":
                for concept in REVENUE_CONCEPTS:
                    ms = [
                        f for f in facts
                        if f.concept == concept and f.unit == "USD" and not f.is_derived
                        and f.period_start and f.period_end == filing.period_end
                        and ANNUAL_MIN_DAYS <= (f.period_end - f.period_start).days <= ANNUAL_MAX_DAYS
                    ]
                    if ms:
                        rev_usd, rev_concept = ms[0].value, ms[0].concept
                        break
                for concept in NET_INCOME_CONCEPTS:
                    ms = [
                        f for f in facts
                        if f.concept == concept and f.unit == "USD" and not f.is_derived
                        and f.period_start and f.period_end == filing.period_end
                        and ANNUAL_MIN_DAYS <= (f.period_end - f.period_start).days <= ANNUAL_MAX_DAYS
                    ]
                    if ms:
                        ni_usd, ni_concept = ms[0].value, ms[0].concept
                        break
                # Derived Q4 flow values (never EPS!)
                for concept in REVENUE_CONCEPTS:
                    ms = [
                        f for f in facts
                        if f.concept == concept and f.unit == "USD" and f.is_derived
                        and f.period_start and f.period_end == filing.period_end
                        and QUARTER_MIN_DAYS <= (f.period_end - f.period_start).days <= QUARTER_MAX_DAYS
                    ]
                    if ms:
                        derived_q4_rev = ms[0].value
                        break
                for concept in NET_INCOME_CONCEPTS:
                    ms = [
                        f for f in facts
                        if f.concept == concept and f.unit == "USD" and f.is_derived
                        and f.period_start and f.period_end == filing.period_end
                        and QUARTER_MIN_DAYS <= (f.period_end - f.period_start).days <= QUARTER_MAX_DAYS
                    ]
                    if ms:
                        derived_q4_ni = ms[0].value
                        break
                if rev_usd is None:
                    missing.append("annual_revenue_xbrl")
                if ni_usd is None:
                    missing.append("annual_net_income_xbrl")
                if derived_q4_rev is None:
                    missing.append("derived_q4_revenue")
                if derived_q4_ni is None:
                    missing.append("derived_q4_net_income")

            if filing.table_count == 0 and filing.form != "8-K":
                missing.append("tables")
            if prose_chunks == 0:
                missing.append("prose_chunks")

            coverage.append(
                {
                    "ticker": company.ticker,
                    "company_name": company.name,
                    "cik": company.cik,
                    "fiscal_year_end": company.fiscal_year_end,
                    "form": filing.form,
                    "fiscal_period": (
                        f"FY{filing.fiscal_year} Q{filing.fiscal_quarter}"
                        if filing.fiscal_quarter
                        else f"FY{filing.fiscal_year}"
                    ),
                    "period_start": filing.period_start.isoformat() if filing.period_start else None,
                    "period_end": filing.period_end.isoformat(),
                    "filing_date": filing.filing_date.isoformat(),
                    "accession_number": filing.accession_number,
                    "source_url": filing.source_url,
                    "table_count": filing.table_count,
                    "prose_chunk_count": prose_chunks,
                    "table_chunk_count": table_chunks,
                    "xbrl_fact_count": len(facts),
                    "revenue_usd": str(rev_usd) if rev_usd is not None else None,
                    "revenue_concept": rev_concept,
                    "net_income_usd": str(ni_usd) if ni_usd is not None else None,
                    "net_income_concept": ni_concept,
                    "derived_q4_revenue_usd": str(derived_q4_rev) if derived_q4_rev is not None else None,
                    "derived_q4_net_income_usd": str(derived_q4_ni) if derived_q4_ni is not None else None,
                    "is_derived": filing.is_derived,
                    "status": filing.status,
                    "missing_items": missing,
                }
            )
        return coverage
