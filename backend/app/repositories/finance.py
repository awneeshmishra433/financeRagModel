"""Repositories for companies, filings, chunks, and XBRL facts.

All writes use PostgreSQL ``INSERT ... ON CONFLICT DO UPDATE`` so ingestion is
safe to rerun without creating duplicate records. Following template rules,
repositories only call ``db.flush()`` and never ``db.commit()``.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.finance import Chunk, Company, Filing, XBRLFact

# Standard single-quarter duration bounds (covers 52/53-week calendars like Apple).
QUARTER_MIN_DAYS = 75
QUARTER_MAX_DAYS = 105


class CompanyRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def upsert(
        self,
        *,
        cik: str,
        ticker: str,
        name: str,
        fiscal_year_end: str | None = None,
    ) -> Company:
        stmt = (
            pg_insert(Company)
            .values(
                id=uuid.uuid4(),
                cik=cik,
                ticker=ticker.upper(),
                name=name,
                fiscal_year_end=fiscal_year_end,
            )
            .on_conflict_do_update(
                index_elements=["cik"],
                set_={
                    "ticker": ticker.upper(),
                    "name": name,
                    "fiscal_year_end": fiscal_year_end,
                },
            )
            .returning(Company)
        )
        result = await self.db.execute(stmt)
        await self.db.flush()
        return result.scalar_one()

    async def get_by_ticker(self, ticker: str) -> Company | None:
        result = await self.db.execute(select(Company).where(Company.ticker == ticker.upper()))
        return result.scalar_one_or_none()

    async def list_all(self) -> list[Company]:
        result = await self.db.execute(select(Company).order_by(Company.ticker))
        return list(result.scalars().all())


class FilingRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def upsert(
        self,
        *,
        company_id: uuid.UUID,
        accession_number: str,
        form: str,
        fiscal_year: int,
        fiscal_quarter: int | None,
        period_start: date | None,
        period_end: date,
        filing_date: date,
        source_url: str,
        file_hash: str | None,
        status: str,
        table_count: int = 0,
        error_message: str | None = None,
        is_derived: bool = False,
    ) -> Filing:
        stmt = (
            pg_insert(Filing)
            .values(
                id=uuid.uuid4(),
                company_id=company_id,
                accession_number=accession_number,
                form=form,
                fiscal_year=fiscal_year,
                fiscal_quarter=fiscal_quarter,
                period_start=period_start,
                period_end=period_end,
                filing_date=filing_date,
                source_url=source_url,
                file_hash=file_hash,
                status=status,
                table_count=table_count,
                error_message=error_message,
                is_derived=is_derived,
            )
            .on_conflict_do_update(
                index_elements=["accession_number"],
                set_={
                    "company_id": company_id,
                    "form": form,
                    "fiscal_year": fiscal_year,
                    "fiscal_quarter": fiscal_quarter,
                    "period_start": period_start,
                    "period_end": period_end,
                    "filing_date": filing_date,
                    "source_url": source_url,
                    "file_hash": file_hash,
                    "status": status,
                    "table_count": table_count,
                    "error_message": error_message,
                    "is_derived": is_derived,
                },
            )
            .returning(Filing)
        )
        result = await self.db.execute(stmt)
        await self.db.flush()
        return result.scalar_one()

    async def list_with_company(self, ticker: str | None = None) -> list[tuple[Filing, Company]]:
        stmt = (
            select(Filing, Company)
            .join(Company, Filing.company_id == Company.id)
            .order_by(Company.ticker, Filing.period_end)
        )
        if ticker:
            stmt = stmt.where(Company.ticker == ticker.upper())
        result = await self.db.execute(stmt)
        return [(row[0], row[1]) for row in result.all()]


class ChunkRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def upsert_for_filing(
        self,
        *,
        filing_id: uuid.UUID,
        company_id: uuid.UUID,
        rows: Sequence[dict[str, Any]],
    ) -> int:
        if not rows:
            return 0

        batch_size = 200
        keep_keys = [r["chunk_key"] for r in rows]

        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            payload = [
                {
                    "id": uuid.uuid4(),
                    "filing_id": filing_id,
                    "document_id": None,
                    "company_id": company_id,
                    "chunk_key": r["chunk_key"],
                    "chunk_type": r["chunk_type"],
                    "section": r.get("section", "")[:255],
                    "page_or_anchor": r.get("page_or_anchor"),
                    "fiscal_year": r.get("fiscal_year"),
                    "fiscal_quarter": r.get("fiscal_quarter"),
                    "period_end": r.get("period_end"),
                    "text": r["text"],
                    "embedding": r.get("embedding"),
                    "metadata_json": r.get("metadata_json") or {},
                }
                for r in batch
            ]
            insert_stmt = pg_insert(Chunk).values(payload)
            upsert_stmt = insert_stmt.on_conflict_do_update(
                index_elements=["chunk_key"],
                set_={
                    "filing_id": insert_stmt.excluded.filing_id,
                    "company_id": insert_stmt.excluded.company_id,
                    "chunk_type": insert_stmt.excluded.chunk_type,
                    "section": insert_stmt.excluded.section,
                    "page_or_anchor": insert_stmt.excluded.page_or_anchor,
                    "fiscal_year": insert_stmt.excluded.fiscal_year,
                    "fiscal_quarter": insert_stmt.excluded.fiscal_quarter,
                    "period_end": insert_stmt.excluded.period_end,
                    "text": insert_stmt.excluded.text,
                    "embedding": insert_stmt.excluded.embedding,
                    "metadata_json": insert_stmt.excluded.metadata_json,
                },
            )
            await self.db.execute(upsert_stmt)

        # Remove stale chunks if a re-parse produced fewer/different keys for this filing.
        await self.db.execute(
            delete(Chunk).where(
                Chunk.filing_id == filing_id,
                Chunk.chunk_key.notin_(keep_keys),
            )
        )
        await self.db.flush()
        return len(rows)

    async def count_by_filing(self, filing_id: uuid.UUID) -> tuple[int, int]:
        """Returns (prose_count, table_count) for a filing."""
        result = await self.db.execute(
            select(Chunk.chunk_type).where(Chunk.filing_id == filing_id)
        )
        prose = table = 0
        for (ctype,) in result.all():
            if ctype == "table":
                table += 1
            else:
                prose += 1
        return prose, table


class XBRLFactRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def upsert_many(
        self,
        *,
        company_id: uuid.UUID,
        filing_id: uuid.UUID,
        facts: Sequence[dict[str, Any]],
    ) -> int:
        if not facts:
            return 0

        # Deduplicate inside the batch first (PostgreSQL cannot hit the same target row twice).
        dedup: dict[tuple[Any, ...], dict[str, Any]] = {}
        for f in facts:
            key = (
                f.get("taxonomy", "us-gaap"),
                f["concept"],
                f["unit"],
                f.get("period_start"),
                f["period_end"],
                bool(f.get("is_derived", False)),
            )
            dedup[key] = f

        payload = [
            {
                "id": uuid.uuid4(),
                "company_id": company_id,
                "filing_id": filing_id,
                "taxonomy": f.get("taxonomy", "us-gaap"),
                "concept": f["concept"],
                "unit": f["unit"],
                "value": Decimal(str(f["value"])),
                "period_start": f.get("period_start"),
                "period_end": f["period_end"],
                "is_derived": bool(f.get("is_derived", False)),
            }
            for f in dedup.values()
        ]

        batch_size = 250
        for i in range(0, len(payload), batch_size):
            insert_stmt = pg_insert(XBRLFact).values(payload[i : i + batch_size])
            upsert_stmt = insert_stmt.on_conflict_do_update(
                constraint="uq_xbrl_facts_identity",
                set_={"value": insert_stmt.excluded.value},
            )
            await self.db.execute(upsert_stmt)

        await self.db.flush()
        return len(payload)

    async def list_for_filing(self, filing_id: uuid.UUID) -> list[XBRLFact]:
        result = await self.db.execute(select(XBRLFact).where(XBRLFact.filing_id == filing_id))
        return list(result.scalars().all())

    @staticmethod
    def pick_single_quarter_value(
        facts: Sequence[XBRLFact],
        concepts: Sequence[str],
        period_end: date,
        unit: str = "USD",
    ) -> tuple[Decimal | None, str | None]:
        """Return (value, concept) for a single-quarter (75-105 day) XBRL fact matching period_end.

        Strictly rejects year-to-date facts (>105 days) and instant facts (period_start is None).
        """
        for concept in concepts:
            matches = [
                f
                for f in facts
                if f.concept == concept
                and f.unit == unit
                and f.period_start is not None
                and f.period_end == period_end
                and QUARTER_MIN_DAYS <= (f.period_end - f.period_start).days <= QUARTER_MAX_DAYS
            ]
            if matches:
                # Prefer non-derived reported values.
                matches.sort(key=lambda f: f.is_derived)
                return matches[0].value, matches[0].concept
        return None, None
