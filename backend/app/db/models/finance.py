"""Core financial domain models: companies, filings, chunks, and XBRL facts."""

from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

EMBEDDING_DIM = 384


class Company(TimestampMixin, Base):
    """SEC issuer metadata resolved dynamically from EDGAR."""

    __tablename__ = "companies"

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    cik: Mapped[str] = mapped_column(String(10), nullable=False, unique=True, index=True)
    ticker: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    fiscal_year_end: Mapped[str | None] = mapped_column(String(4), nullable=True)

    filings: Mapped[list[Filing]] = relationship(
        "Filing", back_populates="company", cascade="all, delete-orphan"
    )


class Filing(TimestampMixin, Base):
    """Metadata registry for ingested SEC filings (10-K, 10-Q, 8-K, etc.)."""

    __tablename__ = "filings"
    __table_args__ = (
        Index("filings_company_period_idx", "company_id", "fiscal_year", "fiscal_quarter"),
        Index("filings_company_period_end_idx", "company_id", "period_end"),
        Index("filings_form_status_idx", "form", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    company_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("companies.id", ondelete="CASCADE"),
        nullable=False,
    )
    accession_number: Mapped[str] = mapped_column(
        String(32), nullable=False, unique=True, index=True
    )
    form: Mapped[str] = mapped_column(String(16), nullable=False)
    fiscal_year: Mapped[int] = mapped_column(Integer, nullable=False)
    fiscal_quarter: Mapped[int | None] = mapped_column(Integer, nullable=True)
    period_start: Mapped[date | None] = mapped_column(Date, nullable=True)
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    filing_date: Mapped[date] = mapped_column(Date, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    file_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending", server_default="pending"
    )
    table_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_derived: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("false")
    )

    company: Mapped[Company] = relationship("Company", back_populates="filings")
    chunks: Mapped[list[Chunk]] = relationship(
        "Chunk", back_populates="filing", cascade="all, delete-orphan"
    )
    xbrl_facts: Mapped[list[XBRLFact]] = relationship(
        "XBRLFact", back_populates="filing", cascade="all, delete-orphan"
    )


class Chunk(TimestampMixin, Base):
    """Parsed prose or linearized table chunk with 384-dim vector and FTS column."""

    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint("chunk_type IN ('prose', 'table')", name="chunk_type_valid"),
        CheckConstraint(
            "(filing_id IS NOT NULL) OR (document_id IS NOT NULL)",
            name="source_present",
        ),
        Index(
            "chunks_company_period_type_idx",
            "company_id",
            "fiscal_year",
            "fiscal_quarter",
            "chunk_type",
        ),
        Index("chunks_filing_type_idx", "filing_id", "chunk_type"),
        Index("chunks_search_vector_gin_idx", "search_vector", postgresql_using="gin"),
        Index(
            "chunks_embedding_hnsw_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    filing_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("filings.id", ondelete="CASCADE"),
        nullable=True,
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("rag_documents.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    company_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("companies.id", ondelete="CASCADE"),
        nullable=True,
    )
    chunk_key: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    chunk_type: Mapped[str] = mapped_column(String(16), nullable=False)
    section: Mapped[str] = mapped_column(
        String(255), nullable=False, default="", server_default=""
    )
    page_or_anchor: Mapped[str | None] = mapped_column(String(120), nullable=True)
    fiscal_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fiscal_quarter: Mapped[int | None] = mapped_column(Integer, nullable=True)
    period_end: Mapped[date | None] = mapped_column(Date, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(section, '') || ' ' || coalesce(text, ''))",
            persisted=True,
        ),
        nullable=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sa_text("'{}'::jsonb")
    )

    filing: Mapped[Filing | None] = relationship("Filing", back_populates="chunks")


class XBRLFact(TimestampMixin, Base):
    """Structured SEC XBRL numerical fact, unique per filing/concept/period/unit."""

    __tablename__ = "xbrl_facts"
    __table_args__ = (
        UniqueConstraint(
            "company_id",
            "filing_id",
            "taxonomy",
            "concept",
            "unit",
            "period_start",
            "period_end",
            "is_derived",
            name="uq_xbrl_facts_identity",
            postgresql_nulls_not_distinct=True,
        ),
        Index("xbrl_facts_company_period_concept_idx", "company_id", "period_end", "concept"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    company_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("companies.id", ondelete="CASCADE"),
        nullable=False,
    )
    filing_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("filings.id", ondelete="CASCADE"),
        nullable=False,
    )
    taxonomy: Mapped[str] = mapped_column(
        String(32), nullable=False, default="us-gaap", server_default="us-gaap"
    )
    concept: Mapped[str] = mapped_column(String(255), nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    value: Mapped[Decimal] = mapped_column(Numeric(24, 6), nullable=False)
    period_start: Mapped[date | None] = mapped_column(Date, nullable=True)
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    is_derived: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("false")
    )

    filing: Mapped[Filing] = relationship("Filing", back_populates="xbrl_facts")
