"""Schema sanity tests for Phase 2 SQLAlchemy models."""

from app.db.base import Base
from app.db.models import (
    Chunk,
    Company,
    EvalQuestion,
    EvalResult,
    EvalRun,
    Filing,
    NewsItem,
    QueryLog,
    RAGDocument,
    XBRLFact,
)


def test_phase2_tables_registered_on_metadata():
    expected = {
        "companies",
        "filings",
        "chunks",
        "xbrl_facts",
        "rag_documents",
        "news_items",
        "query_logs",
        "eval_questions",
        "eval_runs",
        "eval_results",
    }
    assert expected <= set(Base.metadata.tables.keys())


def test_rag_documents_extended_instead_of_duplicated():
    assert "documents" not in Base.metadata.tables
    cols = set(RAGDocument.__table__.c.keys())
    assert {"owner_id", "company_id", "document_type", "file_hash"} <= cols


def test_chunk_vector_dim_and_indexes():
    assert Chunk.__table__.c.embedding.type.dim == 384
    index_names = {idx.name for idx in Chunk.__table__.indexes}
    assert "chunks_embedding_hnsw_idx" in index_names
    assert "chunks_search_vector_gin_idx" in index_names
    assert "chunks_company_period_type_idx" in index_names


def test_xbrl_facts_and_filing_constraints():
    assert Filing.__table__.c.accession_number.unique is True

    xbrl_constraints = {c.name for c in XBRLFact.__table__.constraints}
    assert "uq_xbrl_facts_identity" in xbrl_constraints
    assert XBRLFact.__table__.c.value.type.precision == 24
    assert XBRLFact.__table__.c.value.type.scale == 6


def test_other_phase2_models_have_expected_keys():
    assert "cik" in Company.__table__.c
    assert "url" in NewsItem.__table__.c
    assert "faithfulness_score" in QueryLog.__table__.c
    assert "question_key" in EvalQuestion.__table__.c
    assert "config_name" in EvalRun.__table__.c
    assert "numeric_precision" in EvalResult.__table__.c
