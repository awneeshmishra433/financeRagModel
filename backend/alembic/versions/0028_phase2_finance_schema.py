"""Phase 2: financial research schema with pgvector(384) and FTS.

Revision ID: 0028_phase2_finance_schema
Revises: 0027_user_magic_link_epoch

Adds:
- companies, filings, chunks (vector(384) + generated tsvector + HNSW/GIN indexes)
- xbrl_facts (NUMERIC(24,6), NULLS NOT DISTINCT unique identity)
- Extends existing rag_documents table with owner_id, company_id, document_type, file_hash
  (avoids duplicating a separate documents table)
- news_items (kept separate from filing facts)
- query_logs
- eval_questions, eval_runs, eval_results

Note: Existing user accounts, auth data, conversations, and template tables are untouched.
Downgrade intentionally leaves the pgvector extension installed so template rag_* tables
remain safe if present.
"""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0028_phase2_finance_schema"
down_revision = "0027_user_magic_link_epoch"
branch_labels = None
depends_on = None

EMBEDDING_DIM = 384


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # 1. companies
    op.create_table(
        "companies",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("ticker", sa.String(length=20), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("fiscal_year_end", sa.String(length=4), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("cik", name="companies_cik_key"),
    )
    op.create_index("companies_cik_idx", "companies", ["cik"], unique=False)
    op.create_index("companies_ticker_idx", "companies", ["ticker"], unique=False)

    # 2. Extend existing rag_documents as unified user-upload documents table
    op.add_column(
        "rag_documents",
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "rag_documents",
        sa.Column("company_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "rag_documents",
        sa.Column(
            "document_type",
            sa.String(length=50),
            server_default="upload",
            nullable=False,
        ),
    )
    op.add_column(
        "rag_documents",
        sa.Column("file_hash", sa.String(length=64), nullable=True),
    )
    op.create_foreign_key(
        "rag_documents_owner_id_fkey",
        "rag_documents",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "rag_documents_company_id_fkey",
        "rag_documents",
        "companies",
        ["company_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index("rag_documents_owner_id_idx", "rag_documents", ["owner_id"], unique=False)
    op.create_index("rag_documents_company_id_idx", "rag_documents", ["company_id"], unique=False)
    op.create_index("rag_documents_file_hash_idx", "rag_documents", ["file_hash"], unique=False)

    # 3. filings
    op.create_table(
        "filings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("company_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("accession_number", sa.String(length=32), nullable=False),
        sa.Column("form", sa.String(length=16), nullable=False),
        sa.Column("fiscal_year", sa.Integer(), nullable=False),
        sa.Column("fiscal_quarter", sa.Integer(), nullable=True),
        sa.Column("period_start", sa.Date(), nullable=True),
        sa.Column("period_end", sa.Date(), nullable=False),
        sa.Column("filing_date", sa.Date(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("file_hash", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=24), server_default="pending", nullable=False),
        sa.Column("table_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("is_derived", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name="filings_company_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("accession_number", name="filings_accession_number_key"),
    )
    op.create_index("filings_accession_number_idx", "filings", ["accession_number"], unique=False)
    op.create_index(
        "filings_company_period_idx",
        "filings",
        ["company_id", "fiscal_year", "fiscal_quarter"],
        unique=False,
    )
    op.create_index(
        "filings_company_period_end_idx",
        "filings",
        ["company_id", "period_end"],
        unique=False,
    )
    op.create_index("filings_form_status_idx", "filings", ["form", "status"], unique=False)

    # 4. chunks (prose or table, vector(384), generated tsvector, HNSW + GIN indexes)
    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("filing_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("company_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("chunk_key", sa.String(length=160), nullable=False),
        sa.Column("chunk_type", sa.String(length=16), nullable=False),
        sa.Column("section", sa.String(length=255), server_default="", nullable=False),
        sa.Column("page_or_anchor", sa.String(length=120), nullable=True),
        sa.Column("fiscal_year", sa.Integer(), nullable=True),
        sa.Column("fiscal_quarter", sa.Integer(), nullable=True),
        sa.Column("period_end", sa.Date(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(section, '') || ' ' || coalesce(text, ''))",
                persisted=True,
            ),
            nullable=True,
        ),
        sa.Column(
            "metadata_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("chunk_type IN ('prose', 'table')", name="chunks_chunk_type_valid_check"),
        sa.CheckConstraint(
            "(filing_id IS NOT NULL) OR (document_id IS NOT NULL)",
            name="chunks_source_present_check",
        ),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name="chunks_company_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["rag_documents.id"],
            name="chunks_document_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["filing_id"],
            ["filings.id"],
            name="chunks_filing_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("chunk_key", name="chunks_chunk_key_key"),
    )
    op.create_index("chunks_document_id_idx", "chunks", ["document_id"], unique=False)
    op.create_index(
        "chunks_company_period_type_idx",
        "chunks",
        ["company_id", "fiscal_year", "fiscal_quarter", "chunk_type"],
        unique=False,
    )
    op.create_index("chunks_filing_type_idx", "chunks", ["filing_id", "chunk_type"], unique=False)
    op.create_index(
        "chunks_search_vector_gin_idx",
        "chunks",
        ["search_vector"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_index(
        "chunks_embedding_hnsw_idx",
        "chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    # 5. xbrl_facts (safe for reruns via NULLS NOT DISTINCT unique constraint)
    op.create_table(
        "xbrl_facts",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("company_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("filing_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("taxonomy", sa.String(length=32), server_default="us-gaap", nullable=False),
        sa.Column("concept", sa.String(length=255), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column("value", sa.Numeric(precision=24, scale=6), nullable=False),
        sa.Column("period_start", sa.Date(), nullable=True),
        sa.Column("period_end", sa.Date(), nullable=False),
        sa.Column("is_derived", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name="xbrl_facts_company_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["filing_id"],
            ["filings.id"],
            name="xbrl_facts_filing_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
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
    )
    op.create_index(
        "xbrl_facts_company_period_concept_idx",
        "xbrl_facts",
        ["company_id", "period_end", "concept"],
        unique=False,
    )

    # 6. news_items (kept separate from SEC filing facts)
    op.create_table(
        "news_items",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("company_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("source", sa.String(length=120), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name="news_items_company_id_fkey",
            ondelete="SET NULL",
        ),
        sa.UniqueConstraint("url", name="news_items_url_key"),
    )
    op.create_index("news_items_published_at_idx", "news_items", ["published_at"], unique=False)
    op.create_index(
        "news_items_company_published_idx",
        "news_items",
        ["company_id", "published_at"],
        unique=False,
    )

    # 7. query_logs
    op.create_table(
        "query_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=32), nullable=True),
        sa.Column(
            "tickers",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "periods",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("cache_hit", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("index_version", sa.String(length=64), nullable=True),
        sa.Column("faithfulness_score", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("grounding_score", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("refused", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("step_timings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("token_usage_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("estimated_cost_usd", sa.Numeric(precision=12, scale=6), nullable=True),
        sa.Column("model_name", sa.String(length=100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="query_logs_conversation_id_fkey",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="query_logs_user_id_fkey",
            ondelete="SET NULL",
        ),
    )
    op.create_index("query_logs_user_id_idx", "query_logs", ["user_id"], unique=False)
    op.create_index(
        "query_logs_conversation_id_idx", "query_logs", ["conversation_id"], unique=False
    )

    # 8. eval_questions, eval_runs, eval_results
    op.create_table(
        "eval_questions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("question_key", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column(
            "tickers",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("expected_answer", sa.Text(), nullable=False),
        sa.Column(
            "expected_figures",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "source_citations",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "is_unanswerable", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("is_verified", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("verified_by", sa.String(length=255), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("question_key", name="eval_questions_question_key_key"),
    )
    op.create_index("eval_questions_category_idx", "eval_questions", ["category"], unique=False)

    op.create_table(
        "eval_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("config_name", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=True),
        sa.Column("embedding_model", sa.String(length=120), nullable=True),
        sa.Column("index_version", sa.String(length=64), nullable=True),
        sa.Column("faithfulness_threshold", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("status", sa.String(length=24), server_default="running", nullable=False),
        sa.Column(
            "metrics_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("eval_runs_config_name_idx", "eval_runs", ["config_name"], unique=False)

    op.create_table(
        "eval_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("answer", sa.Text(), nullable=True),
        sa.Column(
            "retrieved_chunk_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "citations",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("is_correct", sa.Boolean(), nullable=True),
        sa.Column("numeric_precision", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("recall_at_5", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("mrr", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("faithfulness_score", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("citation_accuracy", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("refused", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("checker_false_positive", sa.Boolean(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("step_timings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("estimated_cost_usd", sa.Numeric(precision=12, scale=6), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["eval_questions.id"],
            name="eval_results_question_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["eval_runs.id"],
            name="eval_results_run_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("run_id", "question_id", name="uq_eval_results_run_question"),
    )
    op.create_index("eval_results_run_id_idx", "eval_results", ["run_id"], unique=False)
    op.create_index("eval_results_question_id_idx", "eval_results", ["question_id"], unique=False)


def downgrade() -> None:
    op.drop_index("eval_results_question_id_idx", table_name="eval_results")
    op.drop_index("eval_results_run_id_idx", table_name="eval_results")
    op.drop_table("eval_results")

    op.drop_index("eval_runs_config_name_idx", table_name="eval_runs")
    op.drop_table("eval_runs")

    op.drop_index("eval_questions_category_idx", table_name="eval_questions")
    op.drop_table("eval_questions")

    op.drop_index("query_logs_conversation_id_idx", table_name="query_logs")
    op.drop_index("query_logs_user_id_idx", table_name="query_logs")
    op.drop_table("query_logs")

    op.drop_index("news_items_company_published_idx", table_name="news_items")
    op.drop_index("news_items_published_at_idx", table_name="news_items")
    op.drop_table("news_items")

    op.drop_index("xbrl_facts_company_period_concept_idx", table_name="xbrl_facts")
    op.drop_table("xbrl_facts")

    op.drop_index("chunks_embedding_hnsw_idx", table_name="chunks")
    op.drop_index("chunks_search_vector_gin_idx", table_name="chunks")
    op.drop_index("chunks_filing_type_idx", table_name="chunks")
    op.drop_index("chunks_company_period_type_idx", table_name="chunks")
    op.drop_index("chunks_document_id_idx", table_name="chunks")
    op.drop_table("chunks")

    op.drop_index("filings_form_status_idx", table_name="filings")
    op.drop_index("filings_company_period_end_idx", table_name="filings")
    op.drop_index("filings_company_period_idx", table_name="filings")
    op.drop_index("filings_accession_number_idx", table_name="filings")
    op.drop_table("filings")

    op.drop_index("rag_documents_file_hash_idx", table_name="rag_documents")
    op.drop_index("rag_documents_company_id_idx", table_name="rag_documents")
    op.drop_index("rag_documents_owner_id_idx", table_name="rag_documents")
    op.drop_constraint("rag_documents_company_id_fkey", "rag_documents", type_="foreignkey")
    op.drop_constraint("rag_documents_owner_id_fkey", "rag_documents", type_="foreignkey")
    op.drop_column("rag_documents", "file_hash")
    op.drop_column("rag_documents", "document_type")
    op.drop_column("rag_documents", "company_id")
    op.drop_column("rag_documents", "owner_id")

    op.drop_index("companies_ticker_idx", table_name="companies")
    op.drop_index("companies_cik_idx", table_name="companies")
    op.drop_table("companies")
