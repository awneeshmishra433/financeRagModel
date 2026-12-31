"""Hybrid prose/table retrieval with pre-filtering, RRF, and cross-encoder reranking.

Keyword search choice: **PostgreSQL full-text search** (stored ``tsvector`` column
``chunks.search_vector`` with GIN index ``chunks_search_vector_gin_idx``) rather
than in-memory BM25. Why:
- Persists in PostgreSQL across container restarts and multiple workers.
- Allows strict SQL ``WHERE`` pre-filtering by ``company_id``, ``chunk_type``, and
  ``(fiscal_year, fiscal_quarter)`` BEFORE keyword ranking (fixing financeRagAi's
  post-filter limitation).
- Avoids holding duplicated token arrays for 17k+ chunks in Python RAM.

Fusion: Reuses Reciprocal Rank Fusion (``rrf_k = 60``) from
``financeRagAi/backend/app/retrieval/hybrid_retriever.py``, run separately for
``prose`` and ``table`` chunks, followed by a local ``CrossEncoder`` reranker
(``cross-encoder/ms-marco-MiniLM-L-6-v2``).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy import func as sa_func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models.finance import Chunk, Company, Filing
from app.services.finance.query_understanding import FiscalPeriodRef, rewrite_query_for_fts
from app.services.rag.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder_cache: dict[str, Any] = {}


def _get_cross_encoder(model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> Any | None:
    """Lazy-load sentence-transformers CrossEncoder once per process."""
    if model_name in _cross_encoder_cache:
        return _cross_encoder_cache[model_name]
    try:
        from sentence_transformers import CrossEncoder

        cache_dir = str(settings.MODELS_CACHE_DIR)
        settings.MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        model = CrossEncoder(model_name, cache_folder=cache_dir)
        _cross_encoder_cache[model_name] = model
        logger.info("Loaded cross-encoder reranker: %s", model_name)
        return model
    except Exception as exc:
        logger.warning(
            "Cross-encoder '%s' unavailable (%s); continuing with RRF ordering.",
            model_name,
            exc,
        )
        _cross_encoder_cache[model_name] = None
        return None


def warm_cross_encoder(model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> bool:
    """Preload and run a tiny dummy predict so CPU kernels are warm at startup."""
    model = _get_cross_encoder(model_name)
    if model is None:
        return False
    model.predict([("revenue", "total revenue")])
    return True


@dataclass
class RetrievedChunk:
    chunk_id: str
    chunk_key: str
    chunk_type: str  # "prose" or "table"
    ticker: str
    company_name: str
    form: str
    accession_number: str
    fiscal_year: int | None
    fiscal_quarter: int | None
    fiscal_period: str
    period_end: str | None
    filing_date: str | None
    section: str
    page_or_anchor: str | None
    source_url: str
    text: str
    unverified_ocr: bool = False
    vector_score: float | None = None
    fts_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    retrieval_sources: list[str] = field(default_factory=list)

    def to_citation_dict(self, citation_id: int) -> dict[str, Any]:
        return {
            "id": citation_id,
            "chunk_key": self.chunk_key,
            "chunk_type": self.chunk_type,
            "ticker": self.ticker,
            "company_name": self.company_name,
            "form": self.form,
            "accession_number": self.accession_number,
            "fiscal_period": self.fiscal_period,
            "period_end": self.period_end,
            "filing_date": self.filing_date,
            "section": self.section,
            "page_or_anchor": self.page_or_anchor,
            "source_url": self.source_url,
            "unverified_ocr": self.unverified_ocr,
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": round(self.rerank_score, 6) if self.rerank_score is not None else None,
            "retrieval_sources": self.retrieval_sources,
            "excerpt": self.text[:450],
        }


def reciprocal_rank_fusion(
    vector_hits: list[tuple[str, float, Any]],
    fts_hits: list[tuple[str, float, Any]],
    *,
    rrf_k: int = 60,
) -> list[tuple[str, float, float | None, float | None, list[str], Any]]:
    """Fuse ranked vector and FTS hits using Cormack et al. Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    vec_scores: dict[str, float] = {}
    fts_scores: dict[str, float] = {}
    sources: dict[str, list[str]] = {}
    payloads: dict[str, Any] = {}

    for rank, (key, score, payload) in enumerate(vector_hits, start=1):
        payloads[key] = payload
        vec_scores[key] = score
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
        sources.setdefault(key, []).append("vector")

    for rank, (key, score, payload) in enumerate(fts_hits, start=1):
        payloads[key] = payload
        fts_scores[key] = score
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
        sources.setdefault(key, []).append("fts")

    ordered = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [
        (k, scores[k], vec_scores.get(k), fts_scores.get(k), sources[k], payloads[k])
        for k in ordered
    ]


class HybridFinanceRetriever:
    """Separate prose & table hybrid retriever (pgvector + Postgres FTS + RRF + CrossEncoder)."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        embedder: EmbeddingService | None = None,
        rrf_k: int = 60,
        use_reranker: bool = True,
        reranker_model: str = DEFAULT_CROSS_ENCODER_MODEL,
    ) -> None:
        self.db = db
        self.embedder = embedder or EmbeddingService(settings=settings.rag)
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker
        self.reranker_model = reranker_model
        self.last_timings_ms: dict[str, float] = {}

    @staticmethod
    def _period_clause(periods: list[FiscalPeriodRef] | None) -> Any | None:
        if not periods:
            return None
        clauses = []
        for p in periods:
            if p.fiscal_quarter is None:
                clauses.append(
                    and_(Chunk.fiscal_year == p.fiscal_year, Chunk.fiscal_quarter.is_(None))
                )
            elif p.fiscal_quarter == 4:
                # Q4 evidence may live in the FY 10-K (fiscal_quarter IS NULL) or an 8-K labeled Q4.
                clauses.append(
                    or_(
                        and_(Chunk.fiscal_year == p.fiscal_year, Chunk.fiscal_quarter == 4),
                        and_(
                            Chunk.fiscal_year == p.fiscal_year,
                            Chunk.fiscal_quarter.is_(None),
                            Filing.form == "10-K",
                        ),
                    )
                )
            else:
                clauses.append(
                    and_(Chunk.fiscal_year == p.fiscal_year, Chunk.fiscal_quarter == p.fiscal_quarter)
                )
        return or_(*clauses)

    async def _search_stream(
        self,
        *,
        company_id: uuid.UUID,
        chunk_type: str,
        query: str,
        query_embedding: list[float],
        periods: list[FiscalPeriodRef] | None,
        forms: list[str] | None,
        candidate_pool: int = 25,
    ) -> list[RetrievedChunk]:
        base_filters: list[Any] = [
            Chunk.company_id == company_id,
            Chunk.chunk_type == chunk_type,
            Chunk.embedding.is_not(None),
            Filing.status == "indexed",
        ]
        if forms:
            base_filters.append(Filing.form.in_(forms))
        p_clause = self._period_clause(periods)
        if p_clause is not None:
            base_filters.append(p_clause)

        # 1. Dense pgvector cosine search (pre-filtered BEFORE ranking).
        dist_expr = Chunk.embedding.cosine_distance(query_embedding).label("distance")
        vec_stmt = (
            select(Chunk, Filing, Company, dist_expr)
            .join(Filing, Chunk.filing_id == Filing.id)
            .join(Company, Chunk.company_id == Company.id)
            .where(*base_filters)
            .order_by(dist_expr)
            .limit(candidate_pool)
        )
        vec_rows = (await self.db.execute(vec_stmt)).all()
        vector_hits: list[tuple[str, float, Any]] = [
            (r[0].chunk_key, float(1.0 - (r[3] or 0.0)), (r[0], r[1], r[2])) for r in vec_rows
        ]

        # 2. Sparse PostgreSQL full-text search (pre-filtered BEFORE ranking).
        fts_query_text = rewrite_query_for_fts(query)
        ts_query = sa_func.websearch_to_tsquery("english", fts_query_text)
        rank_expr = sa_func.ts_rank_cd(Chunk.search_vector, ts_query).label("fts_rank")
        fts_stmt = (
            select(Chunk, Filing, Company, rank_expr)
            .join(Filing, Chunk.filing_id == Filing.id)
            .join(Company, Chunk.company_id == Company.id)
            .where(*base_filters, Chunk.search_vector.op("@@")(ts_query))
            .order_by(rank_expr.desc())
            .limit(candidate_pool)
        )
        fts_rows = (await self.db.execute(fts_stmt)).all()
        # If websearch_to_tsquery with synonym expansion was too strict, retry plain OR query on key terms.
        if not fts_rows:
            plain_ts = sa_func.plainto_tsquery("english", query)
            rank_plain = sa_func.ts_rank_cd(Chunk.search_vector, plain_ts).label("fts_rank")
            fts_stmt_plain = (
                select(Chunk, Filing, Company, rank_plain)
                .join(Filing, Chunk.filing_id == Filing.id)
                .join(Company, Chunk.company_id == Company.id)
                .where(*base_filters, Chunk.search_vector.op("@@")(plain_ts))
                .order_by(rank_plain.desc())
                .limit(candidate_pool)
            )
            fts_rows = (await self.db.execute(fts_stmt_plain)).all()

        fts_hits: list[tuple[str, float, Any]] = [
            (r[0].chunk_key, float(r[3] or 0.0), (r[0], r[1], r[2])) for r in fts_rows
        ]

        # 3. Fuse via Reciprocal Rank Fusion (RRF).
        fused = reciprocal_rank_fusion(vector_hits, fts_hits, rrf_k=self.rrf_k)
        results: list[RetrievedChunk] = []
        for ck, rrf_score, v_score, f_score, srcs, (chunk, filing, company) in fused:
            fp_label = (
                f"FY{chunk.fiscal_year} Q{chunk.fiscal_quarter}"
                if chunk.fiscal_quarter
                else f"FY{chunk.fiscal_year}"
            )
            is_ocr = bool((chunk.metadata_json or {}).get("unverified_ocr", False))
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk.id),
                    chunk_key=ck,
                    chunk_type=chunk.chunk_type,
                    ticker=company.ticker,
                    company_name=company.name,
                    form=filing.form,
                    accession_number=filing.accession_number,
                    fiscal_year=chunk.fiscal_year,
                    fiscal_quarter=chunk.fiscal_quarter,
                    fiscal_period=fp_label,
                    period_end=chunk.period_end.isoformat() if chunk.period_end else None,
                    filing_date=filing.filing_date.isoformat() if filing.filing_date else None,
                    section=chunk.section,
                    page_or_anchor=chunk.page_or_anchor,
                    source_url=filing.source_url,
                    text=chunk.text,
                    unverified_ocr=is_ocr,
                    vector_score=v_score,
                    fts_score=f_score,
                    rrf_score=rrf_score,
                    retrieval_sources=srcs,
                )
            )
        return results

    def _rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if not self.use_reranker:
            return candidates[:top_k]

        model = _get_cross_encoder(self.reranker_model)
        if model is None:
            return candidates[:top_k]

        try:
            pairs = [(query, c.text) for c in candidates]
            scores = model.predict(pairs)
            for c, s in zip(candidates, scores, strict=True):
                c.rerank_score = float(s)
            candidates.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -1e9, reverse=True)
        except Exception as exc:
            logger.warning("Cross-encoder prediction failed (%s); using RRF order.", exc)
        return candidates[:top_k]

    async def retrieve_for_company(
        self,
        *,
        company_id: uuid.UUID,
        query: str,
        periods: list[FiscalPeriodRef] | None = None,
        forms: list[str] | None = None,
        prose_top_k: int = 4,
        table_top_k: int = 4,
        candidate_pool: int = 25,
    ) -> dict[str, list[RetrievedChunk]]:
        """Run separate prose and table hybrid searches, fused via RRF and reranked."""
        import asyncio as _asyncio
        import time as _time

        t0 = _time.perf_counter()
        query_vec = (await _asyncio.to_thread(self.embedder.provider.embed_queries, [query]))[0]
        emb_ms = round((_time.perf_counter() - t0) * 1000, 1)

        t1 = _time.perf_counter()
        prose_candidates = await self._search_stream(
            company_id=company_id,
            chunk_type="prose",
            query=query,
            query_embedding=query_vec,
            periods=periods,
            forms=forms,
            candidate_pool=candidate_pool,
        )
        table_candidates = await self._search_stream(
            company_id=company_id,
            chunk_type="table",
            query=query,
            query_embedding=query_vec,
            periods=periods,
            forms=forms,
            candidate_pool=candidate_pool,
        )
        db_search_ms = round((_time.perf_counter() - t1) * 1000, 1)

        # Rerank top fused candidates from each stream independently (off the event loop).
        t2 = _time.perf_counter()
        prose = await _asyncio.to_thread(
            self._rerank, query, prose_candidates[: max(12, prose_top_k * 2)], prose_top_k
        )
        tables = await _asyncio.to_thread(
            self._rerank, query, table_candidates[: max(12, table_top_k * 2)], table_top_k
        )
        rerank_ms = round((_time.perf_counter() - t2) * 1000, 1)

        self.last_timings_ms = {
            "embedding_ms": emb_ms,
            "pgvector_fts_rrf_ms": db_search_ms,
            "rerank_ms": rerank_ms,
        }
        return {"prose": prose, "table": tables}
