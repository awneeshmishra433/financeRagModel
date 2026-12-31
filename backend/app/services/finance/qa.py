"""End-to-end grounded financial QA orchestrator (Phase 5).

Coordinates:
1. Dynamic entity resolution (DB + SEC ``company_tickers.json``, no fixed map).
2. Intent classification + temporal parsing validated strictly against ``filings``.
3. Headline figures from ``xbrl_facts`` (plus derived Q4, TTM, margins, YoY growth in code).
4. Separate ``prose`` and ``table`` hybrid retrieval (pgvector + Postgres FTS + RRF + CrossEncoder).
5. Gemini synthesis with numbered citations ``[1]``, ``[2]`` (filing, period, section, URL).
6. Honest fallback on Gemini errors — returns extracted XBRL & passages with an explicit error banner,
   never fabricating an answer.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from google import genai
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models.finance import Company
from app.services.finance.entity_resolver import DynamicEntityResolver
from app.services.finance.financials import (
    FinancialFigure,
    FinancialsService,
    requested_metrics,
    wants_growth,
    wants_margin,
)
from app.services.finance.query_understanding import (
    TemporalParser,
    classify_intent,
)
from app.services.finance.retrieval import HybridFinanceRetriever, RetrievedChunk

logger = logging.getLogger(__name__)


def _format_evidence_block(
    figures: list[FinancialFigure],
    chunks: list[RetrievedChunk],
) -> tuple[str, list[dict[str, Any]]]:
    lines: list[str] = []
    citations: list[dict[str, Any]] = []
    cit_id = 1

    if figures:
        lines.append("VERIFIED STRUCTURED FIGURES (SEC XBRL / Python Calculations):")
        for f in figures:
            derived_note = " [DERIVED]" if f.is_derived else ""
            formula_note = f" | Formula: {f.formula}" if f.formula else ""
            lines.append(
                f"[{cit_id}] {f.company_name} ({f.ticker}) — {f.label}: {f.formatted_value()} "
                f"| Period: {f.period_label} (end {f.period_end.isoformat()}) "
                f"| Source: {f.form} {f.accession_number} ({f.method}){derived_note}{formula_note} "
                f"| URL: {f.source_url}"
            )
            citations.append(
                {
                    "id": cit_id,
                    "chunk_key": f"xbrl:{f.accession_number}:{f.concept}:{f.period_label}",
                    "chunk_type": "xbrl",
                    "ticker": f.ticker,
                    "company_name": f.company_name,
                    "form": f.form,
                    "accession_number": f.accession_number,
                    "fiscal_period": f.period_label,
                    "period_end": f.period_end.isoformat(),
                    "filing_date": None,
                    "section": f"SEC XBRL ({f.concept})",
                    "page_or_anchor": None,
                    "source_url": f.source_url,
                    "unverified_ocr": False,
                    "rrf_score": None,
                    "rerank_score": None,
                    "retrieval_sources": [f.method],
                    "excerpt": f"{f.label}: {f.formatted_value()}" + (f" ({f.formula})" if f.formula else ""),
                }
            )
            cit_id += 1
        lines.append("")

    if chunks:
        lines.append("RETRIEVED FILING PASSAGES & TABLES:")
        for c in chunks:
            ocr_flag = " [UNVERIFIED OCR — DO NOT USE FOR HEADLINE FIGURES]" if c.unverified_ocr else ""
            lines.append(
                f"[{cit_id}] {c.company_name} ({c.ticker}) | {c.form} {c.fiscal_period} "
                f"(end {c.period_end}) | Section: {c.section} | Type: {c.chunk_type}{ocr_flag} "
                f"| URL: {c.source_url}\n{c.text}"
            )
            citations.append(c.to_citation_dict(cit_id))
            cit_id += 1

    return "\n".join(lines), citations


def _synthesize_with_gemini(question: str, evidence_text: str, notes: list[str]) -> tuple[str, str | None]:
    """Call Gemini strictly grounded in provided evidence; return ``(answer, error_message)``."""
    if not settings.GOOGLE_API_KEY:
        return "", "GOOGLE_API_KEY is not configured."

    notes_block = "\n".join(f"- {n}" for n in notes) if notes else "None."
    prompt = (
        "You are a precise SEC financial research analyst.\n"
        "Answer the user's question using ONLY the verified evidence below.\n"
        "Strict rules:\n"
        "1. Use exact values from VERIFIED STRUCTURED FIGURES when present. Label derived Q4 values as 'derived'.\n"
        "2. Cite every claim inline using [1], [2], etc. matching the evidence items.\n"
        "3. State the filing form, fiscal period, period-end date, section, and SEC URL for cited sources.\n"
        "4. Never invent, extrapolate, or substitute another period if a requested period is missing.\n"
        "5. Never use [UNVERIFIED OCR] text for headline financial figures.\n"
        "6. If evidence is insufficient, say 'not found' clearly.\n\n"
        f"IMPORTANT NOTES / MISSING DATA:\n{notes_block}\n\n"
        f"EVIDENCE:\n{evidence_text}\n\n"
        f"QUESTION: {question}\n"
    )
    try:
        client = genai.Client(api_key=settings.GOOGLE_API_KEY)
        resp = client.models.generate_content(model=settings.AI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        if not text:
            return "", f"Gemini ({settings.AI_MODEL}) returned an empty response."
        return text, None
    except Exception as exc:
        logger.warning("Gemini synthesis failed (%s): %s", settings.AI_MODEL, exc)
        return "", f"Gemini generation failed ({type(exc).__name__}): {exc}"


def _build_extracted_fallback(
    figures: list[FinancialFigure],
    chunks: list[RetrievedChunk],
    notes: list[str],
    llm_error: str,
) -> str:
    """Return clear error banner + extracted evidence when Gemini fails (never fabricates)."""
    parts = [f"LLM unavailable ({llm_error}). Returning verified extracted evidence only:"]
    if notes:
        parts.append("\nNotes:\n" + "\n".join(f"- {n}" for n in notes))
    if figures:
        parts.append(
            "\nStructured Figures:\n"
            + "\n".join(
                f"- {f.ticker} {f.period_label} {f.label}: {f.formatted_value()} ({f.method}, {f.source_url})"
                for f in figures
            )
        )
    if chunks:
        parts.append(
            "\nTop Passages:\n"
            + "\n".join(
                f"- [{c.ticker} {c.form} {c.fiscal_period}, {c.section}]: {c.text[:240]}..."
                for c in chunks[:4]
            )
        )
    return "\n".join(parts)


class FinanceQAService:
    """Orchestrates full Phase 5 financial question answering."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        use_reranker: bool = True,
        synthesize: bool = True,
    ) -> None:
        self.db = db
        self.resolver = DynamicEntityResolver(db)
        self.temporal = TemporalParser()
        self.financials = FinancialsService(db)
        self.retriever = HybridFinanceRetriever(db, use_reranker=use_reranker)
        self.synthesize = synthesize

    async def answer_question(
        self,
        question: str,
        *,
        tickers: list[str] | None = None,
        prose_top_k: int = 4,
        table_top_k: int = 4,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ent_res = await self.resolver.resolve_all(question, explicit_tickers=tickers)
        indexed_entities = [e for e in ent_res.resolved if e.is_indexed]
        unindexed_entities = [e for e in ent_res.resolved if not e.is_indexed]

        intent = classify_intent(question, entity_count=len(ent_res.resolved))

        # Case 1: Unknown company (not in DB or SEC) or real SEC company not indexed yet.
        if not indexed_entities:
            if unindexed_entities:
                names = ", ".join(f"{e.name} ({e.ticker}, CIK {e.cik})" for e in unindexed_entities)
                msg = (
                    f"Resolved via SEC EDGAR, but not currently indexed in the local database: {names}. "
                    "Please ingest its filings before querying."
                )
            elif ent_res.unresolved_mentions:
                msg = (
                    f"Company not found in the local database or SEC EDGAR ticker registry: "
                    f"{', '.join(ent_res.unresolved_mentions)}. No data was invented."
                )
            else:
                msg = (
                    "Could not identify a specific SEC company in your question. "
                    "Please specify a company name or ticker symbol."
                )
            return {
                "answer": msg,
                "intent": intent,
                "resolved_entities": [e.__dict__ for e in ent_res.resolved],
                "unresolved_mentions": ent_res.unresolved_mentions,
                "detected_periods": [],
                "missing_periods": [],
                "figures": [],
                "citations": [],
                "notes": [msg],
                "llm_error": None,
                "model": settings.AI_MODEL,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        metrics_wanted = requested_metrics(question)
        all_figures: list[FinancialFigure] = []
        all_chunks: list[RetrievedChunk] = []
        detected_labels: list[str] = []
        missing_labels: list[str] = []
        notes: list[str] = []

        if unindexed_entities:
            notes.append(
                "Note: the following mentioned companies exist in SEC EDGAR but are not indexed yet: "
                + ", ".join(f"{e.name} ({e.ticker})" for e in unindexed_entities)
            )

        for entity in indexed_entities:
            comp = (
                await self.db.execute(select(Company).where(Company.ticker == entity.ticker))
            ).scalar_one()
            q_refs, a_refs, _ = await self.financials.get_company_index_summary(comp.id)
            t_res = self.temporal.resolve_against_indexed(
                question,
                indexed_quarters=q_refs,
                indexed_annuals=a_refs,
                fiscal_year_end=comp.fiscal_year_end,
            )
            notes.extend(f"{comp.ticker}: {n}" for n in t_res.notes)
            for p in t_res.requested:
                lbl = f"{comp.ticker} {p.label}"
                if lbl not in detected_labels:
                    detected_labels.append(lbl)
            for p in t_res.missing:
                lbl = f"{comp.ticker} {p.label}"
                if lbl not in missing_labels:
                    missing_labels.append(lbl)
                notes.append(
                    f"MISSING PERIOD: {comp.ticker} {p.label} is not indexed in the database. "
                    "Do NOT substitute another period."
                )

            # Strictly refuse falling back to other periods when ALL requested periods are missing.
            if t_res.requested and not t_res.available_matched:
                continue

            target_periods = t_res.available_matched if t_res.available_matched else None

            # Structured XBRL figures + code calculations.
            comp_figs: list[FinancialFigure] = []
            if metrics_wanted:
                fig_periods = target_periods if target_periods is not None else sorted(q_refs, key=lambda x: x.sort_key())[-4:]
                if t_res.is_ttm and len(fig_periods) == 4:
                    for m_key in metrics_wanted:
                        ttm_fig, ttm_note = await self.financials.compute_ttm(comp, m_key, fig_periods)
                        if ttm_fig is not None:
                            comp_figs.append(ttm_fig)
                        elif ttm_note:
                            notes.append(ttm_note)
                else:
                    for p in fig_periods:
                        for m_key in metrics_wanted:
                            fig, note = await self.financials.get_figure_for_period(comp, m_key, p)
                            if fig is not None:
                                comp_figs.append(fig)
                            elif note:
                                notes.append(note)

                if wants_margin(question):
                    comp_figs.extend(self.financials.compute_margins(comp_figs))
                if wants_growth(question):
                    comp_figs.extend(self.financials.compute_yoy_growth(comp_figs))
                all_figures.extend(comp_figs)

            # Separate prose and table hybrid retrieval (pre-filtered BEFORE ranking).
            forms_filter = ["10-K", "10-Q"] if intent == "risk" else None
            per_co_prose = max(2, prose_top_k // max(1, len(indexed_entities)))
            per_co_table = max(2, table_top_k // max(1, len(indexed_entities)))
            retrieved = await self.retriever.retrieve_for_company(
                company_id=comp.id,
                query=question,
                periods=target_periods,
                forms=forms_filter,
                prose_top_k=per_co_prose,
                table_top_k=per_co_table,
            )
            all_chunks.extend(retrieved["table"])
            all_chunks.extend(retrieved["prose"])

        # Pure missing-period refusal (never call LLM to guess or fall back to other periods).
        if missing_labels and not all_figures and not all_chunks:
            msg = (
                f"Requested period(s) not found in indexed filings: {', '.join(missing_labels)}. "
                "I will not fall back to other periods."
            )
            return {
                "answer": msg,
                "intent": intent,
                "resolved_entities": [e.__dict__ for e in ent_res.resolved],
                "unresolved_mentions": ent_res.unresolved_mentions,
                "detected_periods": detected_labels,
                "missing_periods": missing_labels,
                "figures": [],
                "citations": [],
                "notes": notes,
                "llm_error": None,
                "model": settings.AI_MODEL,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        evidence_text, citations = _format_evidence_block(all_figures, all_chunks)

        llm_error: str | None = None
        if self.synthesize:
            answer, llm_error = _synthesize_with_gemini(question, evidence_text, notes)
            if llm_error:
                answer = _build_extracted_fallback(all_figures, all_chunks, notes, llm_error)
        else:
            answer = evidence_text or "No matching evidence found."

        return {
            "answer": answer,
            "intent": intent,
            "resolved_entities": [e.__dict__ for e in ent_res.resolved],
            "unresolved_mentions": ent_res.unresolved_mentions,
            "detected_periods": detected_labels,
            "missing_periods": missing_labels,
            "figures": [f.to_dict() for f in all_figures],
            "citations": citations,
            "notes": notes,
            "llm_error": llm_error,
            "model": settings.AI_MODEL,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
