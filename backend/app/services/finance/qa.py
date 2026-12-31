"""End-to-end grounded financial QA orchestrator (Phase 5 + Phase 6).

Coordinates:
1. Dynamic entity resolution (DB + SEC ``company_tickers.json``, no fixed map).
2. Intent classification + temporal parsing validated strictly against ``filings``.
3. Headline figures from ``xbrl_facts`` (plus derived Q4, TTM, margins, YoY growth in code).
4. Separate ``prose`` and ``table`` hybrid retrieval (pgvector + Postgres FTS + RRF + CrossEncoder).
5. Gemini synthesis with timeout, 1 brief retry, 1 fallback model, and clickable SEC links.
6. Honest extracted-evidence fallback on Gemini failure (never raw JSON, never fabricated).
7. Phase 6 hallucination verification (numeric grounding 1% + scale/currency/company/period,
   calculation audit, source attribution, LLM judge, refuse below ``0.65`` faithfulness).
8. Per-step latency instrumentation (``timings_ms``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from google import genai
from google.genai import types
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
from app.services.finance.verification import build_refusal_message, verify_answer

logger = logging.getLogger(__name__)


def format_friendly_llm_error(exc: Exception, model_name: str = "") -> str:
    """Convert raw provider/JSON errors into a clean human-readable message."""
    raw = str(exc)
    low = raw.lower()
    if "503" in raw or "unavailable" in low or "high demand" in low:
        return f"The AI service ({model_name or 'Gemini'}) is temporarily overloaded (503)."
    if "429" in raw or "quota" in low or "rate" in low or "resource_exhausted" in low:
        return f"The AI service ({model_name or 'Gemini'}) hit a temporary rate limit (429)."
    if "timeout" in low or "deadline" in low:
        return f"The AI service ({model_name or 'Gemini'}) timed out."
    return f"The AI service ({model_name or 'Gemini'}) encountered a temporary error ({type(exc).__name__})."


def _is_transient_gemini_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(
        tok in s
        for tok in ("503", "429", "unavailable", "deadline", "timeout", "overloaded", "resource_exhausted")
    )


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


def _synthesize_with_gemini(
    question: str,
    evidence_text: str,
    notes: list[str],
    *,
    client_factory: Any | None = None,
    fixed_model: str | None = None,
    allow_fallback: bool = True,
    before_attempt: Any | None = None,
) -> tuple[str, str | None, str]:
    """Call Gemini with timeout, 1 brief retry on transient error, and optional fallback model.

    When ``fixed_model`` is given and ``allow_fallback=False``, strictly stays on
    ``fixed_model`` with NO silent switching (for reproducible Phase 8 benchmarks).
    When provided, ``before_attempt(model_name, attempt_index)`` is called before
    EVERY HTTP attempt (including retries) so rate limits and retry budgets count
    every request accurately.
    Returns ``(answer_text, friendly_error_or_None, model_used)``.
    """
    primary = fixed_model or settings.AI_MODEL
    if not settings.GOOGLE_API_KEY and client_factory is None:
        return "", "GOOGLE_API_KEY is not configured.", primary

    notes_block = "\n".join(f"- {n}" for n in notes) if notes else "None."
    prompt = (
        "You are a precise SEC financial research analyst.\n"
        "Answer the user's question using ONLY the verified evidence below.\n"
        "Strict rules:\n"
        "1. Use exact values from VERIFIED STRUCTURED FIGURES when present. Label derived Q4 values as 'derived'.\n"
        "2. Attach inline citations [1], [2], etc. AND clickable markdown SEC links like "
        "[AAPL 10-Q FY2023 Q3](https://www.sec.gov/...) matching the exact URLs in EVIDENCE.\n"
        "3. End with a short '### Sources' section listing each cited filing's form, fiscal period, "
        "period-end date, section, and clickable SEC markdown link.\n"
        "4. Never invent, extrapolate, or substitute another period if a requested period is missing.\n"
        "5. Never use [UNVERIFIED OCR] text for headline financial figures.\n"
        "6. If evidence is insufficient, say 'not found' clearly.\n\n"
        f"IMPORTANT NOTES / MISSING DATA:\n{notes_block}\n\n"
        f"EVIDENCE:\n{evidence_text}\n\n"
        f"QUESTION: {question}\n"
    )

    # Attempt sequence: primary -> brief retry of primary (on transient error) -> explicit fallback chain.
    attempts: list[tuple[str, float]] = [(primary, 0.0), (primary, 1.5)]
    if allow_fallback:
        fallback_order = list(getattr(settings, "AI_FALLBACK_MODELS", []) or [])
        if settings.AI_FALLBACK_MODEL and settings.AI_FALLBACK_MODEL not in fallback_order:
            fallback_order.insert(0, settings.AI_FALLBACK_MODEL)
        for fb in fallback_order:
            if fb and fb != primary:
                attempts.append((fb, 0.0))

    last_friendly = ""
    tried_fallback = False

    for idx, (model_name, backoff_s) in enumerate(attempts):
        if model_name != primary:
            tried_fallback = True
        if backoff_s > 0:
            time.sleep(backoff_s)
        if before_attempt is not None:
            before_attempt(model_name, idx)
        try:
            if client_factory is not None:
                client = client_factory(model_name)
            else:
                client = genai.Client(
                    api_key=settings.GOOGLE_API_KEY,
                    http_options=types.HttpOptions(timeout=settings.GEMINI_TIMEOUT_MS),
                )
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (resp.text or "").strip()
            if not text:
                last_friendly = f"The AI service ({model_name}) returned an empty response."
                continue
            return text, None, model_name
        except Exception as exc:
            last_friendly = format_friendly_llm_error(exc, model_name)
            logger.warning("Gemini attempt %d (%s) failed: %s", idx + 1, model_name, last_friendly)
            # If error is non-transient (e.g. invalid API key), stop retrying primary.
            if not _is_transient_gemini_error(exc) and idx == 0 and not tried_fallback:
                break

    return "", last_friendly or "The AI service is temporarily unavailable.", primary


def _build_extracted_fallback(
    figures: list[FinancialFigure],
    chunks: list[RetrievedChunk],
    notes: list[str],
    friendly_error: str,
) -> str:
    """Return a clean human-readable notice + verified figures with clickable SEC links."""
    parts = [f"{friendly_error} Showing verified figures and filing citations directly:"]
    if notes:
        parts.append("\n**Notes**\n" + "\n".join(f"- {n}" for n in notes))
    if figures:
        parts.append("\n**Verified SEC XBRL Figures**")
        for idx, f in enumerate(figures, start=1):
            derived_tag = " *(derived)*" if f.is_derived else ""
            formula_tag = f" — `{f.formula}`" if f.formula else ""
            parts.append(
                f"- [{idx}] **{f.ticker} {f.period_label} {f.label}:** {f.formatted_value()}{derived_tag}{formula_tag} "
                f"— [{f.form} {f.period_label}]({f.source_url})"
            )
    if chunks:
        parts.append("\n**Top Retrieved Passages**")
        base_id = len(figures)
        for offset, c in enumerate(chunks[:4], start=1):
            cid = base_id + offset
            ocr_tag = " *(UNVERIFIED OCR)*" if c.unverified_ocr else ""
            parts.append(
                f"- [{cid}] **{c.ticker} {c.form} {c.fiscal_period}** ({c.section}){ocr_tag}: "
                f"{c.text[:220]}... — [{c.form} {c.fiscal_period}]({c.source_url})"
            )
    return "\n".join(parts)


def build_chart_data(figures: list[dict[str, Any]], intent: str) -> dict[str, Any] | None:
    """Build Recharts-ready ``chart_data`` strictly from verified XBRL/calculated figures."""
    usd_figs = [f for f in figures if f.get("unit") == "USD"]
    if len(usd_figs) < 2:
        return None

    tickers = sorted({str(f["ticker"]) for f in usd_figs})
    metrics = sorted({str(f["metric"]) for f in usd_figs})

    # Convert USD to billions for crisp readable chart axes.
    def _to_b(val_str: str) -> float:
        return round(float(val_str) / 1e9, 3)

    if len(tickers) >= 2:
        # Cross-company comparison bar chart.
        rows = []
        for t in tickers:
            row: dict[str, Any] = {"label": t}
            for m in metrics:
                match = next((f for f in usd_figs if f["ticker"] == t and f["metric"] == m), None)
                if match:
                    row[m] = _to_b(match["value"])
            rows.append(row)
        return {
            "chart_type": "bar",
            "title": f"{' vs '.join(tickers)} Financial Comparison ($B)",
            "unit": "USD billions",
            "x_key": "label",
            "series": [{"key": m, "label": m.replace("_", " ").title()} for m in metrics],
            "data": rows,
        }

    # Single-company trend chart across periods.
    periods_ordered: list[str] = []
    for f in usd_figs:
        pl = str(f["period_label"])
        if pl not in periods_ordered:
            periods_ordered.append(pl)
    if len(periods_ordered) < 2:
        return None
    rows = []
    for pl in periods_ordered:
        row = {"label": pl}
        for m in metrics:
            match = next((f for f in usd_figs if f["period_label"] == pl and f["metric"] == m), None)
            if match:
                row[m] = _to_b(match["value"])
        rows.append(row)
    return {
        "chart_type": "line" if intent == "trend" else "bar",
        "title": f"{tickers[0]} Financial Trend ($B)",
        "unit": "USD billions",
        "x_key": "label",
        "series": [{"key": m, "label": m.replace("_", " ").title()} for m in metrics],
        "data": rows,
    }


class FinanceQAService:
    """Orchestrates full Phase 5 + Phase 6 grounded financial question answering."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        use_reranker: bool = True,
        synthesize: bool = True,
        run_verification: bool = True,
        run_llm_judge: bool = True,
        fixed_model: str | None = None,
        judge_model: str | None = None,
        allow_fallback: bool = True,
        before_attempt: Any | None = None,
    ) -> None:
        self.db = db
        self.resolver = DynamicEntityResolver(db)
        self.temporal = TemporalParser()
        self.financials = FinancialsService(db)
        self.retriever = HybridFinanceRetriever(db, use_reranker=use_reranker)
        self.synthesize = synthesize
        self.run_verification = run_verification
        self.run_llm_judge = run_llm_judge
        self.fixed_model = fixed_model
        self.judge_model = judge_model
        self.allow_fallback = allow_fallback
        self.before_attempt = before_attempt

    async def answer_question(
        self,
        question: str,
        *,
        tickers: list[str] | None = None,
        prose_top_k: int = 4,
        table_top_k: int = 4,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        async def _emit(step: str, detail: str) -> None:
            if progress_callback is not None:
                await progress_callback(step, detail)

        t_start = time.perf_counter()
        timings: dict[str, float] = {
            "entity_resolution_ms": 0.0,
            "temporal_and_db_ms": 0.0,
            "xbrl_financials_ms": 0.0,
            "embedding_ms": 0.0,
            "pgvector_fts_rrf_ms": 0.0,
            "rerank_ms": 0.0,
            "gemini_synthesis_ms": 0.0,
            "verification_ms": 0.0,
            "llm_judge_ms": 0.0,
            "total_ms": 0.0,
        }

        await _emit("resolving", "Resolving company and fiscal period...")
        t_ent = time.perf_counter()
        ent_res = await self.resolver.resolve_all(question, explicit_tickers=tickers)
        timings["entity_resolution_ms"] = round((time.perf_counter() - t_ent) * 1000, 1)

        indexed_entities = [e for e in ent_res.resolved if e.is_indexed]
        unindexed_entities = [e for e in ent_res.resolved if not e.is_indexed]
        intent = classify_intent(question, entity_count=len(ent_res.resolved))

        # Case 1: Unknown company or real SEC company not indexed yet.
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
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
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
                "verification": None,
                "chart_data": None,
                "llm_error": None,
                "model": settings.AI_MODEL,
                "latency_ms": timings["total_ms"],
                "timings_ms": timings,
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
            t_tmp = time.perf_counter()
            comp = (
                await self.db.execute(select(Company).where(Company.ticker == entity.ticker))
            ).scalar_one()
            q_refs, a_refs, _ = await self.financials.get_company_index_summary(comp.id)
            eightk_q_refs = await self.financials.get_indexed_8k_quarters(comp.id)
            combined_q_refs = sorted(set(q_refs) | set(eightk_q_refs), key=lambda x: x.sort_key())
            t_res = self.temporal.resolve_against_indexed(
                question,
                indexed_quarters=combined_q_refs,
                indexed_annuals=a_refs,
                fiscal_year_end=comp.fiscal_year_end,
            )
            timings["temporal_and_db_ms"] = round(
                timings["temporal_and_db_ms"] + (time.perf_counter() - t_tmp) * 1000, 1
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

            if t_res.requested and not t_res.available_matched:
                continue

            target_periods = t_res.available_matched if t_res.available_matched else None

            await _emit("xbrl", f"Fetching verified SEC XBRL facts for {entity.ticker}...")
            t_xbrl = time.perf_counter()
            comp_figs: list[FinancialFigure] = []
            if metrics_wanted:
                fig_periods = (
                    target_periods
                    if target_periods is not None
                    else sorted(q_refs, key=lambda x: x.sort_key())[-4:]
                )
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
            timings["xbrl_financials_ms"] = round(
                timings["xbrl_financials_ms"] + (time.perf_counter() - t_xbrl) * 1000, 1
            )

            forms_filter = ["10-K", "10-Q"] if intent == "risk" else None
            per_co_prose = max(2, prose_top_k // max(1, len(indexed_entities)))
            per_co_table = max(2, table_top_k // max(1, len(indexed_entities)))
            await _emit("retrieving", f"Searching {entity.ticker} prose & tables (pgvector + FTS + RRF)...")
            retrieved = await self.retriever.retrieve_for_company(
                company_id=comp.id,
                query=question,
                periods=target_periods,
                forms=forms_filter,
                prose_top_k=per_co_prose,
                table_top_k=per_co_table,
            )
            for k in ("embedding_ms", "pgvector_fts_rrf_ms", "rerank_ms"):
                timings[k] = round(timings[k] + self.retriever.last_timings_ms.get(k, 0.0), 1)
            all_chunks.extend(retrieved["table"])
            all_chunks.extend(retrieved["prose"])

        # Pure missing-period refusal.
        if missing_labels and not all_figures and not all_chunks:
            msg = (
                f"Requested period(s) not found in indexed filings: {', '.join(missing_labels)}. "
                "I will not fall back to other periods."
            )
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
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
                "verification": None,
                "chart_data": None,
                "llm_error": None,
                "model": settings.AI_MODEL,
                "latency_ms": timings["total_ms"],
                "timings_ms": timings,
            }

        evidence_text, citations = _format_evidence_block(all_figures, all_chunks)
        fig_dicts = [f.to_dict() for f in all_figures]
        chart_data = build_chart_data(fig_dicts, intent)

        llm_error: str | None = None
        model_used = self.fixed_model or settings.AI_MODEL
        if self.synthesize:
            await _emit("synthesizing", f"Synthesizing grounded answer ({model_used})...")
            t_llm = time.perf_counter()
            answer, llm_error, model_used = await asyncio.to_thread(
                _synthesize_with_gemini,
                question,
                evidence_text,
                notes,
                fixed_model=self.fixed_model,
                allow_fallback=self.allow_fallback,
                before_attempt=self.before_attempt,
            )
            timings["gemini_synthesis_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)
            if llm_error:
                answer = _build_extracted_fallback(all_figures, all_chunks, notes, llm_error)
        else:
            answer = evidence_text or "No matching evidence found."

        # Phase 6: Run verification checks off the event loop (so WS keepalive stays alive!).
        verification: dict[str, Any] | None = None
        if self.run_verification and self.synthesize and not llm_error:
            await _emit("verifying", "Verifying numbers, period/company bindings, and citations...")
            verification = await asyncio.to_thread(
                verify_answer,
                question=question,
                answer=answer,
                entities=[e.__dict__ for e in ent_res.resolved],
                figures=fig_dicts,
                citations=citations,
                evidence_text=evidence_text,
                run_llm_judge=self.run_llm_judge,
                judge_model=self.judge_model,
                allow_judge_fallback=self.allow_fallback,
                before_judge_attempt=self.before_attempt,
            )
            timings["verification_ms"] = verification["total_verification_ms"]
            timings["llm_judge_ms"] = verification["llm_judge"]["latency_ms"]
            if verification["refused"]:
                answer = build_refusal_message(verification, fig_dicts)

        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        return {
            "answer": answer,
            "intent": intent,
            "resolved_entities": [e.__dict__ for e in ent_res.resolved],
            "unresolved_mentions": ent_res.unresolved_mentions,
            "detected_periods": detected_labels,
            "missing_periods": missing_labels,
            "figures": fig_dicts,
            "citations": citations,
            "notes": notes,
            "verification": verification,
            "chart_data": chart_data,
            "llm_error": llm_error,
            "model": model_used,
            "latency_ms": timings["total_ms"],
            "timings_ms": timings,
        }
