"""Phase 5 unit tests: 8-K period labels, OCR guard, temporal parser, RRF, financials, fallback."""

from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

from app.services.finance.chunker import FilingChunker
from app.services.finance.financials import (
    FinancialFigure,
    FinancialsService,
    _table_fallback_figure,
    requested_metrics,
)
from app.services.finance.html_parser import ParsedProseBlock
from app.services.finance.period_8k import extract_8k_reported_period
from app.services.finance.qa import _build_extracted_fallback
from app.services.finance.query_understanding import (
    FiscalPeriodRef,
    TemporalParser,
    calendar_date_to_fiscal_period,
    classify_intent,
    rewrite_query_for_fts,
)
from app.services.finance.retrieval import reciprocal_rank_fusion


def _word_counter(text: str) -> int:
    return len(text.split()) + 2


# --- 1. 8-K reported period extraction ---


def test_8k_aapl_uses_quarter_ended_date_not_filing_date():
    html = (
        "<html><body><h1>Apple Reports First Quarter Results</h1>"
        "<p>Apple today announced financial results for its fiscal 2022 first quarter ended "
        "December 25, 2021. Consolidated Statements of Operations...</p></body></html>"
    )
    res = extract_8k_reported_period(
        html,
        filing_date=date(2022, 1, 27),
        fiscal_year_end="0925",
        exhibit_filename="a8-kex991q1202212252021.htm",
    )
    assert res.classification == "earnings"
    assert res.fiscal_year == 2022
    assert res.fiscal_quarter == 1
    assert res.period_end == date(2021, 12, 25)


def test_8k_msft_june_fye_period_mapping():
    html = (
        "<html><body><p>Microsoft Cloud Strength Fuels Second Quarter Results. "
        "Income Statements. For the quarter ended December 31, 2021, revenue was $51.7 billion.</p>"
        "</body></html>"
    )
    res = extract_8k_reported_period(
        html,
        filing_date=date(2022, 1, 25),
        fiscal_year_end="0630",
        exhibit_filename="d299919dex991.htm",
    )
    assert res.classification == "earnings"
    assert res.fiscal_year == 2022
    assert res.fiscal_quarter == 2  # Dec 2021 is Q2 of FY2022 for June-FYE Microsoft!
    assert res.period_end == date(2021, 12, 31)


def test_8k_googl_blog_post_flagged_non_earnings():
    html = (
        "<html><body><p>Today we shared a blog post regarding AI research consolidation "
        "and updated segment reporting notes.</p></body></html>"
    )
    res = extract_8k_reported_period(
        html,
        filing_date=date(2023, 4, 20),
        fiscal_year_end="1231",
        exhibit_filename="googex991q12023blogpost.htm",
    )
    assert res.classification == "non_earnings"
    assert res.fiscal_year is None
    assert res.fiscal_quarter is None


def test_8k_earnings_release_mentioning_blog_post_stays_earnings():
    html = (
        "<html><body><h1>Alphabet Announces First Quarter 2023 Results</h1>"
        "<p>Consolidated Statements of Income for the quarter ended March 31, 2023. "
        "As announced in an April 20 blog post, we updated certain AI team structures.</p>"
        "</body></html>"
    )
    res = extract_8k_reported_period(
        html,
        filing_date=date(2023, 4, 25),
        fiscal_year_end="1231",
        exhibit_filename="googexhibit991q12023.htm",
    )
    assert res.classification == "earnings"
    assert res.fiscal_year == 2023
    assert res.fiscal_quarter == 1
    assert res.period_end == date(2023, 3, 31)


def test_aapl_52_53_week_quarter_end_spillover():
    assert calendar_date_to_fiscal_period(date(2023, 4, 1), "0925") == FiscalPeriodRef(2023, 2)
    assert calendar_date_to_fiscal_period(date(2023, 7, 1), "0925") == FiscalPeriodRef(2023, 3)
    assert calendar_date_to_fiscal_period(date(2023, 9, 30), "0925") == FiscalPeriodRef(2023, 4)
    assert calendar_date_to_fiscal_period(date(2023, 12, 30), "0925") == FiscalPeriodRef(2024, 1)


def test_8k_unclear_earnings_without_period_never_guesses_filing_date():
    html = (
        "<html><body><p>Preliminary financial results and commentary will be discussed "
        "on our upcoming investor call.</p></body></html>"
    )
    res = extract_8k_reported_period(
        html,
        filing_date=date(2023, 7, 15),
        fiscal_year_end="1231",
        exhibit_filename="release.htm",
    )
    assert res.classification == "unclear"
    assert res.fiscal_year is None
    assert res.fiscal_quarter is None


# --- 2. OCR unverified labeling & headline-figure guard ---


def test_chunker_marks_ocr_blocks_unverified():
    chunker = FilingChunker(max_wordpieces=256, token_counter=_word_counter)
    blocks = [
        ParsedProseBlock(
            block_index=0,
            section="PDF Page 1 (Unverified OCR)",
            heading="Page 1",
            text="[UNVERIFIED OCR] Total revenue was $100,000 million according to the scan.",
            anchor="page-1",
            is_ocr=True,
        )
    ]
    drafts = chunker.chunk_prose(
        blocks,
        company_name="Acme Corp",
        ticker="ACME",
        form="PDF",
        accession_number="doc-1",
        filing_date=date(2023, 5, 1),
        fiscal_year=2023,
        fiscal_quarter=1,
        period_end=date(2023, 3, 31),
        source_url="https://example.com/scan.pdf",
    )
    assert len(drafts) == 1
    assert drafts[0].metadata_json["unverified_ocr"] is True
    assert drafts[0].metadata_json["source_method"] == "ocr_unverified"
    assert "UNVERIFIED OCR" in drafts[0].text


def test_financials_table_fallback_skips_unverified_ocr_chunks():
    ocr_chunk = MagicMock()
    ocr_chunk.metadata_json = {"unverified_ocr": True}
    ocr_chunk.chunk_type = "table"
    ocr_chunk.section = "CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS"
    ocr_chunk.text = (
        "Units: (in millions)\nMetric: Total revenue\n"
        "  - Three Months Ended March 31, 2023: $999,999"
    )
    company = MagicMock(ticker="AAPL", name="Apple Inc.")
    filing = MagicMock(form="10-Q", accession_number="000-00", source_url="https://sec.gov")
    assert _table_fallback_figure([ocr_chunk], company=company, filing=filing, metric="revenue", period_label="FY2023 Q2") is None


# --- 3. Temporal parser, intent classifier, query rewriting ---


def test_msft_calendar_to_fiscal_mapping():
    assert calendar_date_to_fiscal_period(date(2022, 9, 30), "0630") == FiscalPeriodRef(2023, 1)
    assert calendar_date_to_fiscal_period(date(2022, 12, 31), "0630") == FiscalPeriodRef(2023, 2)
    assert calendar_date_to_fiscal_period(date(2023, 3, 31), "0630") == FiscalPeriodRef(2023, 3)
    assert calendar_date_to_fiscal_period(date(2023, 6, 30), "0630") == FiscalPeriodRef(2023, 4)


def test_temporal_parser_ttm_last_n_and_missing_period():
    tp = TemporalParser()
    indexed_q = [FiscalPeriodRef(2023, q) for q in (1, 2, 3, 4)]
    indexed_a = [FiscalPeriodRef(2023, None)]

    ttm = tp.resolve_against_indexed(
        "What is Apple trailing twelve months revenue?",
        indexed_quarters=indexed_q,
        indexed_annuals=indexed_a,
    )
    assert ttm.is_ttm is True
    assert ttm.available_matched == indexed_q

    last3 = tp.resolve_against_indexed(
        "Show revenue trend for the last 3 quarters",
        indexed_quarters=indexed_q,
        indexed_annuals=indexed_a,
    )
    assert last3.available_matched == [
        FiscalPeriodRef(2023, 2),
        FiscalPeriodRef(2023, 3),
        FiscalPeriodRef(2023, 4),
    ]

    missing = tp.resolve_against_indexed(
        "What was Apple revenue in Q2 2025?",
        indexed_quarters=indexed_q,
        indexed_annuals=indexed_a,
    )
    assert missing.available_matched == []
    assert missing.missing == [FiscalPeriodRef(2025, 2)]


def test_temporal_parser_derived_q4_note():
    tp = TemporalParser()
    res = tp.resolve_against_indexed(
        "What was Apple Q4 2023 net income?",
        indexed_quarters=[FiscalPeriodRef(2023, 1), FiscalPeriodRef(2023, 2), FiscalPeriodRef(2023, 3)],
        indexed_annuals=[FiscalPeriodRef(2023, None)],
    )
    assert res.available_matched == [FiscalPeriodRef(2023, 4)]
    assert any("derived" in n.lower() for n in res.notes)


def test_intent_classifier_and_query_rewrite():
    assert classify_intent("What was Apple's revenue in Q3 2023?") == "lookup"
    assert classify_intent("Show revenue trend over the last 4 quarters") == "trend"
    assert classify_intent("Compare Apple and Google net income", entity_count=2) == "comparison"
    assert classify_intent("What are Meta's major regulatory risks?") == "risk"
    assert classify_intent("What is management's outlook and sentiment?") == "sentiment"

    rewritten = rewrite_query_for_fts("What was Apple revenue and EPS?")
    assert "net sales" in rewritten.lower()
    assert "earnings per share" in rewritten.lower()


# --- 4. RRF fusion ---


def test_reciprocal_rank_fusion_combines_both_streams():
    vec = [("c1", 0.9, "p1"), ("c2", 0.8, "p2")]
    fts = [("c2", 2.0, "p2"), ("c3", 1.5, "p3")]
    fused = reciprocal_rank_fusion(vec, fts, rrf_k=60)
    # c2 appears in both lists so must rank #1!
    assert fused[0][0] == "c2"
    assert set(fused[0][4]) == {"vector", "fts"}
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-9


# --- 5. Financials code calculations & segment guard ---


def test_requested_metrics_rejects_partial_segment_queries():
    assert requested_metrics("What was Apple's iPhone revenue in Q3 2023?") == []
    assert requested_metrics("What was Microsoft's Azure revenue growth?") == []
    assert requested_metrics("What was Apple's revenue in Q3 2023?") == ["revenue"]
    assert requested_metrics("What was Apple's diluted EPS?") == ["diluted_eps"]


def test_margins_and_yoy_growth_computed_in_code():
    figs = [
        FinancialFigure(
            ticker="AAPL", company_name="Apple Inc.", metric="revenue", label="Revenue",
            value=Decimal("100"), unit="USD", period_label="FY2022 Q1",
            period_start=date(2021, 10, 1), period_end=date(2021, 12, 31),
            form="10-Q", accession_number="a1", source_url="https://sec.gov/1",
            concept="Revenues", method="SEC XBRL",
        ),
        FinancialFigure(
            ticker="AAPL", company_name="Apple Inc.", metric="revenue", label="Revenue",
            value=Decimal("120"), unit="USD", period_label="FY2023 Q1",
            period_start=date(2022, 10, 1), period_end=date(2022, 12, 31),
            form="10-Q", accession_number="a2", source_url="https://sec.gov/2",
            concept="Revenues", method="SEC XBRL",
        ),
        FinancialFigure(
            ticker="AAPL", company_name="Apple Inc.", metric="net_income", label="Net Income",
            value=Decimal("30"), unit="USD", period_label="FY2023 Q1",
            period_start=date(2022, 10, 1), period_end=date(2022, 12, 31),
            form="10-Q", accession_number="a2", source_url="https://sec.gov/2",
            concept="NetIncomeLoss", method="SEC XBRL",
        ),
    ]
    margins = FinancialsService.compute_margins(figs)
    assert len(margins) == 1
    assert margins[0].value == Decimal("25.00")

    growth = FinancialsService.compute_yoy_growth(figs)
    assert len(growth) == 1
    assert growth[0].value == Decimal("20.00")


# --- 6. Gemini failure fallback ---


def test_gemini_failure_fallback_shows_error_and_extracted_evidence():
    fig = FinancialFigure(
        ticker="AAPL", company_name="Apple Inc.", metric="revenue", label="Revenue",
        value=Decimal("81797000000"), unit="USD", period_label="FY2023 Q3",
        period_start=date(2023, 4, 2), period_end=date(2023, 7, 1),
        form="10-Q", accession_number="0000320193-23-000077",
        source_url="https://sec.gov/aapl", concept="Revenues", method="SEC XBRL",
    )
    msg = _build_extracted_fallback([fig], [], ["note 1"], "TimeoutError: deadline exceeded")
    assert "Showing verified figures" in msg
    assert "TimeoutError" in msg
    assert "$81.797B" in msg
    assert "[10-Q FY2023 Q3](https://sec.gov/aapl)" in msg
