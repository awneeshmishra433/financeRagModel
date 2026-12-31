"""Phase 6 tests: hallucination detection, attribution, code audit, chat routing, Gemini fallback."""

from unittest.mock import MagicMock, patch

from app.services.finance.qa import (
    _build_extracted_fallback,
    _synthesize_with_gemini,
    format_friendly_llm_error,
)
from app.services.finance.query_understanding import is_financial_research_question
from app.services.finance.verification import (
    build_refusal_message,
    verify_answer,
    verify_calculated_figures,
    verify_numeric_claims,
    verify_source_attribution,
)

_ENTITIES = [
    {"ticker": "AAPL", "name": "Apple Inc."},
    {"ticker": "GOOGL", "name": "Alphabet Inc."},
]

_FIGURES = [
    {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "metric": "revenue",
        "label": "Revenue",
        "value": "81797000000",
        "formatted_value": "$81.797B ($81,797,000,000)",
        "unit": "USD",
        "period_label": "FY2023 Q3",
        "method": "SEC XBRL",
        "form": "10-Q",
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm",
    },
    {
        "ticker": "GOOGL",
        "company_name": "Alphabet Inc.",
        "metric": "revenue",
        "label": "Revenue",
        "value": "76693000000",
        "formatted_value": "$76.693B ($76,693,000,000)",
        "unit": "USD",
        "period_label": "FY2023 Q3",
        "method": "SEC XBRL",
        "form": "10-Q",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1652044/000165204423000094/goog-20230930.htm",
    },
]

_CITATIONS = [
    {
        "id": 1,
        "chunk_type": "xbrl",
        "ticker": "AAPL",
        "fiscal_period": "FY2023 Q3",
        "source_url": _FIGURES[0]["source_url"],
        "excerpt": "Revenue: $81.797B",
    },
    {
        "id": 2,
        "chunk_type": "xbrl",
        "ticker": "GOOGL",
        "fiscal_period": "FY2023 Q3",
        "source_url": _FIGURES[1]["source_url"],
        "excerpt": "Revenue: $76.693B",
    },
]


# --- 1. Required 5 hallucination detection cases ---


def test_catches_wrong_number():
    ans = (
        f"Apple FY2023 Q3 revenue was $99.9 billion [1] "
        f"([AAPL 10-Q]({_FIGURES[0]['source_url']}))."
    )
    res = verify_answer(
        question="Apple Q3 2023 revenue?",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="Apple FY2023 Q3 revenue was $81.797B.",
        run_llm_judge=False,
    )
    assert res["numeric"]["issues"][0]["reason"] == "unsupported_number"
    assert res["refused"] is True
    assert res["faithfulness_score"] < 0.65


def test_catches_wrong_company():
    ans = (
        f"Google FY2023 Q3 revenue was $81.797 billion [2] "
        f"([GOOGL 10-Q]({_FIGURES[1]['source_url']}))."
    )
    res = verify_answer(
        question="Compare Apple and Google Q3 2023 revenue.",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B. GOOGL FY2023 Q3: $76.693B.",
        run_llm_judge=False,
    )
    assert any(i["reason"] == "wrong_company" for i in res["numeric"]["issues"])
    assert res["refused"] is True
    assert res["faithfulness_score"] < 0.65


def test_catches_wrong_period():
    ans = (
        f"Apple FY2022 Q1 revenue was $81.797 billion [1] "
        f"([AAPL 10-Q]({_FIGURES[0]['source_url']}))."
    )
    res = verify_answer(
        question="Apple Q3 2023 revenue?",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B.",
        run_llm_judge=False,
    )
    assert any(i["reason"] == "wrong_period" for i in res["numeric"]["issues"])
    assert res["refused"] is True
    assert res["faithfulness_score"] < 0.65


def test_catches_million_billion_swap():
    ans = (
        f"Apple FY2023 Q3 revenue was $81.797 million [1] "
        f"([AAPL 10-Q]({_FIGURES[0]['source_url']}))."
    )
    res = verify_answer(
        question="Apple Q3 2023 revenue?",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B.",
        run_llm_judge=False,
    )
    assert any(i["reason"] == "scale_mismatch" for i in res["numeric"]["issues"])
    assert res["refused"] is True
    assert res["faithfulness_score"] < 0.65


def test_catches_currency_and_bps_unit_mismatches():
    eur_res = verify_numeric_claims(
        "Apple FY2023 Q3 revenue was €81.797 billion [1].",
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
    )
    assert any(i["reason"] == "currency_mismatch" for i in eur_res["issues"])

    pct_figs = [
        {
            "ticker": "AAPL",
            "metric": "net_income_margin",
            "value": "24.30",
            "formatted_value": "24.30%",
            "unit": "%",
            "period_label": "FY2023 Q3",
        }
    ]
    bps_res = verify_numeric_claims(
        "Apple FY2023 Q3 net margin was 24.30 bps [1].",
        entities=_ENTITIES,
        figures=pct_figs,
        citations=_CITATIONS,
    )
    assert any(i["reason"] == "unit_mismatch" for i in bps_res["issues"])


def test_catches_unsupported_claim_via_llm_judge():
    ans = (
        f"Apple FY2023 Q3 revenue was $81.797 billion [1], and Tim Cook confirmed a secret acquisition "
        f"of three quantum computing labs in FY2024 ([AAPL 10-Q]({_FIGURES[0]['source_url']}))."
    )
    with patch(
        "app.services.finance.verification.judge_faithfulness_with_llm",
        return_value=(0.1, ["Secret acquisition of three quantum computing labs is unsupported"], None),
    ):
        # Default 0.65 threshold must refuse severely unsupported narrative claims.
        res = verify_answer(
            question="Apple Q3 2023 revenue?",
            answer=ans,
            entities=_ENTITIES,
            figures=_FIGURES,
            citations=_CITATIONS,
            evidence_text="AAPL FY2023 Q3 revenue was $81.797B.",
            run_llm_judge=True,
        )
    assert res["llm_judge"]["score"] == 0.1
    assert len(res["llm_judge"]["unsupported_claims"]) == 1
    assert res["refused"] is True
    msg = build_refusal_message(res, _FIGURES)
    assert "refused" in msg.lower()
    assert "Secret acquisition" in msg


def test_clean_grounded_answer_passes_with_verified_status():
    ans = (
        f"In FY2023 Q3, Apple revenue was $81.8 billion [1] "
        f"([AAPL 10-Q FY2023 Q3]({_FIGURES[0]['source_url']})). "
        f"Google revenue was $76.693B [2] "
        f"([GOOGL 10-Q FY2023 Q3]({_FIGURES[1]['source_url']})). "
        f"Apple led by $5.104B."
    )
    res = verify_answer(
        question="Compare Apple and Google Q3 2023 revenue.",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B. GOOGL FY2023 Q3: $76.693B.",
        run_llm_judge=False,
    )
    assert res["status"] == "verified"
    assert res["refused"] is False
    assert res["faithfulness_score"] >= 0.99


# --- 2. Calculated figures & source attribution ---


def test_verify_calculated_figures_passes_and_catches_tampering():
    good = [
        {
            "metric": "net_income_margin",
            "method": "calculated",
            "value": "25.00",
            "inputs": [{"value": "25"}, {"value": "100"}],
        },
        {
            "metric": "revenue_yoy_growth",
            "method": "calculated",
            "value": "20.00",
            "inputs": [{"value": "120"}, {"value": "100"}],
        },
        {
            "metric": "revenue_ttm",
            "method": "calculated",
            "value": "400",
            "inputs": [{"value": "90"}, {"value": "100"}, {"value": "100"}, {"value": "110"}],
        },
    ]
    assert verify_calculated_figures(good)["calculation_score"] == 1.0

    bad = [
        {
            "metric": "net_income_margin",
            "method": "calculated",
            "value": "40.00",
            "inputs": [{"value": "25"}, {"value": "100"}],
        }
    ]
    res = verify_calculated_figures(bad)
    assert res["calculation_score"] == 0.0
    assert len(res["failed"]) == 1


def test_source_attribution_catches_bad_ids_and_urls():
    bad = verify_source_attribution(
        "Apple earned $81.8B [99] (https://evil.example.com/fake).",
        _CITATIONS,
    )
    assert bad["invalid_citation_ids"] == [99]
    assert bad["invalid_urls"] == ["https://evil.example.com/fake"]
    assert bad["attribution_score"] < 0.5

    refused = verify_answer(
        question="Apple Q3 2023 revenue?",
        answer="Apple FY2023 Q3 revenue was $81.797 billion [99] (https://evil.example.com/fake).",
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B",
        run_llm_judge=False,
    )
    assert refused["refused"] is True
    assert refused["faithfulness_score"] < 0.65


def test_parenthetical_positive_restatement_and_ordinal_quarter_phrase():
    ans = (
        f"For the third fiscal quarter of 2023, Apple revenue was $81.797 billion ($81,797,000,000) [1] "
        f"([AAPL 10-Q FY2023 Q3]({_FIGURES[0]['source_url']}))."
    )
    res = verify_answer(
        question="Apple Q3 2023 revenue?",
        answer=ans,
        entities=_ENTITIES,
        figures=_FIGURES,
        citations=_CITATIONS,
        evidence_text="AAPL FY2023 Q3: $81.797B",
        run_llm_judge=False,
    )
    assert res["status"] == "verified"
    assert res["refused"] is False
    assert res["numeric"]["issues"] == []


# --- 3. Chat financial routing guard ---


def test_financial_routing_guard():
    assert is_financial_research_question("What was Apple's revenue in Q3 2023?") is True
    assert is_financial_research_question("Compare Apple and Google FY2023 net income") is True
    assert is_financial_research_question("What are MSFT risk factors in its 10-K?") is True
    assert is_financial_research_question("Write a short poem about rain") is False


# --- 4. Gemini 503 retry + fallback model + clean error formatting ---


def test_gemini_503_retries_then_uses_fallback_model():
    calls = []

    def fake_factory(model_name: str):
        calls.append(model_name)
        client = MagicMock()
        if model_name == "gemini-3.5-flash-lite":
            client.models.generate_content.side_effect = RuntimeError(
                '{"error": {"code": 503, "message": "high demand"}}'
            )
        else:
            resp = MagicMock()
            resp.text = "Fallback grounded answer [1]."
            client.models.generate_content.return_value = resp
        return client

    with patch("app.services.finance.qa.time.sleep"):
        text, err, model_used = _synthesize_with_gemini(
            "Apple Q3 2023 revenue?",
            "EVIDENCE",
            [],
            client_factory=fake_factory,
        )
    assert err is None
    assert text == "Fallback grounded answer [1]."
    assert model_used == "gemini-3.1-flash-lite"
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def test_friendly_error_never_leaks_raw_json():
    raw_exc = RuntimeError('{"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}')
    friendly = format_friendly_llm_error(raw_exc, "gemini-3.5-flash")
    assert "{" not in friendly
    assert "503" in friendly
    assert "temporarily overloaded" in friendly.lower()


def test_extracted_fallback_includes_clickable_sec_links():
    from datetime import date
    from decimal import Decimal

    from app.services.finance.financials import FinancialFigure

    fig = FinancialFigure(
        ticker="AAPL",
        company_name="Apple Inc.",
        metric="revenue",
        label="Revenue",
        value=Decimal("81797000000"),
        unit="USD",
        period_label="FY2023 Q3",
        period_start=date(2023, 4, 2),
        period_end=date(2023, 7, 1),
        form="10-Q",
        accession_number="0000320193-23-000077",
        source_url=_FIGURES[0]["source_url"],
        concept="Revenues",
        method="SEC XBRL",
    )
    msg = _build_extracted_fallback([fig], [], [], "The AI service (gemini-3.5-flash) is temporarily overloaded (503).")
    assert "{" not in msg
    assert "[10-Q FY2023 Q3](" in msg
    assert _FIGURES[0]["source_url"] in msg
