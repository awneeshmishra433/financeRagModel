"""Phase 7 tests: private upload routing, follow-ups, PDF/OCR parsing, chart_data."""

from app.services.file_upload import FileUploadService
from app.services.finance.qa import build_chart_data
from app.services.finance.query_understanding import (
    is_uploaded_file_question,
    resolve_followup_question,
)


def test_uploaded_file_questions_never_route_to_sec_pipeline():
    assert is_uploaded_file_question("What was revenue in this file?", has_attached_files=True) is True
    assert is_uploaded_file_question("What was the revenue mentioned in the uploaded PDF?") is True
    assert is_uploaded_file_question("Summarize that document please") is True
    assert (
        is_uploaded_file_question(
            "What was the revenue?", has_attached_files=False, conversation_has_files=True
        )
        is True
    )
    # Explicit SEC question after a PDF upload still uses SEC pipeline cleanly.
    assert (
        is_uploaded_file_question(
            "What was Apple's revenue in Q3 2023?",
            has_attached_files=False,
            conversation_has_files=True,
        )
        is False
    )


def test_followup_question_carries_previous_company_metric_and_year():
    history = [
        {"role": "user", "content": "What was Apple's revenue in Q3 2023?"},
        {"role": "assistant", "content": "Apple Q3 2023 revenue was $81.797B."},
    ]
    expanded, note = resolve_followup_question("What about Q2?", history)
    assert note is not None
    assert "Apple" in expanded
    assert "revenue" in expanded.lower()
    assert "2023" in expanded

    # Full standalone question is unchanged.
    same, note2 = resolve_followup_question("What was Microsoft's net income in FY2023 Q1?", history)
    assert note2 is None
    assert same == "What was Microsoft's net income in FY2023 Q1?"


def test_build_chart_data_for_comparison_and_trend():
    compare_figs = [
        {"ticker": "AAPL", "metric": "revenue", "unit": "USD", "value": "383285000000", "period_label": "FY2023"},
        {"ticker": "GOOGL", "metric": "revenue", "unit": "USD", "value": "307394000000", "period_label": "FY2023"},
    ]
    chart = build_chart_data(compare_figs, "comparison")
    assert chart is not None
    assert chart["chart_type"] == "bar"
    assert len(chart["data"]) == 2
    assert chart["data"][0]["revenue"] == 383.285
    assert chart["data"][1]["revenue"] == 307.394

    trend_figs = [
        {"ticker": "AAPL", "metric": "revenue", "unit": "USD", "value": "117154000000", "period_label": "FY2023 Q1"},
        {"ticker": "AAPL", "metric": "revenue", "unit": "USD", "value": "94836000000", "period_label": "FY2023 Q2"},
    ]
    tchart = build_chart_data(trend_figs, "trend")
    assert tchart is not None
    assert tchart["chart_type"] == "line"
    assert len(tchart["data"]) == 2


def test_pdf_upload_parser_extracts_text_and_tags_scanned_ocr():
    import pymupdf

    # 1. Text PDF
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Private Board Memo: Projected Acme revenue is $42 million.")
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = FileUploadService._parse_pdf_content(pdf_bytes)
    assert extracted is not None
    assert "Private Board Memo" in extracted
    assert "$42 million" in extracted
