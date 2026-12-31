"""Unit tests for the 256-wordpiece FilingChunker with repeated table headers."""

from datetime import date

from app.services.finance.chunker import FilingChunker
from app.services.finance.html_parser import ParsedProseBlock, ParsedTable, ParsedTableRow


def _whitespace_tokens(text: str) -> int:
    # Deterministic proxy tokenizer (+2 for [CLS]/[SEP] special tokens).
    return len(text.split()) + 2


def test_table_splits_within_256_wordpieces_and_repeats_headers():
    rows = [
        ParsedTableRow(
            label=f"Revenue line item segment number {i}",
            values=[f"${1000 + i * 10:,}", f"${950 + i * 10:,}", f"${3000 + i * 25:,}"],
        )
        for i in range(25)
    ]
    table = ParsedTable(
        table_index=3,
        section="Item 1. Financial Statements",
        title="CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS",
        unit_note="(In millions, except per share amounts)",
        column_headers=[
            "Three Months Ended July 1, 2023",
            "Three Months Ended June 25, 2022",
            "Nine Months Ended July 1, 2023",
        ],
        rows=rows,
        anchor="ops-table",
    )

    chunker = FilingChunker(max_wordpieces=256, token_counter=_whitespace_tokens)
    chunks = chunker.chunk_tables(
        [table],
        company_name="Apple Inc.",
        ticker="AAPL",
        form="10-Q",
        accession_number="0000320193-23-000077",
        filing_date=date(2023, 8, 4),
        fiscal_year=2023,
        fiscal_quarter=3,
        period_end=date(2023, 7, 1),
        source_url="https://www.sec.gov/Archives/edgar/data/320193/test.htm",
    )

    assert len(chunks) > 1
    for idx, ch in enumerate(chunks):
        assert ch.token_count <= 256
        assert _whitespace_tokens(ch.text) <= 256
        assert "Company: Apple Inc. (AAPL)" in ch.text
        assert "Table: CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS" in ch.text
        assert "Units: (In millions, except per share amounts)" in ch.text
        assert ch.metadata_json["table_part"] == idx
        assert ch.metadata_json["table_parts_total"] == len(chunks)


def test_single_wide_row_splits_repeating_header_and_metric_label():
    col_count = 35
    table = ParsedTable(
        table_index=7,
        section="Item 2. MD&A",
        title="Disaggregated Revenue Schedule",
        unit_note="(In millions)",
        column_headers=[f"Region Segment Quarter Period {i}" for i in range(col_count)],
        rows=[
            ParsedTableRow(
                label="Total Disaggregated Net Revenue",
                values=[f"${i * 100:,}" for i in range(col_count)],
            )
        ],
    )
    chunker = FilingChunker(max_wordpieces=120, token_counter=_whitespace_tokens)
    chunks = chunker.chunk_tables(
        [table],
        company_name="Example Corp",
        ticker="EXMP",
        form="10-Q",
        accession_number="0000000001-23-000001",
        filing_date=date(2023, 5, 1),
        fiscal_year=2023,
        fiscal_quarter=1,
        period_end=date(2023, 3, 31),
        source_url="https://www.sec.gov/Archives/edgar/data/1/test.htm",
    )
    assert len(chunks) > 1
    for ch in chunks:
        assert ch.token_count <= 120
        assert "Table: Disaggregated Revenue Schedule" in ch.text
        assert "Metric: Total Disaggregated Net Revenue" in ch.text


def test_prose_splits_within_256_wordpieces_and_keys_are_deterministic():
    long_text = " ".join(
        f"Sentence {i} discusses operating margin trends, gross profit drivers, and cash flows."
        for i in range(45)
    )
    blocks = [
        ParsedProseBlock(
            block_index=0,
            section="Item 2. Management Discussion",
            heading="Results of Operations",
            text=long_text,
            anchor="mda-1",
        )
    ]
    chunker = FilingChunker(max_wordpieces=256, token_counter=_whitespace_tokens)
    run1 = chunker.create_chunks(
        tables=[],
        prose_blocks=blocks,
        company_name="Microsoft Corporation",
        ticker="MSFT",
        form="10-Q",
        accession_number="0000950170-23-014423",
        filing_date=date(2023, 4, 25),
        fiscal_year=2023,
        fiscal_quarter=3,
        period_end=date(2023, 3, 31),
        source_url="https://www.sec.gov/Archives/edgar/data/789019/test.htm",
    )
    run2 = chunker.create_chunks(
        tables=[],
        prose_blocks=blocks,
        company_name="Microsoft Corporation",
        ticker="MSFT",
        form="10-Q",
        accession_number="0000950170-23-014423",
        filing_date=date(2023, 4, 25),
        fiscal_year=2023,
        fiscal_quarter=3,
        period_end=date(2023, 3, 31),
        source_url="https://www.sec.gov/Archives/edgar/data/789019/test.htm",
    )

    assert len(run1) > 1
    assert [c.chunk_key for c in run1] == [c.chunk_key for c in run2]
    assert len({c.chunk_key for c in run1}) == len(run1)
    for ch in run1:
        assert ch.token_count <= 256
        assert "Section: Item 2. Management Discussion" in ch.text


def test_giant_unbroken_token_is_sliced_within_budget():
    def char_pair_tokens(text: str) -> int:
        return (len(text) + 1) // 2 + 2

    giant = "A" * 1200
    chunker = FilingChunker(max_wordpieces=100, token_counter=char_pair_tokens)
    chunks = chunker.chunk_prose(
        [ParsedProseBlock(block_index=0, section="Item 1", heading="Raw", text=giant)],
        company_name="Test Co",
        ticker="TST",
        form="10-Q",
        accession_number="0000000001-23-000099",
        filing_date=date(2023, 5, 1),
        fiscal_year=2023,
        fiscal_quarter=1,
        period_end=date(2023, 3, 31),
        source_url="https://www.sec.gov/Archives/edgar/data/1/test.htm",
    )
    assert len(chunks) > 1
    for ch in chunks:
        assert ch.token_count <= 100
        assert char_pair_tokens(ch.text) <= 100
