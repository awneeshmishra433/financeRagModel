"""Ported parser & chunker tests from financeRagAi/backend/tests/test_parser_chunker.py.

Note: ``test_chunk_persistence_sqlite`` from financeRagAi was intentionally dropped
because PostgreSQL + pgvector replaces SQLite (covered by Phase 2/3 DB tests).
"""

from datetime import date

import fitz

from app.services.finance.chunker import FilingChunker
from app.services.finance.html_parser import HTMLFilingParser, ParsedTable, ParsedTableRow
from app.services.finance.pdf_parser import PDFParser


def test_html_parser_synthetic_table():
    sample_html = """
    <html>
        <body>
            <div>Item 1. Financial Statements</div>
            <div>CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS</div>
            <div>(In millions)</div>
            <table>
                <tr>
                    <td></td>
                    <th colspan="3">Three Months Ended</th>
                    <th colspan="3">Three Months Ended</th>
                </tr>
                <tr>
                    <td></td>
                    <th colspan="3">July 1, 2023</th>
                    <th colspan="3">June 25, 2022</th>
                </tr>
                <tr>
                    <td>Total net sales</td>
                    <td>$</td>
                    <td>81,797</td>
                    <td></td>
                    <td>$</td>
                    <td>82,959</td>
                    <td></td>
                </tr>
            </table>
        </body>
    </html>
    """
    parser = HTMLFilingParser()
    tables, _prose = parser.parse(sample_html)
    assert len(tables) == 1
    table = tables[0]
    assert "STATEMENTS OF OPERATIONS" in table.title
    assert "In millions" in table.unit_note
    assert len(table.rows) == 1
    assert table.rows[0].label == "Total net sales"
    assert "$81,797" in table.rows[0].values[0]
    assert "Three Months Ended" in table.column_headers[0]
    assert "July 1, 2023" in table.column_headers[0]


def test_chunker_table_linearization():
    table = ParsedTable(
        table_index=1,
        section="Item 1. Financial Statements",
        title="Statements of Operations",
        unit_note="(In millions)",
        column_headers=["Three Months Ended July 1, 2023", "Three Months Ended June 25, 2022"],
        rows=[ParsedTableRow(label="Total net sales", values=["$81,797", "$82,959"])],
    )

    chunker = FilingChunker(
        max_wordpieces=256,
        token_counter=lambda text: len(text.split()) + 2,
    )
    chunks = chunker.create_chunks(
        tables=[table],
        prose_blocks=[],
        company_name="Apple Inc.",
        ticker="AAPL",
        form="10-Q",
        accession_number="0000320193-23-000077",
        filing_date=date(2023, 8, 4),
        fiscal_year=2023,
        fiscal_quarter=3,
        period_end=date(2023, 7, 1),
        source_url="https://sec.gov/sample.htm",
    )
    assert len(chunks) >= 1
    chunk = chunks[0]
    assert chunk.chunk_type == "table"
    assert "$81,797 million" in chunk.text
    assert "Apple Inc. (AAPL)" in chunk.text
    assert "FY2023 Q3" in chunk.text


def test_pdf_parser_fallback(tmp_path):
    pdf_path = tmp_path / "sample_filing.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "Apple Inc. Q3 2023 Quarterly Report\n\nTotal net sales for the period was $81,797 million.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    parser = PDFParser()
    _tables, prose = parser.parse_pdf(pdf_path)
    assert len(prose) >= 1
    assert "Apple Inc." in prose[0].text
    assert "$81,797 million" in prose[0].text
    assert prose[0].section == "PDF Page 1"
