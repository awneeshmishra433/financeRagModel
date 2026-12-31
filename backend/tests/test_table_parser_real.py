"""Phase 4 regression tests for MSFT/GOOGL colspan headers, PDF fallbacks, and sections."""

from unittest.mock import patch

from app.services.finance.html_parser import HTMLFilingParser
from app.services.finance.pdf_parser import PDFParser


def test_msft_style_colspan_headers_and_inline_units():
    html = """
    <html><body>
      <div>ITEM 1. FINANCIAL STATEMENTS</div>
      <div>INCOME STATEMENTS</div>
      <table>
        <tr>
          <td>(In millions, except per share amounts) (Unaudited)</td>
          <td></td>
          <td colspan="5">Three Months Ended March 31,</td>
          <td></td>
          <td></td>
          <td colspan="4">Nine Months Ended March 31,</td>
          <td></td>
        </tr>
        <tr>
          <td></td><td></td>
          <td colspan="2">2023</td><td></td><td colspan="2">2022</td>
          <td></td><td></td>
          <td>2023</td><td></td><td>2022</td><td></td>
        </tr>
        <tr>
          <td>Total revenue</td><td></td>
          <td>$</td><td>52,857</td><td></td><td>$</td><td>49,360</td>
          <td></td><td></td>
          <td>$</td><td>155,726</td><td>$</td><td>146,857</td>
        </tr>
        <tr>
          <td>Net income</td><td></td>
          <td>$</td><td>18,299</td><td></td><td>$</td><td>16,728</td>
          <td></td><td></td>
          <td>$</td><td>52,280</td><td>$</td><td>56,000</td>
        </tr>
      </table>
    </body></html>
    """
    tables, _ = HTMLFilingParser().parse(html)
    assert len(tables) == 1
    t = tables[0]
    assert "in millions" in t.unit_note.lower()
    assert len(t.column_headers) == 4
    assert "Three Months Ended March 31, 2023" in t.column_headers[0]
    assert "Three Months Ended March 31, 2022" in t.column_headers[1]
    assert "Nine Months Ended March 31, 2023" in t.column_headers[2]
    assert "Nine Months Ended March 31, 2022" in t.column_headers[3]
    assert t.rows[0].values == ["$52,857", "$49,360", "$155,726", "$146,857"]
    assert t.rows[1].values == ["$18,299", "$16,728", "$52,280", "$56,000"]


def test_googl_style_reversed_year_order_headers():
    html = """
    <html><body>
      <div>ITEM 1. FINANCIAL STATEMENTS</div>
      <div>CONSOLIDATED STATEMENTS OF INCOME</div>
      <div>(in millions, except per share amounts)</div>
      <table>
        <tr>
          <td colspan="3"></td>
          <td colspan="9">Three Months Ended</td>
          <td colspan="3"></td>
          <td colspan="9">Nine Months Ended</td>
        </tr>
        <tr>
          <td colspan="3"></td>
          <td colspan="9">September 30,</td>
          <td colspan="3"></td>
          <td colspan="9">September 30,</td>
        </tr>
        <tr>
          <td colspan="3"></td>
          <td colspan="3">2022</td><td colspan="3"></td><td colspan="3">2023</td>
          <td colspan="3"></td>
          <td colspan="3">2022</td><td colspan="3"></td><td colspan="3">2023</td>
        </tr>
        <tr>
          <td colspan="3">Revenues</td>
          <td>$</td><td>69,092</td><td></td><td></td><td></td><td></td>
          <td>$</td><td>76,693</td><td></td><td></td><td></td><td></td>
          <td>$</td><td>206,788</td><td></td><td></td><td></td><td></td>
          <td>$</td><td>221,084</td><td></td>
        </tr>
      </table>
    </body></html>
    """
    tables, _ = HTMLFilingParser().parse(html)
    assert len(tables) == 1
    t = tables[0]
    assert len(t.column_headers) == 4
    assert "Three Months Ended September 30, 2022" in t.column_headers[0]
    assert "Three Months Ended September 30, 2023" in t.column_headers[1]
    assert "Nine Months Ended September 30, 2022" in t.column_headers[2]
    assert "Nine Months Ended September 30, 2023" in t.column_headers[3]
    assert t.rows[0].values == ["$69,092", "$76,693", "$206,788", "$221,084"]


def test_extract_risk_factors_and_mda_sections():
    html = """
    <html><body>
      <div>Item 1A. Risk Factors</div>
      <p>Macroeconomic conditions and foreign currency fluctuations may materially adversely affect our quarterly revenue and operating margins across international markets.</p>
      <div>Item 2. Properties</div>
      <p>Our corporate headquarters are located in Cupertino, California and include office buildings and data centers.</p>
      <div>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</div>
      <p>Consolidated revenue increased year over year driven by cloud infrastructure growth, services expansion, and higher enterprise software adoption worldwide.</p>
      <div>Item 8. Financial Statements and Supplementary Data</div>
      <p>See accompanying consolidated financial statements and notes.</p>
    </body></html>
    """
    sections = HTMLFilingParser().extract_key_sections(html, form_type="10-K")
    assert len(sections["risk_factors"]) == 1
    assert "foreign currency" in sections["risk_factors"][0].text
    assert len(sections["mda"]) == 1
    assert "cloud infrastructure" in sections["mda"][0].text
    assert "headquarters" not in sections["mda"][0].text


def test_pdf_parser_invokes_camelot_fallback_when_pdfplumber_empty(tmp_path):
    import fitz

    pdf_path = tmp_path / "fallback.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Sample PDF paragraph long enough to be extracted by PyMuPDF cleanly.")
    doc.save(str(pdf_path))
    doc.close()

    parser = PDFParser()
    with (
        patch.object(parser, "_extract_tables_pdfplumber", return_value=([], set())),
        patch.object(parser, "_extract_tables_camelot_fallback", return_value=[]) as mock_cam,
    ):
        parser.parse_pdf(pdf_path)
    mock_cam.assert_called_once()


def test_msft_q1_period_prefix_in_column_zero():
    html = """
    <html><body>
      <div>ITEM 1. FINANCIAL STATEMENTS</div>
      <div>INCOME STATEMENTS</div>
      <table>
        <tr><td>(In millions, except per share amounts) (Unaudited)</td></tr>
        <tr>
          <td>Three Months Ended September 30,</td>
          <td colspan="2">2022</td>
          <td colspan="2">2021</td>
        </tr>
        <tr>
          <td>Total revenue</td>
          <td></td><td>50,122</td>
          <td></td><td>45,317</td>
        </tr>
        <tr>
          <td>Net income</td>
          <td></td><td>17,556</td>
          <td></td><td>20,505</td>
        </tr>
      </table>
    </body></html>
    """
    tables, _ = HTMLFilingParser().parse(html)
    assert len(tables) == 1
    t = tables[0]
    assert t.column_headers == [
        "Three Months Ended September 30, 2022",
        "Three Months Ended September 30, 2021",
    ]
    assert t.rows[0].values == ["50,122", "45,317"]
    assert t.rows[1].values == ["17,556", "20,505"]


def test_short_colspan_single_period_prefix_applies_to_all_year_columns():
    """Regression for AMZN/GOOGL Q1 where colspan stops over the first year column."""
    html = """
    <html><body>
      <div>CONSOLIDATED STATEMENTS OF OPERATIONS</div>
      <div>(in millions, except per share data)</div>
      <table>
        <tr>
          <td colspan="9"></td>
          <td colspan="9">Three Months Ended March 31,</td>
        </tr>
        <tr>
          <td colspan="15"></td>
          <td colspan="3">2021</td>
          <td colspan="3"></td>
          <td colspan="3">2022</td>
        </tr>
        <tr>
          <td colspan="3">Total net sales</td>
          <td colspan="12"></td>
          <td>$</td><td>108,518</td>
          <td colspan="4"></td>
          <td>$</td><td>116,444</td>
        </tr>
      </table>
    </body></html>
    """
    tables, _ = HTMLFilingParser().parse(html)
    assert len(tables) == 1
    assert tables[0].column_headers == [
        "Three Months Ended March 31, 2021",
        "Three Months Ended March 31, 2022",
    ]
    assert tables[0].rows[0].values == ["$108,518", "$116,444"]
