"""Unit tests for Q4 derivation rules, RSS parsing, and 8-K Ex 99.1 discovery."""

from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

from app.services.finance.edgar_client import EdgarClient
from app.services.finance.news_rss import parse_rss_xml
from app.services.finance.xbrl_facts import XBRLFactsClient


def test_derive_q4_computes_additive_flow_and_skips_eps_and_instants():
    annual = [
        {
            "taxonomy": "us-gaap",
            "concept": "Revenues",
            "unit": "USD",
            "value": Decimal("383285000000"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 9, 30),
            "is_derived": False,
        },
        {
            "taxonomy": "us-gaap",
            "concept": "NetIncomeLoss",
            "unit": "USD",
            "value": Decimal("96995000000"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 9, 30),
            "is_derived": False,
        },
        # Per-share EPS MUST NEVER be derived by subtraction.
        {
            "taxonomy": "us-gaap",
            "concept": "EarningsPerShareDiluted",
            "unit": "USD/shares",
            "value": Decimal("6.13"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 9, 30),
            "is_derived": False,
        },
        # Balance sheet instant MUST NOT be derived.
        {
            "taxonomy": "us-gaap",
            "concept": "Assets",
            "unit": "USD",
            "value": Decimal("352583000000"),
            "period_start": None,
            "period_end": date(2023, 9, 30),
            "is_derived": False,
        },
    ]
    ytd_9m = [
        {
            "taxonomy": "us-gaap",
            "concept": "Revenues",
            "unit": "USD",
            "value": Decimal("293787000000"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 7, 1),
            "is_derived": False,
        },
        {
            "taxonomy": "us-gaap",
            "concept": "NetIncomeLoss",
            "unit": "USD",
            "value": Decimal("74039000000"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 7, 1),
            "is_derived": False,
        },
        {
            "taxonomy": "us-gaap",
            "concept": "EarningsPerShareDiluted",
            "unit": "USD/shares",
            "value": Decimal("4.67"),
            "period_start": date(2022, 9, 25),
            "period_end": date(2023, 7, 1),
            "is_derived": False,
        },
    ]

    derived = XBRLFactsClient.derive_q4_facts(annual, ytd_9m, fy_end=date(2023, 9, 30))
    by_concept = {d["concept"]: d for d in derived}

    assert set(by_concept.keys()) == {"Revenues", "NetIncomeLoss"}
    assert by_concept["Revenues"]["value"] == Decimal("89498000000")
    assert by_concept["Revenues"]["is_derived"] is True
    assert by_concept["Revenues"]["period_start"] == date(2023, 7, 2)
    assert by_concept["Revenues"]["period_end"] == date(2023, 9, 30)
    assert by_concept["NetIncomeLoss"]["value"] == Decimal("22956000000")
    assert "EarningsPerShareDiluted" not in by_concept
    assert "Assets" not in by_concept


def test_parse_rss_xml_handles_rss2():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test Feed</title>
      <item>
        <title>SEC Announces Enforcement Update</title>
        <link>https://www.sec.gov/news/press-release/2026-01</link>
        <description>Official press release summary.</description>
        <pubDate>Mon, 28 Dec 2026 12:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    items = parse_rss_xml(xml, source="SEC Press Releases")
    assert len(items) == 1
    assert items[0]["source"] == "SEC Press Releases"
    assert items[0]["url"] == "https://www.sec.gov/news/press-release/2026-01"
    assert items[0]["content_hash"]


def test_find_exhibit_99_1_from_index_json(tmp_path):
    client = EdgarClient(user_agent="TestApp test@example.com", cache_dir=tmp_path)
    idx_payload = {
        "directory": {
            "item": [
                {"name": "form8k.htm"},
                {"name": "aapl-20230701_ex99-1.htm"},
                {"name": "index.json"},
            ]
        }
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = idx_payload
    client.get_filing_index_json = MagicMock(return_value=idx_payload)
    res = client.find_exhibit_99_1("0000320193", "0000320193-23-000075")
    assert res == (
        "aapl-20230701_ex99-1.htm",
        "https://www.sec.gov/Archives/edgar/data/320193/000032019323000075/aapl-20230701_ex99-1.htm",
    )


def test_extract_matching_filings_parses_string_and_list_items(tmp_path):
    client = EdgarClient(user_agent="TestApp test@example.com", cache_dir=tmp_path)
    block = {
        "form": ["8-K", "8-K", "10-Q"],
        "accessionNumber": ["0001-23-000001", "0001-23-000002", "0001-23-000003"],
        "filingDate": ["2023-08-03", "2023-05-04", "2023-08-04"],
        "reportDate": ["2023-08-03", "2023-05-04", "2023-07-01"],
        "primaryDocument": ["f1.htm", "f2.htm", "q3.htm"],
        "primaryDocDescription": ["8-K", "8-K", "10-Q"],
        "items": ["2.02, 9.01", ["2.02", "9.01"], ""],
    }
    res = client._extract_matching_filings(
        block,
        cik="0000320193",
        ticker="AAPL",
        company_name="Apple Inc.",
        form_type="8-K",
    )
    assert len(res) == 2
    assert res[0]["items"] == ["2.02", "9.01"]
    assert res[1]["items"] == ["2.02", "9.01"]
