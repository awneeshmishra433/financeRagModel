"""Unit tests for SEC EDGAR client and single-quarter XBRL fact selection."""

from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from app.db.models.finance import XBRLFact
from app.repositories.finance import XBRLFactRepository
from app.services.finance.edgar_client import EdgarClient
from app.services.finance.xbrl_facts import REVENUE_CONCEPTS, XBRLFactsClient


def test_edgar_client_enforces_rate_limit_under_5_rps(tmp_path):
    client = EdgarClient(
        user_agent="TestApp test@example.com",
        cache_dir=tmp_path,
        min_request_interval=0.05,  # intentionally too fast
    )
    assert client.min_request_interval >= 0.22  # < 5 req/s enforced


def test_edgar_client_rejects_non_sec_url(tmp_path):
    client = EdgarClient(user_agent="TestApp test@example.com", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Refusing non-SEC EDGAR URL"):
        client._get("https://evil.example.com/fake.json")


def test_edgar_client_requires_valid_user_agent(tmp_path):
    client = EdgarClient(user_agent="missing-email", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        client._get("https://www.sec.gov/files/company_tickers.json")


def test_edgar_client_retries_on_429_and_503(tmp_path):
    r429 = MagicMock(status_code=429, headers={"Retry-After": "0"})
    r503 = MagicMock(status_code=503, headers={})
    r200 = MagicMock(status_code=200, headers={})
    r200.raise_for_status.return_value = None
    r200.json.return_value = {"0": {"ticker": "AAPL", "cik_str": 320193, "title": "Apple Inc."}}

    session = MagicMock()
    session.get.side_effect = [r429, r503, r200]
    client = EdgarClient(user_agent="TestApp test@example.com", cache_dir=tmp_path, session=session)

    with patch("app.services.finance.edgar_client.time.sleep"):
        mapping = client.get_company_tickers()

    assert mapping["AAPL"]["cik"] == "0000320193"
    assert session.get.call_count == 3


def test_xbrl_pick_single_quarter_rejects_ytd_and_instant():
    facts = [
        # Instant fact (period_start is None) — must be rejected.
        {
            "concept": "Revenues",
            "unit": "USD",
            "value": Decimal("999000000"),
            "period_start": None,
            "period_end": date(2023, 9, 30),
        },
        # Nine-month YTD fact (272 days) — must be rejected.
        {
            "concept": "Revenues",
            "unit": "USD",
            "value": Decimal("221084000000"),
            "period_start": date(2023, 1, 1),
            "period_end": date(2023, 9, 30),
        },
        # Single-quarter fact (91 days) — must be selected.
        {
            "concept": "Revenues",
            "unit": "USD",
            "value": Decimal("76693000000"),
            "period_start": date(2023, 7, 1),
            "period_end": date(2023, 9, 30),
        },
    ]

    val, concept, start = XBRLFactsClient.pick_single_quarter_fact(
        facts, REVENUE_CONCEPTS, date(2023, 9, 30), unit="USD"
    )
    assert val == Decimal("76693000000")
    assert concept == "Revenues"
    assert start == date(2023, 7, 1)


def test_repo_pick_single_quarter_value_rejects_ytd():
    ytd = XBRLFact(
        concept="Revenues",
        unit="USD",
        value=Decimal("221084000000"),
        period_start=date(2023, 1, 1),
        period_end=date(2023, 9, 30),
        is_derived=False,
    )
    q3 = XBRLFact(
        concept="Revenues",
        unit="USD",
        value=Decimal("76693000000"),
        period_start=date(2023, 7, 1),
        period_end=date(2023, 9, 30),
        is_derived=False,
    )
    val, concept = XBRLFactRepository.pick_single_quarter_value(
        [ytd, q3], REVENUE_CONCEPTS, date(2023, 9, 30), unit="USD"
    )
    assert val == Decimal("76693000000")
    assert concept == "Revenues"


def test_infer_fiscal_period_uses_xbrl_tags():
    company_facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"accn": "A1", "fy": 2023, "fp": "Q3"},
                            {"accn": "A1", "fy": 2023, "fp": "Q3"},
                        ]
                    }
                }
            }
        }
    }
    assert XBRLFactsClient.infer_fiscal_period(company_facts, "A1", date(2023, 7, 1), "0930") == (
        2023,
        3,
    )
