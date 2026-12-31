"""SEC XBRL companyfacts client and single-quarter headline figure extraction.

Uses ``https://data.sec.gov/api/xbrl/companyfacts/CIK{10-digit-cik}.json``.
All headline figures strictly require single-quarter durations (75-105 days)
matched to the exact filing ``accession_number`` and ``period_end`` — year-to-date
and prior-year comparative entries are rejected.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from app.services.finance.edgar_client import EdgarClient

logger = logging.getLogger(__name__)

QUARTER_MIN_DAYS = 75
QUARTER_MAX_DAYS = 105
NINE_MONTH_MIN_DAYS = 255
NINE_MONTH_MAX_DAYS = 290
ANNUAL_MIN_DAYS = 350
ANNUAL_MAX_DAYS = 380

# Ordered US-GAAP concept priority lists for headline metrics.
REVENUE_CONCEPTS: tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
NET_INCOME_CONCEPTS: tuple[str, ...] = (
    "NetIncomeLoss",
    "ProfitLoss",
)
GROSS_PROFIT_CONCEPTS: tuple[str, ...] = ("GrossProfit",)
OPERATING_INCOME_CONCEPTS: tuple[str, ...] = ("OperatingIncomeLoss",)
DILUTED_EPS_CONCEPTS: tuple[str, ...] = ("EarningsPerShareDiluted",)

# Additive flow concepts SAFE to derive Q4 = FY (10-K) - 9M YTD (10-Q Q3).
# Per-share metrics (EPS), share counts, and balance-sheet instants MUST NEVER be derived here.
DERIVABLE_FLOW_CONCEPTS: frozenset[str] = frozenset(
    {
        *REVENUE_CONCEPTS,
        *NET_INCOME_CONCEPTS,
        *GROSS_PROFIT_CONCEPTS,
        *OPERATING_INCOME_CONCEPTS,
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "ResearchAndDevelopmentExpense",
        "SellingGeneralAndAdministrativeExpense",
        "OperatingExpenses",
        "IncomeTaxExpenseBenefit",
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
    }
)

# Explicitly excluded from Q4 subtraction (documented & tested).
NON_DERIVABLE_PER_SHARE_CONCEPTS: frozenset[str] = frozenset(
    {
        "EarningsPerShareBasic",
        "EarningsPerShareDiluted",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    }
)

# Curated core concepts ingested into xbrl_facts (covers statements, margins, EPS, balance sheet).
CORE_US_GAAP_CONCEPTS: tuple[str, ...] = (
    *REVENUE_CONCEPTS,
    *NET_INCOME_CONCEPTS,
    *GROSS_PROFIT_CONCEPTS,
    *OPERATING_INCOME_CONCEPTS,
    *DILUTED_EPS_CONCEPTS,
    "EarningsPerShareBasic",
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "OperatingExpenses",
    "IncomeTaxExpenseBenefit",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
    "LongTermDebt",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
)


class XBRLFactsClient:
    """Fetches, caches, and filters SEC XBRL companyfacts data."""

    def __init__(self, edgar_client: EdgarClient | None = None) -> None:
        self.edgar_client = edgar_client or EdgarClient()

    def get_company_facts(self, cik: str) -> dict[str, Any]:
        padded = str(cik).zfill(10)
        cache_file = self.edgar_client.cache_dir / f"companyfacts_{padded}.json"
        cached = self.edgar_client._read_json_cache(cache_file)
        if cached is not None:
            return cached
        url = f"{self.edgar_client.DATA_SEC_URL}/api/xbrl/companyfacts/CIK{padded}.json"
        resp = self.edgar_client._get(url, timeout=60.0)
        data = resp.json()
        self.edgar_client._write_json_cache(cache_file, data)
        return data

    def extract_facts_for_filing(
        self,
        company_facts: dict[str, Any],
        *,
        accession_number: str,
        concepts: tuple[str, ...] = CORE_US_GAAP_CONCEPTS,
        taxonomy: str = "us-gaap",
    ) -> list[dict[str, Any]]:
        """Extract all fact rows tagged to one exact SEC accession number."""
        tax_data = company_facts.get("facts", {}).get(taxonomy, {})
        rows: list[dict[str, Any]] = []

        for concept in concepts:
            units_dict = tax_data.get(concept, {}).get("units", {})
            for unit, entries in units_dict.items():
                for e in entries:
                    if e.get("accn") != accession_number:
                        continue
                    end_str = e.get("end")
                    if not end_str or "val" not in e:
                        continue
                    start_str = e.get("start")
                    rows.append(
                        {
                            "taxonomy": taxonomy,
                            "concept": concept,
                            "unit": unit,
                            "value": Decimal(str(e["val"])),
                            "period_start": date.fromisoformat(start_str) if start_str else None,
                            "period_end": date.fromisoformat(end_str),
                            "fp": e.get("fp"),
                            "fy": e.get("fy"),
                            "form": e.get("form"),
                            "is_derived": False,
                        }
                    )
        return rows

    @staticmethod
    def infer_fiscal_period(
        company_facts: dict[str, Any],
        accession_number: str,
        report_date: date | None,
        fiscal_year_end: str | None = None,
    ) -> tuple[int, int | None]:
        """Determine (fiscal_year, fiscal_quarter) for a filing using XBRL tags first.

        Falls back to fiscal_year_end arithmetic only when XBRL tags are absent.
        """
        us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
        candidates: list[tuple[int, int | None]] = []
        for concept in (*REVENUE_CONCEPTS, *NET_INCOME_CONCEPTS, "Assets"):
            for entries in us_gaap.get(concept, {}).get("units", {}).values():
                for e in entries:
                    if e.get("accn") != accession_number:
                        continue
                    fy = e.get("fy")
                    fp = (e.get("fp") or "").upper()
                    if not fy or not fp:
                        continue
                    if fp in {"Q1", "Q2", "Q3", "Q4"}:
                        candidates.append((int(fy), int(fp[1])))
                    elif fp == "FY":
                        candidates.append((int(fy), None))
        if candidates:
            # Return most common tag pair inside this accession.
            return max(set(candidates), key=candidates.count)

        if report_date is None:
            raise ValueError(f"Cannot determine fiscal period for accession {accession_number}.")

        # Fallback from MMDD fiscal_year_end
        fye_month = int(fiscal_year_end[:2]) if fiscal_year_end and len(fiscal_year_end) == 4 else 12
        months_since_fye = (report_date.month - fye_month) % 12
        if months_since_fye == 0:
            quarter = 4
            fy = report_date.year
        else:
            quarter = min(4, max(1, (months_since_fye + 2) // 3))
            fy = report_date.year + (1 if report_date.month > fye_month else 0)
        return fy, quarter

    @staticmethod
    def pick_single_quarter_fact(
        facts: list[dict[str, Any]],
        concepts: tuple[str, ...],
        period_end: date,
        unit: str = "USD",
    ) -> tuple[Decimal | None, str | None, date | None]:
        """Select a single-quarter (75-105 day) XBRL fact strictly matching period_end."""
        for concept in concepts:
            matches = [
                f
                for f in facts
                if f["concept"] == concept
                and f["unit"] == unit
                and f.get("period_start") is not None
                and f["period_end"] == period_end
                and QUARTER_MIN_DAYS <= (f["period_end"] - f["period_start"]).days <= QUARTER_MAX_DAYS
            ]
            if matches:
                return matches[0]["value"], matches[0]["concept"], matches[0]["period_start"]
        return None, None, None

    @staticmethod
    def pick_annual_fact(
        facts: list[dict[str, Any]],
        concepts: tuple[str, ...],
        period_end: date,
        unit: str = "USD",
    ) -> tuple[Decimal | None, str | None, date | None]:
        """Select an annual (350-380 day) XBRL fact strictly matching period_end."""
        for concept in concepts:
            matches = [
                f
                for f in facts
                if f["concept"] == concept
                and f["unit"] == unit
                and f.get("period_start") is not None
                and f["period_end"] == period_end
                and ANNUAL_MIN_DAYS <= (f["period_end"] - f["period_start"]).days <= ANNUAL_MAX_DAYS
            ]
            if matches:
                return matches[0]["value"], matches[0]["concept"], matches[0]["period_start"]
        return None, None, None

    @staticmethod
    def derive_q4_facts(
        annual_facts: list[dict[str, Any]],
        ytd_9m_facts: list[dict[str, Any]],
        *,
        fy_end: date,
    ) -> list[dict[str, Any]]:
        """Derive Q4 single-quarter additive flow facts as ``FY (10-K) - 9M YTD (10-Q Q3)``.

        Strictly enforces:
        - Only ``DERIVABLE_FLOW_CONCEPTS`` (never per-share EPS, share counts, or instants).
        - Exact same ``(taxonomy, concept, unit)`` on both operands.
        - Annual duration 350-380 days ending at ``fy_end``.
        - 9M YTD duration 255-290 days with ``period_start`` matching annual ``period_start`` (+/- 3 days).
        - Derived Q4 duration 75-105 days.
        - Marks every derived fact ``is_derived=True``.
        """
        derived: list[dict[str, Any]] = []
        annual_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for f in annual_facts:
            if f.get("is_derived"):
                continue
            concept = f["concept"]
            if concept not in DERIVABLE_FLOW_CONCEPTS or concept in NON_DERIVABLE_PER_SHARE_CONCEPTS:
                continue
            p_start = f.get("period_start")
            p_end = f.get("period_end")
            if p_start is None or p_end != fy_end:
                continue
            if not (ANNUAL_MIN_DAYS <= (p_end - p_start).days <= ANNUAL_MAX_DAYS):
                continue
            key = (f.get("taxonomy", "us-gaap"), concept, f["unit"])
            annual_by_key.setdefault(key, f)

        ytd_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for f in ytd_9m_facts:
            if f.get("is_derived"):
                continue
            concept = f["concept"]
            if concept not in DERIVABLE_FLOW_CONCEPTS or concept in NON_DERIVABLE_PER_SHARE_CONCEPTS:
                continue
            p_start = f.get("period_start")
            p_end = f.get("period_end")
            if p_start is None or p_end is None:
                continue
            if not (NINE_MONTH_MIN_DAYS <= (p_end - p_start).days <= NINE_MONTH_MAX_DAYS):
                continue
            key = (f.get("taxonomy", "us-gaap"), concept, f["unit"])
            ytd_by_key.setdefault(key, []).append(f)

        for key, fy_fact in annual_by_key.items():
            candidates = [
                y
                for y in ytd_by_key.get(key, [])
                if abs((y["period_start"] - fy_fact["period_start"]).days) <= 3
                and y["period_end"] < fy_fact["period_end"]
            ]
            if not candidates:
                continue
            # Pick the 9M fact closest to 3 months before fy_end.
            q3_ytd = max(candidates, key=lambda y: y["period_end"])
            q4_start = q3_ytd["period_end"] + timedelta(days=1)
            q4_end = fy_fact["period_end"]
            q4_days = (q4_end - q4_start).days
            if not (QUARTER_MIN_DAYS <= q4_days <= QUARTER_MAX_DAYS):
                continue
            derived.append(
                {
                    "taxonomy": key[0],
                    "concept": key[1],
                    "unit": key[2],
                    "value": fy_fact["value"] - q3_ytd["value"],
                    "period_start": q4_start,
                    "period_end": q4_end,
                    "is_derived": True,
                }
            )
        return derived
