"""Official SEC EDGAR HTTP client with rate limiting (< 5 req/s), caching, and retries.

Only official SEC endpoints are used:
- https://www.sec.gov/files/company_tickers.json
- https://data.sec.gov/submissions/CIK{10-digit-cik}.json
- https://data.sec.gov/api/xbrl/companyfacts/CIK{10-digit-cik}.json
- https://www.sec.gov/Archives/edgar/data/{cik_unpadded}/{accession_nodashes}/{primary_doc}
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any

import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class EdgarClient:
    """Rate-limited, retrying, disk-cached client for official SEC EDGAR endpoints."""

    BASE_SEC_URL = "https://www.sec.gov"
    DATA_SEC_URL = "https://data.sec.gov"

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        min_request_interval: float | None = None,
        max_retries: int = 4,
        session: requests.Session | None = None,
    ) -> None:
        self.user_agent = (user_agent if user_agent is not None else settings.SEC_USER_AGENT).strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (settings.FINANCE_DATA_DIR / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Enforce strictly under 5 requests/sec (minimum 0.2s spacing; default 0.25s = 4 req/s).
        requested_interval = (
            min_request_interval
            if min_request_interval is not None
            else settings.SEC_MIN_REQUEST_INTERVAL
        )
        self.min_request_interval = max(0.22, float(requested_interval))
        self.max_retries = max_retries
        self._last_request_ts = 0.0
        self._session = session or requests.Session()

    def _validate_user_agent(self) -> None:
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError(
                "SEC_USER_AGENT must be set in the format 'AppName contact@example.com' "
                "before calling SEC EDGAR."
            )

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        wait = self.min_request_interval - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _validate_url(self, url: str) -> None:
        if not (url.startswith(self.BASE_SEC_URL + "/") or url.startswith(self.DATA_SEC_URL + "/")):
            raise ValueError(f"Refusing non-SEC EDGAR URL: {url}")

    def _get(self, url: str, timeout: float = 30.0) -> requests.Response:
        self._validate_url(url)
        self._validate_user_agent()
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, text/html, */*",
            "Accept-Encoding": "gzip, deflate",
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._rate_limit()
            try:
                logger.info("SEC GET (%d/%d): %s", attempt + 1, self.max_retries, url)
                resp = self._session.get(url, headers=headers, timeout=timeout)
            except requests.RequestException as exc:
                last_exc = exc
                backoff = min(2.0 ** (attempt + 1), 16.0)
                logger.warning("SEC network error (%s), retrying in %.1fs", exc, backoff)
                time.sleep(backoff)
                continue

            if resp.status_code == 403:
                raise PermissionError(
                    f"SEC returned 403 Forbidden for {url}. "
                    "Verify SEC_USER_AGENT follows 'AppName contact@example.com'."
                )
            if resp.status_code in RETRYABLE_STATUS_CODES:
                retry_after = resp.headers.get("Retry-After")
                backoff = float(retry_after) if retry_after and retry_after.isdigit() else min(2.0 ** (attempt + 1), 20.0)
                logger.warning("SEC HTTP %d for %s, retrying in %.1fs", resp.status_code, url, backoff)
                time.sleep(backoff)
                last_exc = requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                continue

            resp.raise_for_status()
            return resp

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"SEC request failed without response: {url}")

    def _read_json_cache(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Ignoring unreadable cache file %s: %s", path, exc)
            return None

    def _write_json_cache(self, path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        tmp.replace(path)

    def get_company_tickers(self) -> dict[str, dict[str, str]]:
        """Return uppercase ticker -> {cik, ticker, name} from SEC company_tickers.json."""
        cache_file = self.cache_dir / "company_tickers.json"
        data = self._read_json_cache(cache_file)
        if data is None:
            resp = self._get(f"{self.BASE_SEC_URL}/files/company_tickers.json")
            data = resp.json()
            self._write_json_cache(cache_file, data)

        mapping: dict[str, dict[str, str]] = {}
        for item in data.values():
            ticker = str(item["ticker"]).upper()
            mapping[ticker] = {
                "cik": str(item["cik_str"]).zfill(10),
                "ticker": ticker,
                "name": str(item["title"]),
            }
        return mapping

    def get_cik(self, ticker: str) -> str:
        """Resolve any SEC ticker dynamically to a 10-digit zero-padded CIK."""
        mapping = self.get_company_tickers()
        clean = ticker.strip().upper()
        if clean not in mapping:
            raise ValueError(f"Ticker '{clean}' not found in SEC EDGAR company_tickers.json.")
        return mapping[clean]["cik"]

    def get_company_submissions(self, cik: str) -> dict[str, Any]:
        """Fetch and cache the main SEC submissions JSON for a CIK."""
        padded = str(cik).zfill(10)
        cache_file = self.cache_dir / f"submissions_{padded}.json"
        data = self._read_json_cache(cache_file)
        if data is None:
            resp = self._get(f"{self.DATA_SEC_URL}/submissions/CIK{padded}.json")
            data = resp.json()
            self._write_json_cache(cache_file, data)
        return data

    def _get_submission_archive(self, filename: str) -> dict[str, Any]:
        cache_file = self.cache_dir / f"submissions_archive_{filename}"
        data = self._read_json_cache(cache_file)
        if data is None:
            resp = self._get(f"{self.DATA_SEC_URL}/submissions/{filename}")
            data = resp.json()
            self._write_json_cache(cache_file, data)
        return data

    def resolve_company(self, ticker: str) -> dict[str, str | None]:
        """Return {cik, ticker, name, fiscal_year_end} dynamically from SEC EDGAR."""
        cik = self.get_cik(ticker)
        subs = self.get_company_submissions(cik)
        fye = subs.get("fiscalYearEnd")
        return {
            "cik": cik,
            "ticker": ticker.strip().upper(),
            "name": str(subs.get("name") or ticker.strip().upper()),
            "fiscal_year_end": str(fye).zfill(4) if fye else None,
        }

    def _extract_matching_filings(
        self,
        block: dict[str, Any],
        *,
        cik: str,
        ticker: str,
        company_name: str,
        form_type: str,
    ) -> list[dict[str, Any]]:
        cik_unpadded = str(int(cik))
        forms = block.get("form", [])
        accessions = block.get("accessionNumber", [])
        filing_dates = block.get("filingDate", [])
        report_dates = block.get("reportDate", [])
        primary_docs = block.get("primaryDocument", [])
        primary_descs = block.get("primaryDocDescription", [])
        items_list = block.get("items", [])

        out: list[dict[str, Any]] = []
        for i, form in enumerate(forms):
            if form != form_type:
                continue
            acc_num = accessions[i]
            primary_doc = primary_docs[i] if i < len(primary_docs) else ""
            if not primary_doc:
                continue
            acc_clean = acc_num.replace("-", "")
            doc_url = (
                f"{self.BASE_SEC_URL}/Archives/edgar/data/{cik_unpadded}/{acc_clean}/{primary_doc}"
            )
            report_date = report_dates[i] if i < len(report_dates) else ""
            filing_date = filing_dates[i] if i < len(filing_dates) else ""
            filing_items = items_list[i] if i < len(items_list) else []
            if isinstance(filing_items, str):
                parsed_items = [x.strip() for x in filing_items.split(",") if x.strip()]
            elif isinstance(filing_items, list):
                parsed_items = [str(x).strip() for x in filing_items if str(x).strip()]
            else:
                parsed_items = []
            out.append(
                {
                    "ticker": ticker.upper(),
                    "company_name": company_name,
                    "cik": cik,
                    "form": form,
                    "accession_number": acc_num,
                    "filing_date": date.fromisoformat(filing_date) if filing_date else None,
                    "report_date": date.fromisoformat(report_date) if report_date else None,
                    "primary_document": primary_doc,
                    "primary_description": primary_descs[i] if i < len(primary_descs) else "",
                    "items": parsed_items,
                    "source_url": doc_url,
                    "is_html": primary_doc.lower().endswith((".htm", ".html")),
                    "is_pdf": primary_doc.lower().endswith(".pdf"),
                }
            )
        return out

    def list_filings(
        self,
        ticker: str,
        form_type: str = "10-Q",
        min_report_date: date | None = None,
        max_report_date: date | None = None,
    ) -> list[dict[str, Any]]:
        """List filings matching form_type and optional report_date window (scans archives if needed)."""
        cik = self.get_cik(ticker)
        subs = self.get_company_submissions(cik)
        company_name = str(subs.get("name") or ticker.upper())

        filings_obj = subs.get("filings", {})
        matches = self._extract_matching_filings(
            filings_obj.get("recent", {}),
            cik=cik,
            ticker=ticker,
            company_name=company_name,
            form_type=form_type,
        )

        # Check archived submission files when min_report_date extends before recent filings.
        recent_dates = [m["report_date"] for m in matches if m["report_date"]]
        recent_filing_dates = [m["filing_date"] for m in matches if m["filing_date"]]
        need_archive = min_report_date is not None and (
            not recent_dates
            or min(recent_dates) > min_report_date
            or (recent_filing_dates and min(recent_filing_dates) > min_report_date)
        )
        if need_archive:
            for meta in filings_obj.get("files", []):
                filing_from = meta.get("filingFrom")
                filing_to = meta.get("filingTo")
                if max_report_date and filing_from and date.fromisoformat(filing_from) > max_report_date:
                    continue
                if min_report_date and filing_to and date.fromisoformat(filing_to) < min_report_date:
                    continue
                archive = self._get_submission_archive(meta["name"])
                matches.extend(
                    self._extract_matching_filings(
                        archive,
                        cik=cik,
                        ticker=ticker,
                        company_name=company_name,
                        form_type=form_type,
                    )
                )

        # Deduplicate by accession_number and apply report_date filter.
        by_acc: dict[str, dict[str, Any]] = {}
        for m in matches:
            rd = m["report_date"]
            if min_report_date and rd and rd < min_report_date:
                continue
            if max_report_date and rd and rd > max_report_date:
                continue
            by_acc[m["accession_number"]] = m

        return sorted(
            by_acc.values(),
            key=lambda x: (x["report_date"] or date.min, x["filing_date"] or date.min),
        )

    def get_filing_index_json(self, cik: str, accession_number: str) -> dict[str, Any]:
        """Fetch and cache SEC EDGAR ``index.json`` for a specific filing directory."""
        cik_unpadded = str(int(cik))
        acc_clean = accession_number.replace("-", "")
        cache_file = self.cache_dir / f"index_{cik.zfill(10)}_{acc_clean}.json"
        data = self._read_json_cache(cache_file)
        if data is None:
            url = f"{self.BASE_SEC_URL}/Archives/edgar/data/{cik_unpadded}/{acc_clean}/index.json"
            resp = self._get(url, timeout=30.0)
            data = resp.json()
            self._write_json_cache(cache_file, data)
        return data

    def find_exhibit_99_1(self, cik: str, accession_number: str) -> tuple[str, str] | None:
        """Locate the Exhibit 99.1 HTML document in an 8-K filing directory.

        Returns ``(filename, source_url)`` or ``None`` if not found.
        """
        import re as _re

        cik_unpadded = str(int(cik))
        acc_clean = accession_number.replace("-", "")
        base_url = f"{self.BASE_SEC_URL}/Archives/edgar/data/{cik_unpadded}/{acc_clean}"
        idx_data = self.get_filing_index_json(cik, accession_number)
        items = idx_data.get("directory", {}).get("item", [])

        ex_pattern = _re.compile(r"(?:ex(?:hibit)?[-_\s]?99(?:[-_\.]?1|[-_\.]?01)|[-_]99[-_\.]?1)\.html?$", _re.IGNORECASE)
        for item in items:
            name = str(item.get("name", ""))
            if ex_pattern.search(name):
                return name, f"{base_url}/{name}"

        # Fallback: parse the filing's {accession}-index.htm table for row type EX-99.1.
        index_htm_name = f"{accession_number}-index.htm"
        cache_htm = self.cache_dir / f"index_htm_{cik.zfill(10)}_{acc_clean}.htm"
        if cache_htm.exists():
            html = cache_htm.read_text(encoding="utf-8", errors="replace")
        else:
            try:
                resp = self._get(f"{base_url}/{index_htm_name}", timeout=30.0)
                html = resp.text
                cache_htm.write_text(html, encoding="utf-8")
            except Exception:
                return None

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for tr in soup.find_all("tr"):
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if any(t.upper().startswith("EX-99.1") or t.upper() == "EX-99" for t in tds):
                a = tr.find("a", href=True)
                if a:
                    href = str(a["href"])
                    fname = href.split("/")[-1]
                    if fname.lower().endswith((".htm", ".html")):
                        full_url = (
                            f"{self.BASE_SEC_URL}{href}" if href.startswith("/") else f"{base_url}/{fname}"
                        )
                        return fname, full_url
        return None
