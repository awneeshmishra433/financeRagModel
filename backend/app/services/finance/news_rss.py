"""Public financial RSS news ingestion (kept strictly separate from SEC filing facts)."""

from __future__ import annotations

import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import requests
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.repositories.finance import CompanyRepository
from app.repositories.news import NewsItemRepository

logger = logging.getLogger(__name__)

# Official/public free RSS feeds (no scraping, no auth required).
DEFAULT_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("SEC Press Releases", "https://www.sec.gov/news/pressreleases.rss"),
    ("Yahoo Finance Headlines", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL,MSFT,GOOGL,AMZN,META&region=US&lang=en-US"),
    ("CNBC Top News", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
)


def _parse_datetime(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    text = raw.strip()
    try:
        dt = parsedate_to_datetime(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except Exception:
        return datetime.now(UTC)


def parse_rss_xml(xml_text: str, *, source: str) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom XML into normalized news item dicts."""
    root = ET.fromstring(xml_text)
    items: list[dict[str, Any]] = []

    # RSS 2.0 <channel><item>
    for node in root.findall(".//item"):
        title = (node.findtext("title") or "").strip()
        url = (node.findtext("link") or "").strip()
        summary = (node.findtext("description") or "").strip() or None
        pub = _parse_datetime(node.findtext("pubDate"))
        if not title or not url:
            continue
        content_hash = hashlib.sha256(f"{title}|{url}|{summary or ''}".encode()).hexdigest()
        items.append(
            {
                "source": source,
                "title": title,
                "url": url,
                "summary": summary[:2000] if summary else None,
                "published_at": pub,
                "content_hash": content_hash,
            }
        )

    # Atom fallback <entry>
    if not items:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for node in root.findall(".//atom:entry", ns) or root.findall(".//entry"):
            title = (node.findtext("atom:title", default="", namespaces=ns) or node.findtext("title") or "").strip()
            link_el = node.find("atom:link", ns)
            url = (link_el.attrib.get("href", "") if link_el is not None else (node.findtext("link") or "")).strip()
            summary = (
                node.findtext("atom:summary", default="", namespaces=ns)
                or node.findtext("summary")
                or ""
            ).strip() or None
            pub_raw = (
                node.findtext("atom:published", default="", namespaces=ns)
                or node.findtext("atom:updated", default="", namespaces=ns)
                or node.findtext("updated")
            )
            if not title or not url:
                continue
            content_hash = hashlib.sha256(f"{title}|{url}|{summary or ''}".encode()).hexdigest()
            items.append(
                {
                    "source": source,
                    "title": title,
                    "url": url,
                    "summary": summary[:2000] if summary else None,
                    "published_at": _parse_datetime(pub_raw),
                    "content_hash": content_hash,
                }
            )
    return items


class NewsRSSService:
    """Fetches public RSS feeds and stores them in ``news_items`` (separate from filings)."""

    def __init__(self, db: AsyncSession, *, session: requests.Session | None = None) -> None:
        self.db = db
        self.repo = NewsItemRepository(db)
        self.companies = CompanyRepository(db)
        self._session = session or requests.Session()

    async def ingest_feeds(
        self,
        feeds: tuple[tuple[str, str], ...] = DEFAULT_RSS_FEEDS,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        company_rows = await self.companies.list_all()
        matchers: list[tuple[Any, re.Pattern[str]]] = []
        for c in company_rows:
            short_name = c.name.split()[0].rstrip(",.")
            terms = [re.escape(c.ticker)]
            if len(short_name) >= 4:
                terms.append(re.escape(short_name))
            matchers.append((c.id, re.compile(rf"\b(?:{'|'.join(terms)})\b", re.IGNORECASE)))

        headers = {
            "User-Agent": settings.SEC_USER_AGENT or "FinancialResearchPlatform/1.0",
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        }

        all_items: list[dict[str, Any]] = []
        feed_report: list[dict[str, Any]] = []

        for source, url in feeds:
            try:
                resp = self._session.get(url, headers=headers, timeout=timeout)
                resp.raise_for_status()
                parsed = parse_rss_xml(resp.text, source=source)
                for item in parsed:
                    blob = f"{item['title']} {item.get('summary') or ''}"
                    matched_company_id = next(
                        (cid for cid, pat in matchers if pat.search(blob)), None
                    )
                    item["company_id"] = matched_company_id
                all_items.extend(parsed)
                feed_report.append({"source": source, "url": url, "status": "ok", "fetched": len(parsed)})
            except Exception as exc:
                logger.warning("RSS feed failed (%s): %s", source, exc)
                feed_report.append({"source": source, "url": url, "status": "error", "error": str(exc)})

        upserted = await self.repo.upsert_many(all_items)
        total_in_db = await self.repo.count_all()
        return {"upserted": upserted, "total_in_db": total_in_db, "feeds": feed_report}
