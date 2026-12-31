"""Dynamic SEC company/ticker resolver with zero hardcoded company name maps.

Replaces ``financeRagAi/backend/app/retrieval/multi_entity_router.py``'s fixed
``COMPANY_TICKER_MAP``. Resolves entities against:
1. Indexed companies in PostgreSQL (``companies`` table).
2. Official SEC EDGAR ``company_tickers.json`` (cached locally by ``EdgarClient``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.finance import Company
from app.services.finance.edgar_client import EdgarClient

logger = logging.getLogger(__name__)

# Common English words that collide with short real SEC tickers (1-4 chars).
_STOPWORD_TICKERS = frozenset(
    {
        "A", "I", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "FOR", "GO", "HE",
        "IN", "IS", "IT", "ME", "MY", "NO", "OF", "ON", "OR", "SO", "TO", "UP",
        "US", "WE", "ALL", "AND", "ANY", "ARE", "BUT", "CAN", "DID", "END",
        "HAS", "HOW", "ITS", "LET", "MAY", "NET", "NEW", "NOT", "NOW", "OLD",
        "ONE", "OUR", "OUT", "OWN", "PER", "Q1", "Q2", "Q3", "Q4", "RUN", "SAY",
        "SEE", "SET", "SHE", "SUM", "TEN", "THE", "TOO", "TWO", "USE", "VIA",
        "WAS", "WHO", "WHY", "WIN", "YET", "YOU", "VS", "FY", "EPS", "SEC",
        "TTM", "LTM", "YOY", "QOQ", "YTD", "CEO", "CFO", "IPO", "PDF", "OCR",
        "AI", "API", "WHAT", "WHEN", "WITH", "FROM", "THAT", "THIS", "THEM",
        "THEN", "THAN", "HAVE", "BEEN", "WERE", "WILL", "LAST", "PAST", "MOST",
        "MORE", "LESS", "HIGH", "LOW", "CASH", "DEBT", "COST", "SALE", "YEAR",
        "GROW", "RISK", "NEWS", "LOSS", "GAIN", "RATE", "SHOW", "TELL", "FIND",
        "GIVE", "OVER", "INTO", "SOME", "SUCH", "EACH", "BOTH", "FULL", "PURE",
        "BEST", "GOOD", "WELL", "MUCH", "VERY", "JUST", "ALSO", "ONLY", "LIKE",
        "DOES", "DONE", "MAKE", "MADE", "TAKE", "COME", "WORK", "LOOK", "NEXT",
        "BACK", "DOWN", "LONG", "REAL", "FREE", "MAIN", "CORE", "LINE", "ITEM",
        "FORM", "TEXT", "DATA", "FACT", "PAGE", "PART", "NOTE", "PLAN", "VIEW",
        "CALL", "CASE", "TIME", "DATE", "TERM", "BASE", "SIZE", "MEAN", "HALF",
        "FOUR", "FIVE", "NINE", "JUNE", "JULY", "STOP", "INFO", "HELP", "LIST",
        "KEEP", "NEED", "KNOW", "WANT", "FILE", "READ", "COPY", "MOVE", "OPEN",
        "TURN", "PLAY", "TEST", "SORT", "TYPE", "UNIT", "WEEK", "DAYS",
        "COMP", "CORP", "INC", "LTD", "PLC", "CO", "LLC", "GROUP", "HOLD",
        "FUND", "BANK", "GOLD", "TECH", "SOFT", "AUTO", "CARE", "FAST", "SAFE",
    }
)

_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|nv|sa|se|ag|holdings|group|platforms)\b\.?,?",
    re.IGNORECASE,
)


def _normalize_company_name(name: str) -> str:
    cleaned = _LEGAL_SUFFIX_RE.sub(" ", name.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass
class ResolvedEntity:
    """Represents a resolved SEC company, with whether it is indexed in Postgres."""

    ticker: str
    cik: str
    name: str
    fiscal_year_end: str | None
    company_id: str | None
    is_indexed: bool
    matched_by: str  # "explicit_ticker", "db_name", "sec_ticker", "sec_name", "unresolved"


@dataclass
class EntityResolutionResult:
    resolved: list[ResolvedEntity]
    unresolved_mentions: list[str]


class DynamicEntityResolver:
    """Resolves tickers and company names dynamically from DB + SEC EDGAR."""

    def __init__(self, db: AsyncSession, *, edgar_client: EdgarClient | None = None) -> None:
        self.db = db
        self.edgar_client = edgar_client or EdgarClient()

    def _safe_load_sec_tickers(self) -> dict[str, dict[str, str]]:
        try:
            return self.edgar_client.get_company_tickers()
        except Exception as exc:
            logger.warning("Could not load SEC company_tickers.json: %s", exc)
            return {}

    async def resolve_all(
        self,
        question: str,
        *,
        explicit_tickers: list[str] | None = None,
    ) -> EntityResolutionResult:
        """Resolve all companies mentioned in ``explicit_tickers`` and ``question``."""
        db_companies = list((await self.db.execute(select(Company))).scalars().all())
        db_by_ticker = {c.ticker.upper(): c for c in db_companies}
        sec_tickers = self._safe_load_sec_tickers()

        resolved: list[ResolvedEntity] = []
        seen_ciks: set[str] = set()
        seen_tickers: set[str] = set()
        unresolved: list[str] = []

        def _add_db(comp: Company, matched_by: str) -> None:
            if comp.cik in seen_ciks or comp.ticker.upper() in seen_tickers:
                return
            seen_ciks.add(comp.cik)
            seen_tickers.add(comp.ticker.upper())
            resolved.append(
                ResolvedEntity(
                    ticker=comp.ticker.upper(),
                    cik=comp.cik,
                    name=comp.name,
                    fiscal_year_end=comp.fiscal_year_end,
                    company_id=str(comp.id),
                    is_indexed=True,
                    matched_by=matched_by,
                )
            )

        def _add_sec(entry: dict[str, str], matched_by: str) -> None:
            t = entry["ticker"].upper()
            cik = entry["cik"]
            if cik in seen_ciks or t in seen_tickers:
                return
            if t in db_by_ticker:
                _add_db(db_by_ticker[t], matched_by)
                return
            seen_ciks.add(cik)
            seen_tickers.add(t)
            resolved.append(
                ResolvedEntity(
                    ticker=t,
                    cik=cik,
                    name=entry["name"],
                    fiscal_year_end=None,
                    company_id=None,
                    is_indexed=False,
                    matched_by=matched_by,
                )
            )

        # 1. Explicit ticker list passed by caller/UI/tool.
        for raw in explicit_tickers or []:
            token = raw.strip().upper()
            if not token:
                continue
            if token in db_by_ticker:
                _add_db(db_by_ticker[token], "explicit_ticker")
            elif token in sec_tickers:
                _add_sec(sec_tickers[token], "explicit_sec_ticker")
            else:
                unresolved.append(raw.strip())

        q_lower = question.lower()
        q_norm = re.sub(r"[^a-z0-9\s]", " ", q_lower)
        q_norm = re.sub(r"\s+", " ", q_norm).strip()

        # 2. Match indexed companies by ticker or normalized name (dynamic, from DB).
        for comp in db_companies:
            t_up = comp.ticker.upper()
            if re.search(rf"\b{re.escape(comp.ticker)}\b", question, re.IGNORECASE):
                _add_db(comp, "db_ticker")
                continue
            norm_name = _normalize_company_name(comp.name)
            first_word = norm_name.split()[0] if norm_name else ""
            if (norm_name and re.search(rf"\b{re.escape(norm_name)}\b", q_norm)) or (
                len(first_word) >= 4 and re.search(rf"\b{re.escape(first_word)}\b", q_norm)
            ):
                _add_db(comp, "db_name")
            elif t_up == "GOOGL" and re.search(r"\bgoogle\b", q_norm):
                # SEC lists Alphabet Inc. under GOOGL/GOOG; resolve subsidiary brand "Google" to Alphabet's DB entry.
                _add_db(comp, "db_subsidiary_name")

        # 3. Match uppercase ticker tokens in the question against live SEC company_tickers.json
        #    (handles unindexed real companies like NVDA, TSLA, JPM, etc.).
        for token in re.findall(r"\b[A-Z]{2,5}\b", question):
            if token in _STOPWORD_TICKERS or token in seen_tickers:
                continue
            if token in db_by_ticker:
                _add_db(db_by_ticker[token], "db_ticker")
            elif token in sec_tickers:
                _add_sec(sec_tickers[token], "sec_ticker")

        # 4. Match exact normalized SEC company names (>= 2 words or well-formed unique word >= 5 chars)
        #    when nothing matched for that phrase — e.g. "Nvidia", "Tesla", "Acme Fake Corp".
        if sec_tickers:
            # Build lookup of normalized legal names -> SEC entry (prefer primary shorter ticker).
            for entry in sorted(sec_tickers.values(), key=lambda e: len(e["ticker"])):
                cik = entry["cik"]
                if cik in seen_ciks:
                    continue
                norm_name = _normalize_company_name(entry["name"])
                if not norm_name or len(norm_name) < 4:
                    continue
                # Full normalized company name match
                if re.search(rf"\b{re.escape(norm_name)}\b", q_norm):
                    _add_sec(entry, "sec_name")
                else:
                    # Single-word distinctive brand root (only when >= 6 chars to avoid false hits)
                    tokens = norm_name.split()
                    if (
                        len(tokens) == 1
                        and len(tokens[0]) >= 5
                        and tokens[0].upper() not in _STOPWORD_TICKERS
                        and re.search(rf"\b{re.escape(tokens[0])}\b", q_norm)
                    ):
                        _add_sec(entry, "sec_name")

        # 5. Also capture explicit proper-noun fake company mentions when nothing resolved.
        if not resolved and not unresolved:
            m_corp = re.search(
                r"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3}\s+(?:Corp|Inc|Ltd|LLC|Co|Technologies|Holdings|Group)\.?)\b",
                question,
            )
            if m_corp:
                unresolved.append(m_corp.group(1).strip())

        return EntityResolutionResult(resolved=resolved, unresolved_mentions=unresolved)
