"""Phase 6 hallucination detection, numeric grounding, attribution, and LLM judge.

Reuses and upgrades ``financeRagAi/backend/app/generation/grounding.py``:
- Extracts currency, scale (thousand/million/billion/trillion), percent, basis points,
  and per-share claims from generated answers.
- Checks EVERY numeric claim against evidence for the **right company**, **right period**,
  **right unit/currency**, and **right scale** within **1% tolerance** (catches wrong
  numbers, wrong company swaps, wrong period swaps, and million/billion swaps).
- Independently verifies code-calculated figures (margins, YoY growth, TTM) from their
  source inputs and formula.
- Checks source attribution (valid ``[N]`` citation indices and cited SEC URLs).
- Runs an optional Gemini faithfulness judge with retry + fallback model.
- Refuses any answer below ``FAITHFULNESS_THRESHOLD`` (default ``0.65``).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from google import genai
from google.genai import types

from app.core.config import settings

logger = logging.getLogger(__name__)

# Currency symbol -> ISO code.
_CURRENCY_MAP = {"$": "USD", "€": "EUR", "£": "GBP"}

# Scale word/suffix -> multiplier relative to base units (USD, shares, etc.).
_SCALE_MULTIPLIERS = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "mn": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
}

_NUMBER_CLAIM_RE = re.compile(
    r"(?P<sign>-|\()?"
    r"(?P<cur>[$€£])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>basis\s+points?|bps|percent|%|per\s+share|/share|trillion|billion|million|thousand|bn|mn|mm|tn|[kmbt])?"
    r"(?P<close_paren>\))?",
    re.IGNORECASE,
)

_PERIOD_IN_TEXT_RE = re.compile(
    r"\b(?:fy\s*'?(?P<fy1>20\d{2})\s*q(?P<fq1>[1-4])"
    r"|q(?P<fq2>[1-4])\s*(?:of\s+)?(?:fy\s*'?)?(?P<fy2>20\d{2})"
    r"|(?P<ord1>first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter\s+(?:of\s+)?(?:fiscal\s+(?:year\s+)?)?(?:fy\s*'?)?(?P<fy_ord1>20\d{2})"
    r"|(?:fiscal\s+(?:year\s+)?|fy\s*'?)?(?P<fy_ord2>20\d{2})\s+(?P<ord2>first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter"
    r"|(?:fy\s*'?(?P<fy3>20\d{2})|fiscal\s+(?:year\s+)?(?P<fy4>20\d{2})))\b",
    re.IGNORECASE,
)

_ORD_TO_Q = {
    "first": "1", "1st": "1",
    "second": "2", "2nd": "2",
    "third": "3", "3rd": "3",
    "fourth": "4", "4th": "4",
}

_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")
_URL_RE = re.compile(r"https?://[^\s\)\]>]+")

# Ignore trivial years (2000-2099), citation indices, markdown list numbers, and day numbers.
_SKIP_CONTEXT_RE = re.compile(
    r"(?:ended|filed|period|date|january|february|march|april|may|june|july|august|"
    r"september|october|november|december|form|item|section|accession|table|page|part|cik)\s*$",
    re.IGNORECASE,
)


@dataclass
class NumericClaim:
    raw: str
    value: float  # Scaled to base units (USD for currency, % points for %, bps for bps)
    kind: str  # "currency", "percent", "bps", "per_share", "plain"
    currency: str | None
    scale_label: str  # "thousand", "million", "billion", "trillion", "unit"
    sentence: str
    tickers: set[str] = field(default_factory=set)
    periods: set[str] = field(default_factory=set)  # normalized "FY2023 Q3" or "FY2023"
    citations: set[int] = field(default_factory=set)


@dataclass
class EvidenceNumber:
    raw: str
    value: float
    kind: str
    currency: str | None
    scale_label: str
    ticker: str
    period_key: str  # "FY2023 Q3" or "FY2023"
    source_id: int


def _normalize_period_token(text: str) -> set[str]:
    out: set[str] = set()
    for m in _PERIOD_IN_TEXT_RE.finditer(text):
        if m.group("fy1") and m.group("fq1"):
            out.add(f"FY{m.group('fy1')} Q{m.group('fq1')}")
        elif m.group("fy2") and m.group("fq2"):
            out.add(f"FY{m.group('fy2')} Q{m.group('fq2')}")
        elif m.group("ord1") and m.group("fy_ord1"):
            out.add(f"FY{m.group('fy_ord1')} Q{_ORD_TO_Q[m.group('ord1').lower()]}")
        elif m.group("ord2") and m.group("fy_ord2"):
            out.add(f"FY{m.group('fy_ord2')} Q{_ORD_TO_Q[m.group('ord2').lower()]}")
        else:
            yr = m.group("fy3") or m.group("fy4")
            if yr:
                out.add(f"FY{yr}")
    # Drop bare "FY2023" if a specific quarter like "FY2023 Q3" is also present for that year.
    quarterly_years = {p.split()[0] for p in out if " Q" in p}
    return {p for p in out if not (p in quarterly_years and " Q" not in p)}


def _detect_tickers_in_text(text: str, entities: list[dict[str, Any]]) -> set[str]:
    low = text.lower()
    hits: set[str] = set()
    for e in entities:
        t = str(e.get("ticker", "")).upper()
        if not t:
            continue
        name = str(e.get("name", "")).lower()
        root = re.sub(r"\b(?:inc|corp|corporation|platforms|co|ltd|plc)\b\.?", "", name).strip().split()
        root_word = root[0] if root else ""
        if (
            re.search(rf"\b{re.escape(t.lower())}\b", low)
            or (len(root_word) >= 4 and re.search(rf"\b{re.escape(root_word)}\b", low))
            or (t == "GOOGL" and re.search(r"\bgoogle\b", low))
        ):
            hits.add(t)
    return hits


def _parse_single_match(m: re.Match[str], full_text: str) -> tuple[float, str, str | None, str] | None:
    cur_sym = m.group("cur")
    raw_num = m.group("num")
    unit_raw = (m.group("unit") or "").strip().lower()
    start, end = m.start(), m.end()

    # Skip markdown citation numbers like [1], [2] and numbers inside URLs/accessions.
    before = full_text[max(0, start - 2) : start]
    after = full_text[end : min(len(full_text), end + 2)]
    if before.endswith("[") and after.startswith("]"):
        return None
    if before.endswith("000") or (after.startswith("-") and len(raw_num) >= 4):
        return None

    # Ignore bare integers inside URLs.
    line_before = full_text[max(0, start - 80) : start]
    if "http://" in line_before or "https://" in line_before:
        last_space = max(line_before.rfind(" "), line_before.rfind("\n"))
        url_tail = line_before[last_space + 1 :]
        if "http://" in url_tail or "https://" in url_tail:
            return None

    # Require either currency, unit, comma-formatted number, or decimal number — skip tiny plain counts/years/bullets.
    num_val = float(raw_num.replace(",", ""))
    if not cur_sym and not unit_raw:
        if 1990 <= num_val <= 2099 and "." not in raw_num and "," not in raw_num:
            return None
        if "," not in raw_num and "." not in raw_num:
            return None  # e.g. "1.", "2.", "53 weeks", "4 quarters"
        if _SKIP_CONTEXT_RE.search(full_text[max(0, start - 24) : start]):
            return None

    # Avoid picking up trailing letter from words like "53 weeks" or "10-Q" or "10-K".
    if unit_raw in ("k", "m", "b", "t") and re.match(r"^[a-zA-Z]", full_text[end : end + 1]):
        return None
    # Guard "10-K" / "10-Q" / "8-K" form names.
    if re.search(r"-$", before) and unit_raw in ("k", "q"):
        return None
    if re.match(r"^-(?:k|q)\b", after, re.IGNORECASE):
        return None

    negative = m.group("sign") == "-"
    if m.group("sign") == "(" and m.group("close_paren") == ")":
        # Treat ($X) immediately following a positive currency phrase like "$81.797 billion ($81,797,000,000)"
        # as a parenthetical restatement rather than a negative number!
        ctx_before = full_text[max(0, start - 28) : start]
        is_restatement = bool(re.search(r"[\$€£]\s*\d[\d,\.]*\s*(?:billion|million|thousand|bn|mn|mm|k|m|b)?\s*\*?\s*$", ctx_before, re.IGNORECASE))
        if not is_restatement:
            negative = True
    if negative:
        num_val = -num_val

    if unit_raw in ("bps", "basis point", "basis points"):
        return num_val, "bps", None, "bps"
    if unit_raw in ("%", "percent"):
        return num_val, "percent", None, "percent"
    if unit_raw in ("per share", "/share"):
        return num_val, "per_share", _CURRENCY_MAP.get(cur_sym or "$", "USD"), "unit"

    mult = _SCALE_MULTIPLIERS.get(unit_raw, 1.0)
    scale_label = (
        "trillion" if mult == 1e12 else
        "billion" if mult == 1e9 else
        "million" if mult == 1e6 else
        "thousand" if mult == 1e3 else
        "unit"
    )
    if cur_sym:
        return num_val * mult, "currency", _CURRENCY_MAP[cur_sym], scale_label
    if mult > 1.0:
        # "81.8 billion" without "$" is still a scaled monetary/quantity value.
        return num_val * mult, "currency", None, scale_label
    return num_val, "plain", None, "unit"


def extract_financial_claims(
    answer: str,
    entities: list[dict[str, Any]],
) -> list[NumericClaim]:
    """Extract numeric claims with sentence-level company, period, and citation bindings."""
    # Split into lines/sentences while keeping markdown bullets/headers cleanly separated.
    raw_lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    segments: list[str] = []
    for ln in raw_lines:
        # Skip pure source-list lines (URLs/headings) from numeric claim extraction.
        if re.match(r"^#{1,4}\s*(?:sources?|cites?|citations?|references?)", ln, re.IGNORECASE):
            break
        if ln.lower().startswith(("- **sec url", "* **sec url", "* **url:", "- **url:")):
            continue
        if ln.lower().startswith(("* **period-end", "- **period-end", "* **filing form", "- **filing form")):
            continue
        # Remove inline markdown URL targets `[label](https://...)` -> `label` so URL digits never trigger false claims.
        cleaned_ln = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", ln)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\*\-])", cleaned_ln)
        segments.extend(parts)

    claims: list[NumericClaim] = []
    seen_span: set[tuple[int, str]] = set()
    # Track active section/bullet heading company & period (e.g. "* **Apple Inc. (AAPL)**" header above bullets).
    active_tickers: set[str] = set()
    active_periods: set[str] = set()

    for idx, seg in enumerate(segments):
        seg_tickers = _detect_tickers_in_text(seg, entities)
        seg_periods = _normalize_period_token(seg)
        if seg.startswith(("#", "**")) or (len(seg_tickers) == 1 and ":" not in seg):
            active_tickers = seg_tickers
        if seg_periods:
            active_periods = seg_periods

        eff_tickers = seg_tickers or active_tickers
        eff_periods = seg_periods or active_periods
        cits = {int(n) for n in _CITATION_TAG_RE.findall(seg)}

        for m in _NUMBER_CLAIM_RE.finditer(seg):
            parsed = _parse_single_match(m, seg)
            if parsed is None:
                continue
            val, kind, cur, scale_label = parsed
            raw = m.group(0).strip()
            # Skip parenthetical duplicate exact USD directly following B/M shorthand e.g. "$81.797B ($81,797,000,000)" — still verify it!
            key = (idx, raw)
            if key in seen_span:
                continue
            seen_span.add(key)
            claims.append(
                NumericClaim(
                    raw=raw,
                    value=val,
                    kind=kind,
                    currency=cur,
                    scale_label=scale_label,
                    sentence=seg,
                    tickers=set(eff_tickers),
                    periods=set(eff_periods),
                    citations=cits,
                )
            )
    return claims


def _build_evidence_numbers(
    figures: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> list[EvidenceNumber]:
    ev: list[EvidenceNumber] = []

    # 1. Exact structured XBRL / calculated figures (highest trust).
    for idx, f in enumerate(figures, start=1):
        try:
            val = float(Decimal(str(f["value"])))
        except Exception:
            continue
        unit = str(f.get("unit", "USD"))
        kind = "percent" if unit == "%" else ("per_share" if "share" in unit.lower() else "currency")
        cur = None if kind == "percent" else "USD"
        p_raw = str(f.get("period_label", ""))
        p_set = _normalize_period_token(p_raw)
        p_key = sorted(p_set, key=len, reverse=True)[0] if p_set else p_raw
        ev.append(
            EvidenceNumber(
                raw=str(f.get("formatted_value", f["value"])),
                value=val,
                kind=kind,
                currency=cur,
                scale_label="unit",
                ticker=str(f.get("ticker", "")).upper(),
                period_key=p_key,
                source_id=idx,
            )
        )

    # 2. Numeric tokens inside retrieved (NON-OCR!) filing table/prose excerpts.
    for c in citations:
        if c.get("chunk_type") == "xbrl" or c.get("unverified_ocr"):
            continue
        text = str(c.get("excerpt", ""))
        ticker = str(c.get("ticker", "")).upper()
        p_set = _normalize_period_token(str(c.get("fiscal_period", "")))
        p_key = sorted(p_set, key=len, reverse=True)[0] if p_set else str(c.get("fiscal_period", ""))
        cid = int(c.get("id", 0))
        for m in _NUMBER_CLAIM_RE.finditer(text):
            parsed = _parse_single_match(m, text)
            if parsed is None:
                continue
            val, kind, cur, scale_label = parsed
            ev.append(
                EvidenceNumber(
                    raw=m.group(0).strip(),
                    value=val,
                    kind=kind,
                    currency=cur,
                    scale_label=scale_label,
                    ticker=ticker,
                    period_key=p_key,
                    source_id=cid,
                )
            )
    return ev


def _values_match(claim_val: float, ev_val: float, kind: str, tolerance: float = 0.01) -> bool:
    if kind in ("percent", "bps"):
        # For percentages/bps allow 1% relative OR 0.1pp rounding tolerance (e.g. 25.3% vs 25.31%).
        return abs(claim_val - ev_val) <= max(0.1, abs(ev_val) * tolerance)
    if ev_val == 0:
        return abs(claim_val) < 1e-6
    return abs(claim_val - ev_val) / abs(ev_val) <= tolerance


def _period_matches(claim_periods: set[str], ev_period: str) -> bool:
    return (not claim_periods) or (ev_period in claim_periods)


def verify_numeric_claims(
    answer: str,
    *,
    entities: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Check every numeric claim against evidence for right company, period, unit, scale (1% tol)."""
    claims = extract_financial_claims(answer, entities)
    ev_numbers = _build_evidence_numbers(figures, citations)

    # Also compute allowed pair differences for comparisons (e.g. "Apple led by $75.891B") so true arithmetic isn't flagged!
    computed_diffs: list[tuple[float, set[str], set[str]]] = []
    usd_figs = [f for f in figures if f.get("unit") == "USD"]
    for i in range(len(usd_figs)):
        for j in range(i + 1, len(usd_figs)):
            try:
                v1 = float(Decimal(str(usd_figs[i]["value"])))
                v2 = float(Decimal(str(usd_figs[j]["value"])))
            except Exception:
                continue
            p1 = _normalize_period_token(str(usd_figs[i].get("period_label", "")))
            p2 = _normalize_period_token(str(usd_figs[j].get("period_label", "")))
            if usd_figs[i].get("metric") == usd_figs[j].get("metric") and (p1 == p2 or not (p1 and p2)):
                tset = {str(usd_figs[i]["ticker"]).upper(), str(usd_figs[j]["ticker"]).upper()}
                computed_diffs.append((abs(v1 - v2), tset, p1 | p2))

    verified: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for claim in claims:
        # Step 1: exact match on (value within 1% + kind + currency + company + period).
        full_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind == claim.kind
                and (claim.currency is None or e.currency is None or claim.currency == e.currency)
                and (not claim.tickers or e.ticker in claim.tickers)
                and _period_matches(claim.periods, e.period_key)
                and _values_match(claim.value, e.value, claim.kind, tolerance=tolerance)
            ),
            None,
        )
        if full_hit is not None:
            verified.append(
                {
                    "claim": claim.raw,
                    "matched_evidence": full_hit.raw,
                    "ticker": full_hit.ticker,
                    "period": full_hit.period_key,
                    "source_id": full_hit.source_id,
                }
            )
            continue

        # Check legitimate comparison difference (e.g. AAPL - GOOGL revenue = $75.891B).
        if claim.kind == "currency":
            diff_hit = next(
                (
                    d
                    for d in computed_diffs
                    if _values_match(abs(claim.value), d[0], "currency", tolerance=tolerance)
                    and (not claim.tickers or claim.tickers.issubset(d[1]) or bool(claim.tickers & d[1]))
                    and (not claim.periods or bool(claim.periods & d[2]))
                ),
                None,
            )
            if diff_hit is not None:
                verified.append(
                    {
                        "claim": claim.raw,
                        "matched_evidence": f"calculated_diff({diff_hit[0]:,.0f})",
                        "ticker": "/".join(sorted(diff_hit[1])),
                        "period": "/".join(sorted(diff_hit[2])),
                        "source_id": None,
                    }
                )
                continue

        # Step 2: Diagnose exact failure reason!
        scale_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind == claim.kind
                and any(
                    _values_match(claim.value * factor, e.value, claim.kind, tolerance=tolerance)
                    for factor in (1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9)
                )
            ),
            None,
        )
        if scale_hit is not None:
            issues.append(
                {
                    "claim": claim.raw,
                    "reason": "scale_mismatch",
                    "detail": (
                        f"Scale mismatch: '{claim.raw}' ({claim.scale_label}) differs by a power of 1000 "
                        f"from evidence '{scale_hit.raw}' ({scale_hit.ticker} {scale_hit.period_key})."
                    ),
                }
            )
            continue

        cur_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind == claim.kind
                and claim.currency
                and e.currency
                and claim.currency != e.currency
                and _values_match(claim.value, e.value, claim.kind, tolerance=tolerance)
            ),
            None,
        )
        if cur_hit is not None:
            issues.append(
                {
                    "claim": claim.raw,
                    "reason": "currency_mismatch",
                    "detail": f"Currency mismatch: '{claim.raw}' ({claim.currency}) vs evidence '{cur_hit.raw}' ({cur_hit.currency}).",
                }
            )
            continue

        wrong_co_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind == claim.kind
                and claim.tickers
                and e.ticker not in claim.tickers
                and _values_match(claim.value, e.value, claim.kind, tolerance=tolerance)
            ),
            None,
        )
        if wrong_co_hit is not None:
            issues.append(
                {
                    "claim": claim.raw,
                    "reason": "wrong_company",
                    "detail": (
                        f"Company mismatch: '{claim.raw}' attributed to {sorted(claim.tickers)}, "
                        f"but evidence belongs to {wrong_co_hit.ticker} ({wrong_co_hit.period_key})."
                    ),
                }
            )
            continue

        wrong_period_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind == claim.kind
                and claim.periods
                and not _period_matches(claim.periods, e.period_key)
                and (not claim.tickers or e.ticker in claim.tickers)
                and _values_match(claim.value, e.value, claim.kind, tolerance=tolerance)
            ),
            None,
        )
        if wrong_period_hit is not None:
            issues.append(
                {
                    "claim": claim.raw,
                    "reason": "wrong_period",
                    "detail": (
                        f"Period mismatch: '{claim.raw}' attributed to {sorted(claim.periods)}, "
                        f"but evidence belongs to {wrong_period_hit.ticker} {wrong_period_hit.period_key}."
                    ),
                }
            )
            continue

        unit_hit = next(
            (
                e
                for e in ev_numbers
                if e.kind != claim.kind
                and _values_match(claim.value, e.value, "percent", tolerance=tolerance)
            ),
            None,
        )
        if unit_hit is not None:
            issues.append(
                {
                    "claim": claim.raw,
                    "reason": "unit_mismatch",
                    "detail": f"Unit mismatch: '{claim.raw}' ({claim.kind}) vs evidence '{unit_hit.raw}' ({unit_hit.kind}).",
                }
            )
            continue

        issues.append(
            {
                "claim": claim.raw,
                "reason": "unsupported_number",
                "detail": f"Number '{claim.raw}' does not match any verified XBRL or filing evidence within 1%.",
            }
        )

    total = len(verified) + len(issues)
    numeric_score = (len(verified) / total) if total > 0 else 1.0
    return {
        "total_claims": total,
        "verified_count": len(verified),
        "issue_count": len(issues),
        "numeric_score": round(numeric_score, 4),
        "verified": verified,
        "issues": issues,
    }


def verify_calculated_figures(figures: list[dict[str, Any]]) -> dict[str, Any]:
    """Independently re-compute margins, YoY growth, and TTM from recorded source inputs."""
    checked = 0
    failed: list[dict[str, Any]] = []

    for f in figures:
        if f.get("method") != "calculated":
            continue
        inputs = f.get("inputs") or []
        metric = str(f.get("metric", ""))
        try:
            reported = Decimal(str(f["value"]))
        except Exception:
            failed.append({"metric": metric, "reason": "invalid_reported_value"})
            continue

        if metric.endswith("_ttm") and len(inputs) == 4:
            checked += 1
            expected = sum((Decimal(str(i["value"])) for i in inputs), Decimal("0"))
            if abs(reported - expected) > Decimal("1"):
                failed.append({"metric": metric, "reported": str(reported), "expected": str(expected)})
        elif metric.endswith("_margin") and len(inputs) == 2:
            checked += 1
            num = Decimal(str(inputs[0]["value"]))
            den = Decimal(str(inputs[1]["value"]))
            if den != 0:
                expected = ((num / den) * Decimal("100")).quantize(Decimal("0.01"))
                if abs(reported - expected) > Decimal("0.05"):
                    failed.append({"metric": metric, "reported": str(reported), "expected": str(expected)})
        elif metric.endswith("_yoy_growth") and len(inputs) == 2:
            checked += 1
            cur = Decimal(str(inputs[0]["value"]))
            prev = Decimal(str(inputs[1]["value"]))
            if prev != 0:
                expected = (((cur - prev) / abs(prev)) * Decimal("100")).quantize(Decimal("0.01"))
                if abs(reported - expected) > Decimal("0.05"):
                    failed.append({"metric": metric, "reported": str(reported), "expected": str(expected)})

    score = ((checked - len(failed)) / checked) if checked > 0 else 1.0
    return {"checked": checked, "failed": failed, "calculation_score": round(score, 4)}


def verify_source_attribution(answer: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify inline ``[N]`` citation indices and any URLs present in the answer."""
    valid_ids = {int(c["id"]) for c in citations if "id" in c}
    valid_urls = {str(c.get("source_url", "")).rstrip("/") for c in citations if c.get("source_url")}

    used_ids = [int(n) for n in _CITATION_TAG_RE.findall(answer)]
    invalid_ids = sorted({n for n in used_ids if n not in valid_ids})

    used_urls = [u.rstrip(").,;") for u in _URL_RE.findall(answer)]
    invalid_urls = sorted({u for u in used_urls if valid_urls and u not in valid_urls})

    has_citations = bool(used_ids) or not citations
    score = 1.0
    if not has_citations:
        score -= 0.5
    if invalid_ids:
        score -= 0.5
    if invalid_urls:
        score -= 0.5
    score = max(0.0, score)

    return {
        "valid_citation_count": len([n for n in used_ids if n in valid_ids]),
        "invalid_citation_ids": invalid_ids,
        "invalid_urls": invalid_urls,
        "attribution_score": round(score, 4),
    }


def judge_faithfulness_with_model(
    question: str,
    answer: str,
    evidence_text: str,
    *,
    fixed_model: str | None = None,
    allow_fallback: bool = True,
    before_attempt: Any | None = None,
) -> tuple[float | None, list[str], str | None, str]:
    """Use Gemini as a faithfulness judge (0.0-1.0), returning ``(score, unsupported, err, model_used)``.

    When ``fixed_model`` is specified with ``allow_fallback=False``, NO silent
    switching to any fallback model occurs (used by reproducible Phase 8 evals).
    """
    primary = fixed_model or settings.AI_MODEL
    if not settings.GOOGLE_API_KEY:
        return None, [], "GOOGLE_API_KEY not configured", primary

    prompt = (
        "You are a strict financial fact-checking judge.\n"
        "Compare the ASSISTANT ANSWER strictly against the EVIDENCE.\n"
        "Return ONLY valid JSON with keys:\n"
        '  {"score": <float 0.0 to 1.0>, "unsupported_claims": [<short strings>]}\n'
        "Scoring:\n"
        "- 1.0: Every number, company, period, and factual claim is directly supported by EVIDENCE.\n"
        "- 0.5: Some unsupported extrapolations or missing precision.\n"
        "- 0.0: Fabricated numbers, wrong company/period attribution, or unsupported claims.\n\n"
        f"QUESTION: {question}\n\n"
        f"EVIDENCE:\n{evidence_text[:12000]}\n\n"
        f"ASSISTANT ANSWER:\n{answer}\n"
    )
    models_to_try = [primary]
    if allow_fallback:
        fallback_order = list(getattr(settings, "AI_FALLBACK_MODELS", []) or [])
        if settings.AI_FALLBACK_MODEL and settings.AI_FALLBACK_MODEL not in fallback_order:
            fallback_order.insert(0, settings.AI_FALLBACK_MODEL)
        for fb in fallback_order:
            if fb and fb != primary:
                models_to_try.append(fb)

    last_err: str | None = None
    for idx, model_name in enumerate(models_to_try):
        if before_attempt is not None:
            before_attempt(model_name, idx)
        try:
            client = genai.Client(
                api_key=settings.GOOGLE_API_KEY,
                http_options=types.HttpOptions(timeout=min(settings.GEMINI_TIMEOUT_MS, 25000)),
            )
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = (resp.text or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            parsed = json.loads(raw)
            score = float(parsed.get("score", 0.0))
            score = max(0.0, min(1.0, score))
            unsupported = [str(x) for x in (parsed.get("unsupported_claims") or [])]
            return score, unsupported, None, model_name
        except Exception as exc:
            last_err = f"{model_name}: {type(exc).__name__}"
            logger.warning("Faithfulness judge failed on %s: %s", model_name, exc)
    return None, [], last_err, primary


def judge_faithfulness_with_llm(
    question: str,
    answer: str,
    evidence_text: str,
    *,
    fixed_model: str | None = None,
    allow_fallback: bool = True,
) -> tuple[float | None, list[str], str | None]:
    """Backward-compatible wrapper returning ``(score, unsupported, err)``."""
    score, unsupported, err, _ = judge_faithfulness_with_model(
        question,
        answer,
        evidence_text,
        fixed_model=fixed_model,
        allow_fallback=allow_fallback,
    )
    return score, unsupported, err


def verify_answer(
    *,
    question: str,
    answer: str,
    entities: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    evidence_text: str,
    run_llm_judge: bool = True,
    threshold: float | None = None,
    judge_model: str | None = None,
    allow_judge_fallback: bool = True,
    before_judge_attempt: Any | None = None,
) -> dict[str, Any]:
    """Run all Phase 6 checks and decide whether to pass, warn, or refuse (<0.65)."""
    t0 = time.perf_counter()
    thresh = settings.FAITHFULNESS_THRESHOLD if threshold is None else threshold

    num_res = verify_numeric_claims(answer, entities=entities, figures=figures, citations=citations)
    calc_res = verify_calculated_figures(figures)
    attr_res = verify_source_attribution(answer, citations)

    judge_t0 = time.perf_counter()
    judge_score: float | None = None
    unsupported_claims: list[str] = []
    judge_error: str | None = None
    judge_model_used: str | None = judge_model or settings.AI_MODEL
    if run_llm_judge and citations:
        if judge_model is None and allow_judge_fallback:
            judge_score, unsupported_claims, judge_error = judge_faithfulness_with_llm(
                question,
                answer,
                evidence_text,
            )
            judge_model_used = settings.AI_MODEL
        else:
            judge_score, unsupported_claims, judge_error, judge_model_used = judge_faithfulness_with_model(
                question,
                answer,
                evidence_text,
                fixed_model=judge_model,
                allow_fallback=allow_judge_fallback,
                before_attempt=before_judge_attempt,
            )
    else:
        judge_model_used = None
    judge_ms = round((time.perf_counter() - judge_t0) * 1000, 1)

    # Combine component scores (renormalize if LLM judge unavailable).
    if judge_score is not None:
        faithfulness = (
            0.45 * num_res["numeric_score"]
            + 0.20 * attr_res["attribution_score"]
            + 0.10 * calc_res["calculation_score"]
            + 0.25 * judge_score
        )
    else:
        faithfulness = (
            0.60 * num_res["numeric_score"]
            + 0.25 * attr_res["attribution_score"]
            + 0.15 * calc_res["calculation_score"]
        )

    critical_reasons = {"wrong_company", "wrong_period", "scale_mismatch", "currency_mismatch"}
    has_critical_numeric_error = any(i["reason"] in critical_reasons for i in num_res["issues"])
    has_fabricated_citation = bool(attr_res["invalid_citation_ids"] or attr_res["invalid_urls"])
    if has_critical_numeric_error:
        # Cap faithfulness below threshold on serious factual attribution/scale errors.
        faithfulness = min(faithfulness, 0.45)
    elif has_fabricated_citation:
        # Fabricated citation IDs or unverified URLs must fail the 0.65 refusal gate.
        faithfulness = min(faithfulness, 0.50)
    elif judge_score is not None and judge_score < 0.5 and unsupported_claims:
        # Severe unsupported narrative claims flagged by the LLM judge must also trigger refusal.
        faithfulness = min(faithfulness, 0.55)

    faithfulness = round(faithfulness, 4)
    refused = faithfulness < thresh
    status = "refused" if refused else ("warning" if (num_res["issues"] or unsupported_claims or attr_res["invalid_citation_ids"] or attr_res["invalid_urls"]) else "verified")

    return {
        "status": status,
        "refused": refused,
        "threshold": thresh,
        "faithfulness_score": faithfulness,
        "numeric": num_res,
        "calculations": calc_res,
        "attribution": attr_res,
        "llm_judge": {
            "ran": judge_score is not None,
            "model": judge_model_used,
            "score": round(judge_score, 4) if judge_score is not None else None,
            "unsupported_claims": unsupported_claims,
            "error": judge_error,
            "latency_ms": judge_ms,
        },
        "total_verification_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def build_refusal_message(
    verification: dict[str, Any],
    figures: list[dict[str, Any]],
) -> str:
    """Safe refusal message when faithfulness falls below threshold (never repeats bad claims)."""
    issue_lines = [f"- {i['detail']}" for i in verification["numeric"]["issues"][:5]]
    for u in verification["llm_judge"]["unsupported_claims"][:3]:
        issue_lines.append(f"- Unsupported claim: {u}")
    if verification["attribution"]["invalid_citation_ids"]:
        issue_lines.append(
            f"- Invalid citation IDs: {verification['attribution']['invalid_citation_ids']}"
        )
    if verification["attribution"]["invalid_urls"]:
        issue_lines.append(
            f"- Invalid/unverified URLs: {verification['attribution']['invalid_urls']}"
        )

    parts = [
        f"Answer refused (faithfulness score {verification['faithfulness_score']:.2f} "
        f"< threshold {verification['threshold']:.2f}) because verification detected unsupported or mismatched claims:",
        *issue_lines,
    ]
    if figures:
        parts.append("\nVerified source figures from SEC XBRL:")
        for f in figures:
            parts.append(
                f"- {f['ticker']} {f['period_label']} {f['label']}: {f['formatted_value']} "
                f"([{f['form']} {f['period_label']}]({f['source_url']}))"
            )
    return "\n".join(parts)
