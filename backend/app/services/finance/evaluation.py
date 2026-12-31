"""Resumable Phase 8 evaluation harness with caching and strict fixed models.

Design guarantees:
1. **No silent model switching:** ``answer_model`` and ``judge_model`` are pinned
   for the entire run (``allow_fallback=False``). If a model returns 429/503/timeout,
   the error is recorded on that question so the run can be resumed later.
2. **Resumable across restarts:** Completed ``EvalResult`` rows in PostgreSQL
   (``error_message IS NULL`` and ``answer IS NOT NULL``) are skipped when resuming
   a ``run_id``.
3. **Persistent disk cache:** Responses are cached in JSON keyed by
   ``sha256(config_name | question_key | answer_model | judge_model | index_version)``
   so reruns never spend duplicate Gemini API calls.
4. **Model provenance recorded:** Every cached entry, every ``EvalResult`` row
   (inside ``step_timings_json``), and every ``EvalRun`` row records both
   ``answer_model`` and ``judge_model`` plus whether the result came from cache.
5. **Verification gate:** ``run_evaluation`` refuses to execute unverified
   questions unless ``allow_unverified=True`` is explicitly requested.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models.evaluation import EvalQuestion, EvalResult, EvalRun

logger = logging.getLogger(__name__)

# Verified live Gemini AI Studio free-tier model IDs (checked 2026-12-31):
# - gemini-3.5-flash-lite: 15 RPM, 500 RPD -> pinned for answers (run <= 10 RPM for safety).
# - gemini-3.1-flash-lite: 15 RPM, 500 RPD -> pinned for judging (separate quota pool).
# (Regular Flash models are capped at 20 RPD on free tier.)
DEFAULT_EVAL_ANSWER_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EVAL_JUDGE_MODEL = "gemini-3.1-flash-lite"
MAX_EVAL_RPM = 10

# Illustrative published paid-tier USD per 1M tokens (free tier is $0; shown for budgeting).
EST_INPUT_USD_PER_1M: dict[str, float] = {
    "gemini-3.5-flash-lite": 0.10,
    "gemini-3.1-flash-lite": 0.10,
    "gemini-2.5-flash": 0.30,
    "gemini-2.5-flash-lite": 0.10,
    "gemini-2.5-pro": 1.25,
    "gemini-3.5-flash": 0.30,
}
EST_OUTPUT_USD_PER_1M: dict[str, float] = {
    "gemini-3.5-flash-lite": 0.40,
    "gemini-3.1-flash-lite": 0.40,
    "gemini-2.5-flash": 2.50,
    "gemini-2.5-flash-lite": 0.40,
    "gemini-2.5-pro": 10.00,
    "gemini-3.5-flash": 2.50,
}

VALID_CONFIGS = ("basic_rag", "hybrid", "hybrid_grounding")

_REFUSAL_PHRASES = (
    "not found",
    "not indexed",
    "not currently indexed",
    "cannot answer",
    "answer refused",
    "insufficient",
    "no matching evidence",
    "not available in",
    "will not fall back",
    "do not have",
    "company not found",
)


@dataclass
class EvalConfig:
    """Configuration for one reproducible benchmark run."""

    config_name: str = "hybrid_grounding"
    answer_model: str = DEFAULT_EVAL_ANSWER_MODEL
    judge_model: str = DEFAULT_EVAL_JUDGE_MODEL
    faithfulness_threshold: float = 0.65
    index_version: str = "v1-sec-fy22-23"
    cache_path: Path = Path("data/finance/eval_cache.json")
    max_requests_per_minute: int = MAX_EVAL_RPM
    max_attempts_per_model: int = 500
    allow_unverified: bool = False
    prose_top_k: int = 5
    table_top_k: int = 5
    # Deterministic retrieval-only switches per config
    use_reranker: bool = True
    run_verification: bool = True
    run_llm_judge: bool = True

    def __post_init__(self) -> None:
        if self.config_name not in VALID_CONFIGS:
            raise ValueError(f"Unknown config_name '{self.config_name}'. Expected one of {VALID_CONFIGS}.")
        if not (1 <= self.max_requests_per_minute <= MAX_EVAL_RPM):
            raise ValueError(
                f"max_requests_per_minute must be between 1 and {MAX_EVAL_RPM} (got {self.max_requests_per_minute})."
            )
        if self.config_name == "basic_rag":
            self.use_reranker = False
            self.run_verification = False
            self.run_llm_judge = False
        elif self.config_name == "hybrid":
            self.use_reranker = True
            self.run_verification = False
            self.run_llm_judge = False
        elif self.config_name == "hybrid_grounding":
            self.use_reranker = True
            self.run_verification = True
            self.run_llm_judge = True


def make_cache_key(
    *,
    config_name: str,
    question_key: str,
    answer_model: str,
    judge_model: str,
    index_version: str,
) -> str:
    raw = f"{config_name}|{question_key}|{answer_model}|{judge_model}|{index_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EvalCache:
    """Simple atomic JSON disk cache keyed by config + question + pinned models + index version."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except Exception as exc:
                logger.warning("Could not load eval cache %s (%s); starting fresh.", self.path, exc)
                self._data = {}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._data.get(key)
        return dict(entry) if isinstance(entry, dict) else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self._data)


def _is_quota_error(msg: str | None) -> bool:
    if not msg:
        return False
    low = msg.lower()
    return any(tok in low for tok in ("429", "quota", "resource_exhausted", "rate limit"))


class AttemptRateLimiter:
    """Thread-safe limiter that spaces AND counts EVERY HTTP attempt (including retries)."""

    def __init__(self, *, rpm: int, max_attempts_per_model: int = 500) -> None:
        import threading

        self.rpm = rpm
        self.min_interval = 60.0 / max(1, rpm)
        self.max_attempts_per_model = max_attempts_per_model
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self.attempts_by_model: dict[str, int] = {}

    @property
    def total_attempts(self) -> int:
        return sum(self.attempts_by_model.values())

    def acquire(self, model_name: str, attempt_index: int = 0) -> None:
        with self._lock:
            used = self.attempts_by_model.get(model_name, 0)
            if used >= self.max_attempts_per_model:
                raise RuntimeError(
                    f"429 daily attempt cap reached for {model_name}: {used}/{self.max_attempts_per_model}"
                )
            now = time.monotonic()
            wait_s = self.min_interval - (now - self._last_ts) if self._last_ts > 0 else 0.0
            if wait_s > 0:
                time.sleep(wait_s)
            self._last_ts = time.monotonic()
            self.attempts_by_model[model_name] = used + 1


def estimate_gemini_budget(
    *,
    num_answerable: int = 50,
    num_unanswerable: int = 8,
    configs: tuple[str, ...] = VALID_CONFIGS,
    answer_model: str = DEFAULT_EVAL_ANSWER_MODEL,
    judge_model: str = DEFAULT_EVAL_JUDGE_MODEL,
    rpm: int = MAX_EVAL_RPM,
    answer_model_rpd: int = 500,
    judge_model_rpd: int = 500,
    judge_all_configs: bool = False,
) -> dict[str, Any]:
    """Estimate total Gemini API calls, wall-clock duration, and days under free-tier caps."""
    total_q = num_answerable + num_unanswerable
    per_config: list[dict[str, Any]] = []
    total_answer_calls = 0
    total_judge_calls = 0

    for cfg in configs:
        # Unanswerable unknown-company/missing-period questions often refuse deterministically
        # without calling Gemini; assume worst-case = all total_q call answer LLM.
        ans_calls = total_q
        runs_judge = judge_all_configs or cfg == "hybrid_grounding"
        jdg_calls = total_q if runs_judge else 0
        total_answer_calls += ans_calls
        total_judge_calls += jdg_calls
        per_config.append(
            {
                "config": cfg,
                "questions": total_q,
                "worst_case_answer_calls": ans_calls,
                "worst_case_judge_calls": jdg_calls,
                "answer_model": answer_model,
                "judge_model": judge_model if runs_judge else None,
            }
        )

    same_model = answer_model == judge_model
    if same_model:
        total_days = math.ceil((total_answer_calls + total_judge_calls) / max(1, answer_model_rpd))
    else:
        ans_days = math.ceil(total_answer_calls / max(1, answer_model_rpd))
        jdg_days = math.ceil(total_judge_calls / max(1, judge_model_rpd))
        total_days = max(ans_days, jdg_days)

    # Approximate paid-tier token cost (free tier itself costs $0).
    avg_in_ans, avg_out_ans = 2200, 450
    avg_in_jdg, avg_out_jdg = 2600, 120
    est_paid_usd = (
        total_answer_calls
        * (
            (avg_in_ans / 1e6) * EST_INPUT_USD_PER_1M.get(answer_model, 0.30)
            + (avg_out_ans / 1e6) * EST_OUTPUT_USD_PER_1M.get(answer_model, 2.50)
        )
        + total_judge_calls
        * (
            (avg_in_jdg / 1e6) * EST_INPUT_USD_PER_1M.get(judge_model, 0.10)
            + (avg_out_jdg / 1e6) * EST_OUTPUT_USD_PER_1M.get(judge_model, 0.40)
        )
    )
    min_wall_minutes = round((total_answer_calls + total_judge_calls) / max(1, rpm), 1)

    return {
        "total_questions": total_q,
        "answerable": num_answerable,
        "unanswerable": num_unanswerable,
        "configs": per_config,
        "worst_case_answer_calls": total_answer_calls,
        "worst_case_judge_calls": total_judge_calls,
        "worst_case_total_calls": total_answer_calls + total_judge_calls,
        "answer_model": answer_model,
        "judge_model": judge_model,
        "same_model_pool": same_model,
        "assumed_rpm": rpm,
        "assumed_answer_rpd": answer_model_rpd,
        "assumed_judge_rpd": judge_model_rpd,
        "estimated_days_at_free_rpd": total_days,
        "min_wall_minutes_at_rpm": min_wall_minutes,
        "estimated_paid_equiv_usd": round(est_paid_usd, 4),
    }


def _normalize_number_tokens(text: str) -> list[float]:
    """Extract numeric magnitudes in raw USD/percent/share units for precision checks."""
    values: list[float] = []
    # Match optional sign, digits with commas/decimals, optional scale suffix (B/M/K/billion/million)
    pattern = re.compile(
        r"(-?\$?\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand|[BMK%])?(?!\w)",
        re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        raw_num = m.group(1).replace("$", "").replace(",", "")
        unit = (m.group(2) or "").lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if unit in ("b", "billion"):
            val *= 1e9
        elif unit in ("m", "million"):
            val *= 1e6
        elif unit in ("k", "thousand"):
            val *= 1e3
        values.append(val)
    return values


def compute_numeric_precision(answer: str, expected_figures: list[dict[str, Any]], tolerance: float = 0.01) -> float | None:
    """Fraction of expected figures matched in answer within 1% relative tolerance."""
    if not expected_figures:
        return None
    found = _normalize_number_tokens(answer)
    if not found:
        return 0.0
    hits = 0
    for ef in expected_figures:
        target = float(ef["value"])
        if target == 0:
            if any(abs(v) < 1e-6 for v in found):
                hits += 1
            continue
        if any(abs(v - target) / abs(target) <= tolerance for v in found):
            hits += 1
    return round(hits / len(expected_figures), 4)


def compute_recall_at_5(citations: list[dict[str, Any]], expected_accessions: list[str]) -> float | None:
    """Whether expected SEC filing accession number(s) appear in the top 5 citations."""
    if not expected_accessions:
        return None
    top_accs = {str(c.get("accession_number", "")).strip() for c in citations[:5] if c.get("accession_number")}
    expected_set = {a.strip() for a in expected_accessions if a.strip()}
    if not expected_set:
        return None
    hits = len(top_accs & expected_set)
    return round(hits / len(expected_set), 4)


def compute_mrr(citations: list[dict[str, Any]], expected_accessions: list[str]) -> float | None:
    """Mean Reciprocal Rank of the first expected accession number in citations."""
    if not expected_accessions:
        return None
    expected_set = {a.strip() for a in expected_accessions if a.strip()}
    if not expected_set:
        return None
    for rank, c in enumerate(citations, start=1):
        if str(c.get("accession_number", "")).strip() in expected_set:
            return round(1.0 / rank, 4)
    return 0.0


def compute_citation_accuracy(answer: str, citations: list[dict[str, Any]], expected_urls: list[str]) -> float | None:
    """Fraction of expected SEC URLs (or valid citation URLs) cited in the answer."""
    if not expected_urls:
        return None
    low_ans = answer.lower()
    url_hits = sum(1 for u in expected_urls if u.lower() in low_ans)
    if url_hits > 0:
        return round(url_hits / len(expected_urls), 4)
    # Also accept if citation objects include the URLs and the answer references valid [n] tags.
    cited_ids = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    cited_urls = {
        str(c.get("source_url", "")).lower()
        for c in citations
        if int(c.get("id", -1)) in cited_ids
    }
    matched = sum(1 for u in expected_urls if u.lower() in cited_urls)
    return round(matched / len(expected_urls), 4)


def is_refusal_answer(answer: str, verification: dict[str, Any] | None = None) -> bool:
    """Detect whether an answer refused to fabricate a response."""
    if verification and verification.get("refused"):
        return True
    low = (answer or "").lower()
    return any(p in low for p in _REFUSAL_PHRASES)


def score_question_result(
    *,
    is_unanswerable: bool,
    answer: str,
    citations: list[dict[str, Any]],
    verification: dict[str, Any] | None,
    expected_figures: list[dict[str, Any]],
    source_citations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-question evaluation metrics deterministically."""
    expected_accs = [str(s.get("accession_number", "")) for s in source_citations if s.get("accession_number")]
    expected_urls = [str(s.get("source_url", "")) for s in source_citations if s.get("source_url")]
    refused = is_refusal_answer(answer, verification)

    if is_unanswerable:
        is_correct = refused
        checker_fp = False
        return {
            "is_correct": is_correct,
            "numeric_precision": None,
            "recall_at_5": None,
            "mrr": None,
            "faithfulness_score": (
                float(verification["faithfulness_score"]) if verification and verification.get("faithfulness_score") is not None else None
            ),
            "citation_accuracy": None,
            "refused": refused,
            "checker_false_positive": checker_fp,
        }

    num_prec = compute_numeric_precision(answer, expected_figures)
    rec5 = compute_recall_at_5(citations, expected_accs)
    mrr = compute_mrr(citations, expected_accs)
    cit_acc = compute_citation_accuracy(answer, citations, expected_urls)
    faith = (
        float(verification["faithfulness_score"])
        if verification and verification.get("faithfulness_score") is not None
        else None
    )

    if num_prec is not None:
        is_correct = (not refused) and num_prec >= 0.99
    else:
        is_correct = (not refused) and bool(cit_acc and cit_acc >= 0.5)

    # Checker false positive: grounding checker refused a factually correct answer.
    checker_fp = bool(
        verification
        and verification.get("refused")
        and num_prec is not None
        and num_prec >= 0.99
    )

    return {
        "is_correct": is_correct,
        "numeric_precision": num_prec,
        "recall_at_5": rec5,
        "mrr": mrr,
        "faithfulness_score": faith,
        "citation_accuracy": cit_acc,
        "refused": refused,
        "checker_false_positive": checker_fp,
    }


def aggregate_metrics(rows: list[dict[str, Any]], *, config: EvalConfig) -> dict[str, Any]:
    """Aggregate per-question metrics into the summary JSON stored on ``eval_runs.metrics_json``."""
    def _mean(key: str, subset: list[dict[str, Any]] | None = None) -> float | None:
        src = rows if subset is None else subset
        vals = [float(r[key]) for r in src if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    ans_rows = [r for r in rows if not r.get("is_unanswerable")]
    unans_rows = [r for r in rows if r.get("is_unanswerable")]
    completed = [r for r in rows if not r.get("error_message")]
    cached_count = sum(1 for r in rows if r.get("cached"))

    acc_vals = [1.0 if r["is_correct"] else 0.0 for r in ans_rows if r.get("is_correct") is not None]
    ref_vals = [1.0 if r["refused"] else 0.0 for r in unans_rows if r.get("error_message") is None]
    fp_vals = [1.0 if r["checker_false_positive"] else 0.0 for r in ans_rows if r.get("checker_false_positive") is not None]

    # Average per-step timings across completed rows
    step_totals: dict[str, list[float]] = {}
    for r in completed:
        st = r.get("step_timings_json") or {}
        for k, v in st.items():
            if k.endswith("_ms") and isinstance(v, (int, float)):
                step_totals.setdefault(k, []).append(float(v))
    avg_steps = {k: round(sum(vs) / len(vs), 1) for k, vs in sorted(step_totals.items())}

    models_seen = sorted(
        {
            str(r["step_timings_json"]["answer_model"])
            for r in rows
            if isinstance(r.get("step_timings_json"), dict) and r["step_timings_json"].get("answer_model")
        }
    )
    judge_models_seen = sorted(
        {
            str(r["step_timings_json"]["judge_model"])
            for r in rows
            if isinstance(r.get("step_timings_json"), dict) and r["step_timings_json"].get("judge_model")
        }
    )

    return {
        "config_name": config.config_name,
        "answer_model": config.answer_model,
        "judge_model": config.judge_model if config.run_llm_judge else None,
        "answer_models_recorded": models_seen,
        "judge_models_recorded": judge_models_seen,
        "total_questions": len(rows),
        "completed": len(completed),
        "errors": len(rows) - len(completed),
        "cached_hits": cached_count,
        "accuracy": round(sum(acc_vals) / len(acc_vals), 4) if acc_vals else None,
        "numeric_precision": _mean("numeric_precision", ans_rows),
        "recall_at_5": _mean("recall_at_5", ans_rows),
        "mrr": _mean("mrr", ans_rows),
        "faithfulness": _mean("faithfulness_score", ans_rows),
        "citation_accuracy": _mean("citation_accuracy", ans_rows),
        "refusal_accuracy": round(sum(ref_vals) / len(ref_vals), 4) if ref_vals else None,
        "checker_false_positive_rate": round(sum(fp_vals) / len(fp_vals), 4) if fp_vals else None,
        "avg_latency_per_step_ms": avg_steps,
    }


async def sync_questions_from_json(db: AsyncSession, json_path: Path) -> int:
    """Upsert benchmark questions from JSON into ``eval_questions`` without overwriting verification."""
    payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
    items = payload.get("questions", []) if isinstance(payload, dict) else payload
    count = 0
    for item in items:
        key = str(item["question_key"])
        existing = (
            await db.execute(select(EvalQuestion).where(EvalQuestion.question_key == key))
        ).scalar_one_or_none()
        if existing is None:
            db.add(
                EvalQuestion(
                    question_key=key,
                    category=str(item["category"]),
                    question=str(item["question"]),
                    tickers=list(item.get("tickers") or []),
                    expected_answer=str(item["expected_answer"]),
                    expected_figures=list(item.get("expected_figures") or []),
                    source_citations=list(item.get("source_citations") or []),
                    is_unanswerable=bool(item.get("is_unanswerable", False)),
                    is_verified=bool(item.get("is_verified", False)),
                    verified_by=item.get("verified_by"),
                    notes=item.get("notes"),
                )
            )
        else:
            existing.category = str(item["category"])
            existing.question = str(item["question"])
            existing.tickers = list(item.get("tickers") or [])
            existing.expected_answer = str(item["expected_answer"])
            existing.expected_figures = list(item.get("expected_figures") or [])
            existing.source_citations = list(item.get("source_citations") or [])
            existing.is_unanswerable = bool(item.get("is_unanswerable", False))
            existing.notes = item.get("notes")
            # Preserve human verification once set unless JSON explicitly marks verified.
            if item.get("is_verified") is True:
                existing.is_verified = True
                existing.verified_by = item.get("verified_by") or existing.verified_by
        count += 1
    await db.commit()
    return count


@dataclass
class RunSummary:
    run_id: str
    status: str
    skipped_already_done: int
    cache_hits: int
    live_calls: int
    errors: int
    attempts_by_model: dict[str, int] = field(default_factory=dict)
    paused_on_quota: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


async def run_evaluation(
    db: AsyncSession,
    config: EvalConfig,
    *,
    run_id: uuid.UUID | None = None,
    qa_runner: Any | None = None,
    max_questions: int | None = None,
) -> RunSummary:
    """Execute or resume a benchmark run with strict fixed models and disk caching."""
    questions = (
        await db.execute(select(EvalQuestion).order_by(EvalQuestion.question_key))
    ).scalars().all()
    if not questions:
        raise RuntimeError("No questions found in eval_questions. Run --sync-questions first.")

    if not config.allow_unverified:
        unverified = [q.question_key for q in questions if not q.is_verified]
        if unverified:
            raise RuntimeError(
                f"Refusing to run benchmark: {len(unverified)} question(s) are not yet verified "
                f"(first: {unverified[:5]}). Verify expected answers first before running."
            )

    if max_questions is not None:
        questions = questions[:max_questions]

    cache = EvalCache(config.cache_path)

    if run_id is not None:
        eval_run = (await db.execute(select(EvalRun).where(EvalRun.id == run_id))).scalar_one_or_none()
        if eval_run is None:
            raise RuntimeError(f"EvalRun {run_id} not found.")
        if eval_run.model_name and eval_run.model_name != config.answer_model:
            raise RuntimeError(
                f"Cannot resume run {run_id}: recorded model_name={eval_run.model_name} "
                f"!= requested answer_model={config.answer_model}."
            )
    else:
        eval_run = EvalRun(
            config_name=config.config_name,
            model_name=config.answer_model,
            embedding_model=settings.EMBEDDING_MODEL,
            index_version=config.index_version,
            faithfulness_threshold=Decimal(str(config.faithfulness_threshold)),
            status="running",
            metrics_json={
                "answer_model": config.answer_model,
                "judge_model": config.judge_model if config.run_llm_judge else None,
            },
        )
        db.add(eval_run)
        await db.commit()
        await db.refresh(eval_run)

    # Load already completed results for this run so resuming skips them immediately.
    existing_rows = (
        await db.execute(select(EvalResult).where(EvalResult.run_id == eval_run.id))
    ).scalars().all()
    existing_by_qid = {r.question_id: r for r in existing_rows}

    limiter = AttemptRateLimiter(
        rpm=config.max_requests_per_minute,
        max_attempts_per_model=config.max_attempts_per_model,
    )

    if qa_runner is None:
        from app.services.finance.qa import FinanceQAService

        service = FinanceQAService(
            db,
            use_reranker=config.use_reranker,
            synthesize=True,
            run_verification=config.run_verification,
            run_llm_judge=config.run_llm_judge,
            fixed_model=config.answer_model,
            judge_model=config.judge_model,
            allow_fallback=False,  # STRICT: never silently switch models mid-run!
            before_attempt=limiter.acquire,
        )
        qa_runner = service.answer_question

    custom_runner = qa_runner is not None and not getattr(qa_runner, "__self__", None)
    skipped = 0
    cache_hits = 0
    live_calls = 0
    error_count = 0
    paused_on_quota = False
    collected: list[dict[str, Any]] = []

    for q in questions:
        prev = existing_by_qid.get(q.id)
        if prev is not None and prev.error_message is None and prev.answer is not None:
            skipped += 1
            collected.append(
                {
                    "question_key": q.question_key,
                    "is_unanswerable": q.is_unanswerable,
                    "is_correct": prev.is_correct,
                    "numeric_precision": float(prev.numeric_precision) if prev.numeric_precision is not None else None,
                    "recall_at_5": float(prev.recall_at_5) if prev.recall_at_5 is not None else None,
                    "mrr": float(prev.mrr) if prev.mrr is not None else None,
                    "faithfulness_score": float(prev.faithfulness_score) if prev.faithfulness_score is not None else None,
                    "citation_accuracy": float(prev.citation_accuracy) if prev.citation_accuracy is not None else None,
                    "refused": prev.refused,
                    "checker_false_positive": prev.checker_false_positive,
                    "step_timings_json": prev.step_timings_json or {},
                    "error_message": None,
                    "cached": bool((prev.step_timings_json or {}).get("cached")),
                }
            )
            continue

        ck = make_cache_key(
            config_name=config.config_name,
            question_key=q.question_key,
            answer_model=config.answer_model,
            judge_model=config.judge_model if config.run_llm_judge else "none",
            index_version=config.index_version,
        )
        cached_payload = cache.get(ck)
        used_cache = False

        if cached_payload is not None and not cached_payload.get("error_message"):
            resp = cached_payload["response"]
            used_cache = True
            cache_hits += 1
        else:
            if custom_runner:
                # Account for custom/test runners that don't invoke limiter inside _synthesize_with_gemini.
                limiter.acquire(config.answer_model, 0)
            live_calls += 1
            try:
                resp = await qa_runner(
                    q.question,
                    tickers=q.tickers or None,
                    prose_top_k=config.prose_top_k,
                    table_top_k=config.table_top_k,
                )
            except Exception as exc:
                resp = {
                    "answer": None,
                    "citations": [],
                    "verification": None,
                    "llm_error": f"{type(exc).__name__}: {exc}",
                    "model": config.answer_model,
                    "latency_ms": 0,
                    "timings_ms": {},
                }
            if not resp.get("llm_error"):
                cache.set(
                    ck,
                    {
                        "cache_key": ck,
                        "config_name": config.config_name,
                        "question_key": q.question_key,
                        "answer_model": resp.get("model") or config.answer_model,
                        "judge_model": (
                            ((resp.get("verification") or {}).get("llm_judge") or {}).get("model")
                            if config.run_llm_judge
                            else None
                        ),
                        "index_version": config.index_version,
                        "cached_at": datetime.now(UTC).isoformat(),
                        "error_message": None,
                        "response": resp,
                    },
                )

        answer = resp.get("answer")
        citations = list(resp.get("citations") or [])
        verification = resp.get("verification")
        err_msg = resp.get("llm_error")
        recorded_ans_model = str(resp.get("model") or config.answer_model)
        recorded_jdg_model = (
            ((verification or {}).get("llm_judge") or {}).get("model")
            if config.run_llm_judge
            else None
        )

        # Enforce zero silent switching even from custom runners/cached entries
        if not err_msg and recorded_ans_model != config.answer_model:
            err_msg = (
                f"Model mismatch guard: expected {config.answer_model}, got {recorded_ans_model}."
            )

        if err_msg:
            error_count += 1

        scored = score_question_result(
            is_unanswerable=q.is_unanswerable,
            answer=answer or "",
            citations=citations,
            verification=verification,
            expected_figures=list(q.expected_figures or []),
            source_citations=list(q.source_citations or []),
        )
        timings = dict(resp.get("timings_ms") or {})
        timings["answer_model"] = recorded_ans_model
        timings["judge_model"] = recorded_jdg_model
        timings["cached"] = used_cache

        def _dec(v: float | None) -> Decimal | None:
            return Decimal(str(round(v, 4))) if v is not None else None

        if prev is None:
            prev = EvalResult(run_id=eval_run.id, question_id=q.id)
            db.add(prev)

        prev.answer = answer
        prev.retrieved_chunk_ids = [c.get("chunk_key") for c in citations if c.get("chunk_key")]
        prev.citations = citations
        prev.is_correct = None if err_msg else scored["is_correct"]
        prev.numeric_precision = None if err_msg else _dec(scored["numeric_precision"])
        prev.recall_at_5 = _dec(scored["recall_at_5"])
        prev.mrr = _dec(scored["mrr"])
        prev.faithfulness_score = _dec(scored["faithfulness_score"])
        prev.citation_accuracy = None if err_msg else _dec(scored["citation_accuracy"])
        prev.refused = scored["refused"]
        prev.checker_false_positive = None if err_msg else scored["checker_false_positive"]
        prev.latency_ms = round(float(resp.get("latency_ms") or 0))
        prev.step_timings_json = timings
        prev.error_message = err_msg
        await db.commit()

        collected.append(
            {
                "question_key": q.question_key,
                "is_unanswerable": q.is_unanswerable,
                "is_correct": prev.is_correct,
                "numeric_precision": scored["numeric_precision"] if not err_msg else None,
                "recall_at_5": scored["recall_at_5"],
                "mrr": scored["mrr"],
                "faithfulness_score": scored["faithfulness_score"],
                "citation_accuracy": scored["citation_accuracy"] if not err_msg else None,
                "refused": scored["refused"],
                "checker_false_positive": scored["checker_false_positive"] if not err_msg else None,
                "step_timings_json": timings,
                "error_message": err_msg,
                "cached": used_cache,
            }
        )

        # Stop immediately on quota exhaustion so remaining questions stay clean for resume.
        if _is_quota_error(err_msg):
            paused_on_quota = True
            logger.warning(
                "Quota limit hit on %s (%s); pausing run %s for later resume.",
                q.question_key,
                err_msg,
                eval_run.id,
            )
            break

    metrics = aggregate_metrics(collected, config=config)
    metrics["attempts_by_model"] = dict(limiter.attempts_by_model)
    metrics["total_http_attempts"] = limiter.total_attempts
    metrics["paused_on_quota"] = paused_on_quota
    eval_run.metrics_json = metrics
    if paused_on_quota:
        eval_run.status = "paused_quota"
    elif error_count > 0:
        eval_run.status = "partial"
    else:
        eval_run.status = "completed"
        eval_run.completed_at = datetime.now(UTC)
    await db.commit()

    return RunSummary(
        run_id=str(eval_run.id),
        status=eval_run.status,
        skipped_already_done=skipped,
        cache_hits=cache_hits,
        live_calls=live_calls,
        errors=error_count,
        attempts_by_model=dict(limiter.attempts_by_model),
        paused_on_quota=paused_on_quota,
        metrics=metrics,
    )
