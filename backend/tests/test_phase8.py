"""Phase 8 unit tests: fixed-model guard, cache, resumability, metrics, and draft question bank."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.services.finance.evaluation import (
    DEFAULT_EVAL_ANSWER_MODEL,
    DEFAULT_EVAL_JUDGE_MODEL,
    EvalCache,
    EvalConfig,
    aggregate_metrics,
    compute_citation_accuracy,
    compute_mrr,
    compute_numeric_precision,
    compute_recall_at_5,
    estimate_gemini_budget,
    make_cache_key,
    score_question_result,
)
from app.services.finance.qa import _synthesize_with_gemini
from app.services.finance.verification import judge_faithfulness_with_model

DRAFT_JSON = Path(__file__).resolve().parents[1] / "data" / "eval_questions_draft.json"


def test_draft_question_bank_counts_and_provenance() -> None:
    assert DRAFT_JSON.exists(), "Draft eval questions JSON must exist for user review."
    data = json.loads(DRAFT_JSON.read_text(encoding="utf-8-sig"))
    qs = data["questions"]

    counts: dict[str, int] = {}
    for q in qs:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
        assert q["is_verified"] is False, f"{q['question_key']} must start unverified"
        if not q["is_unanswerable"]:
            assert q["source_citations"], f"{q['question_key']} missing source_citations"
            for cit in q["source_citations"]:
                assert cit["accession_number"]
                assert cit["source_url"].startswith("https://www.sec.gov/")
        else:
            assert q["source_citations"] == []

    assert counts["lookup"] == 15
    assert counts["trend"] == 15
    assert counts["comparison"] == 10
    assert counts["risk"] == 5
    assert counts["temporal"] == 5
    assert counts["unanswerable"] >= 5
    assert sum(counts[k] for k in ("lookup", "trend", "comparison", "risk", "temporal")) == 50


def test_budget_estimate_matches_phase8_plan() -> None:
    est = estimate_gemini_budget(
        num_answerable=50,
        num_unanswerable=8,
        answer_model=DEFAULT_EVAL_ANSWER_MODEL,
        judge_model=DEFAULT_EVAL_JUDGE_MODEL,
        rpm=5,
        answer_model_rpd=20,
        judge_model_rpd=500,
    )
    assert est["total_questions"] == 58
    assert est["worst_case_answer_calls"] == 174
    assert est["worst_case_judge_calls"] == 58
    assert est["worst_case_total_calls"] == 232
    assert est["same_model_pool"] is False
    assert est["estimated_days_at_free_rpd"] == 9


def test_fixed_model_synthesize_never_switches_to_fallback() -> None:
    models_called: list[str] = []

    class FakeClient:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            self.models = self

        def generate_content(self, *, model: str, contents: str):
            models_called.append(model)
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    with patch("app.services.finance.qa.time.sleep", return_value=None):
        ans, err, model_used = _synthesize_with_gemini(
            "What was AAPL revenue?",
            "Revenue: $81.797B",
            [],
            client_factory=lambda m: FakeClient(m),
            fixed_model="gemini-2.5-flash",
            allow_fallback=False,
        )

    assert ans == ""
    assert err is not None
    assert "429" in err
    assert model_used == "gemini-2.5-flash"
    # Strictly stayed on gemini-2.5-flash (initial + 1 brief retry), zero fallback!
    assert models_called == ["gemini-2.5-flash", "gemini-2.5-flash"]


def test_fixed_model_judge_never_switches_to_fallback() -> None:
    models_called: list[str] = []

    class FakeModels:
        def generate_content(self, *, model: str, contents: str):
            models_called.append(model)
            raise RuntimeError("503 UNAVAILABLE")

    fake_client = SimpleNamespace(models=FakeModels())

    with (
        patch.object(settings, "GOOGLE_API_KEY", "dummy-key-for-test"),
        patch("app.services.finance.verification.genai.Client", return_value=fake_client),
    ):
        score, unsupported, err, model_used = judge_faithfulness_with_model(
            "q",
            "a",
            "ev",
            fixed_model="gemini-2.5-flash-lite",
            allow_fallback=False,
        )

    assert score is None
    assert unsupported == []
    assert err is not None
    assert model_used == "gemini-2.5-flash-lite"
    assert models_called == ["gemini-2.5-flash-lite"]


def test_eval_cache_roundtrip_and_key_isolation(tmp_path: Path) -> None:
    cache_file = tmp_path / "eval_cache.json"
    cache = EvalCache(cache_file)

    k1 = make_cache_key(
        config_name="hybrid_grounding",
        question_key="L01",
        answer_model="gemini-2.5-flash",
        judge_model="gemini-2.5-flash-lite",
        index_version="v1",
    )
    k2 = make_cache_key(
        config_name="hybrid_grounding",
        question_key="L01",
        answer_model="gemini-3.5-flash",
        judge_model="gemini-2.5-flash-lite",
        index_version="v1",
    )
    assert k1 != k2

    cache.set(k1, {"answer_model": "gemini-2.5-flash", "response": {"answer": "ok"}})
    reloaded = EvalCache(cache_file)
    assert reloaded.get(k1)["answer_model"] == "gemini-2.5-flash"
    assert reloaded.get(k2) is None


def test_metric_helpers_and_aggregate() -> None:
    assert compute_numeric_precision("Revenue was $81.8B.", [{"value": 81797000000}]) == 1.0
    assert compute_numeric_precision("Revenue was $90.0B.", [{"value": 81797000000}]) == 0.0

    citations = [
        {"id": 1, "accession_number": "0000000000-00-000001", "source_url": "https://www.sec.gov/a"},
        {"id": 2, "accession_number": "0000320193-23-000077", "source_url": "https://www.sec.gov/b"},
    ]
    assert compute_recall_at_5(citations, ["0000320193-23-000077"]) == 1.0
    assert compute_mrr(citations, ["0000320193-23-000077"]) == 0.5
    assert compute_citation_accuracy("See [2].", citations, ["https://www.sec.gov/b"]) == 1.0

    scored_unans = score_question_result(
        is_unanswerable=True,
        answer="Requested period not found in indexed filings.",
        citations=[],
        verification=None,
        expected_figures=[],
        source_citations=[],
    )
    assert scored_unans["refused"] is True
    assert scored_unans["is_correct"] is True

    cfg = EvalConfig(config_name="hybrid_grounding")
    agg = aggregate_metrics(
        [
            {
                "is_unanswerable": False,
                "is_correct": True,
                "numeric_precision": 1.0,
                "recall_at_5": 1.0,
                "mrr": 0.5,
                "faithfulness_score": 0.92,
                "citation_accuracy": 1.0,
                "refused": False,
                "checker_false_positive": False,
                "step_timings_json": {
                    "answer_model": "gemini-2.5-flash",
                    "judge_model": "gemini-2.5-flash-lite",
                    "retrieval_ms": 120.0,
                },
                "error_message": None,
                "cached": True,
            },
            {
                "is_unanswerable": True,
                "is_correct": True,
                "refused": True,
                "step_timings_json": {
                    "answer_model": "gemini-2.5-flash",
                    "judge_model": None,
                    "retrieval_ms": 30.0,
                },
                "error_message": None,
                "cached": False,
            },
        ],
        config=cfg,
    )
    assert agg["accuracy"] == 1.0
    assert agg["refusal_accuracy"] == 1.0
    assert agg["cached_hits"] == 1
    assert agg["answer_models_recorded"] == ["gemini-2.5-flash"]
    assert agg["judge_models_recorded"] == ["gemini-2.5-flash-lite"]
    assert agg["avg_latency_per_step_ms"]["retrieval_ms"] == 75.0


@pytest.mark.anyio
async def test_run_evaluation_refuses_unverified_and_resumes_with_cache(tmp_path: Path) -> None:
    """Verify: (1) unverified gate blocks run, (2) resumability skips DB hits & reuses cache."""
    from app.services.finance.evaluation import run_evaluation

    qid = uuid.uuid4()
    fake_q = SimpleNamespace(
        id=qid,
        question_key="L01",
        category="lookup",
        question="What was Apple's revenue in FY2023 Q3?",
        tickers=["AAPL"],
        expected_answer="$81.797B",
        expected_figures=[{"value": 81797000000}],
        source_citations=[
            {
                "accession_number": "0000320193-23-000077",
                "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm",
            }
        ],
        is_unanswerable=False,
        is_verified=False,
    )

    class FakeScalarResult:
        def __init__(self, items):
            self._items = items

        def all(self):
            return self._items

    class FakeResult:
        def __init__(self, items):
            self._items = items

        def scalars(self):
            return FakeScalarResult(self._items)

        def scalar_one_or_none(self):
            return self._items[0] if self._items else None

    class FakeDB:
        def __init__(self):
            self.calls = 0
            self.added = []

        async def execute(self, stmt):
            self.calls += 1
            if self.calls == 1:
                return FakeResult([fake_q])
            return FakeResult([])

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            self.added.append(obj)

        async def commit(self):
            pass

        async def refresh(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()

    # 1. Must refuse when is_verified=False and allow_unverified=False
    cfg_strict = EvalConfig(cache_path=tmp_path / "c.json", allow_unverified=False)
    with pytest.raises(RuntimeError, match="not yet verified"):
        await run_evaluation(FakeDB(), cfg_strict)

    # 2. Mark verified and run twice: 1st hits runner, 2nd hits disk cache (0 live calls!)
    fake_q.is_verified = True
    runner_calls = 0

    async def fake_runner(question, **kwargs):
        nonlocal runner_calls
        runner_calls += 1
        return {
            "answer": "Apple revenue was $81.797B [1].",
            "citations": [
                {
                    "id": 1,
                    "chunk_key": "xbrl:aapl",
                    "accession_number": "0000320193-23-000077",
                    "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm",
                }
            ],
            "verification": {
                "faithfulness_score": 0.98,
                "refused": False,
                "llm_judge": {"model": "gemini-2.5-flash-lite"},
            },
            "llm_error": None,
            "model": "gemini-2.5-flash",
            "latency_ms": 250,
            "timings_ms": {"retrieval_ms": 50.0},
        }

    cfg = EvalConfig(
        config_name="hybrid_grounding",
        answer_model="gemini-2.5-flash",
        judge_model="gemini-2.5-flash-lite",
        cache_path=tmp_path / "c.json",
        max_requests_per_minute=600,
    )
    s1 = await run_evaluation(FakeDB(), cfg, qa_runner=fake_runner)
    s2 = await run_evaluation(FakeDB(), cfg, qa_runner=fake_runner)

    assert s1.live_calls == 1
    assert s1.cache_hits == 0
    assert s2.live_calls == 0
    assert s2.cache_hits == 1
    assert runner_calls == 1
    assert s2.metrics["answer_models_recorded"] == ["gemini-2.5-flash"]
    assert s2.metrics["judge_models_recorded"] == ["gemini-2.5-flash-lite"]
