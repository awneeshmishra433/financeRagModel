"""CLI entrypoint for Phase 8 resumable evaluation (DO NOT run until questions are verified)."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from app.db.session import async_session_maker
from app.services.finance.evaluation import (
    DEFAULT_EVAL_ANSWER_MODEL,
    DEFAULT_EVAL_JUDGE_MODEL,
    MAX_EVAL_RPM,
    VALID_CONFIGS,
    EvalConfig,
    estimate_gemini_budget,
    run_evaluation,
    sync_questions_from_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 SEC RAG evaluation harness")
    p.add_argument(
        "--questions-file",
        type=Path,
        default=Path("data/eval_questions_draft.json"),
        help="Path to benchmark questions JSON file.",
    )
    p.add_argument("--estimate", action="store_true", help="Print Gemini call budget estimate and exit.")
    p.add_argument("--sync-questions", action="store_true", help="Upsert questions JSON into eval_questions.")
    p.add_argument("--run", action="store_true", help="Execute or resume an evaluation run.")
    p.add_argument("--config", choices=VALID_CONFIGS, default="hybrid_grounding")
    p.add_argument("--answer-model", default=DEFAULT_EVAL_ANSWER_MODEL)
    p.add_argument("--judge-model", default=DEFAULT_EVAL_JUDGE_MODEL)
    p.add_argument("--rpm", type=int, default=MAX_EVAL_RPM, help="Max live requests per minute (capped at 10).")
    p.add_argument("--answer-rpd", type=int, default=500, help="Assumed free-tier daily cap for answer model.")
    p.add_argument("--judge-rpd", type=int, default=500, help="Assumed free-tier daily cap for judge model.")
    p.add_argument("--run-id", type=str, default=None, help="Existing EvalRun UUID to resume.")
    p.add_argument("--cache-file", type=Path, default=Path("data/finance/eval_cache.json"))
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Override verification gate (for smoke testing only).",
    )
    return p.parse_args()


async def _main() -> None:
    args = parse_args()

    if args.estimate:
        n_ans, n_unans = 50, 8
        if args.questions_file.exists():
            data = json.loads(args.questions_file.read_text(encoding="utf-8-sig"))
            qs = data.get("questions", []) if isinstance(data, dict) else data
            n_unans = sum(1 for q in qs if q.get("is_unanswerable"))
            n_ans = len(qs) - n_unans
        est = estimate_gemini_budget(
            num_answerable=n_ans,
            num_unanswerable=n_unans,
            answer_model=args.answer_model,
            judge_model=args.judge_model,
            rpm=args.rpm,
            answer_model_rpd=args.answer_rpd,
            judge_model_rpd=args.judge_rpd,
        )
        print(json.dumps(est, indent=2))
        return

    async with async_session_maker() as db:
        if args.sync_questions:
            n = await sync_questions_from_json(db, args.questions_file)
            print(f"Synced {n} questions from {args.questions_file} into eval_questions.")

        if args.run:
            cfg = EvalConfig(
                config_name=args.config,
                answer_model=args.answer_model,
                judge_model=args.judge_model,
                cache_path=args.cache_file,
                max_requests_per_minute=args.rpm,
                allow_unverified=args.allow_unverified,
            )
            rid = uuid.UUID(args.run_id) if args.run_id else None
            summary = await run_evaluation(
                db,
                cfg,
                run_id=rid,
                max_questions=args.max_questions,
            )
            print(json.dumps(summary.__dict__, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
