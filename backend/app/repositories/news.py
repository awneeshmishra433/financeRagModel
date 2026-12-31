"""Repository for public RSS news items (kept strictly separate from SEC filings)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.news import NewsItem


class NewsItemRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def upsert_many(self, items: Sequence[dict[str, Any]]) -> int:
        if not items:
            return 0
        dedup: dict[str, dict[str, Any]] = {item["url"]: item for item in items if item.get("url")}
        payload = [
            {
                "id": uuid.uuid4(),
                "company_id": it.get("company_id"),
                "source": str(it["source"])[:120],
                "title": str(it["title"]),
                "url": str(it["url"]),
                "summary": it.get("summary"),
                "published_at": it["published_at"],
                "content_hash": it.get("content_hash"),
            }
            for it in dedup.values()
        ]
        stmt = pg_insert(NewsItem).values(payload)
        upsert = stmt.on_conflict_do_update(
            index_elements=["url"],
            set_={
                "company_id": stmt.excluded.company_id,
                "source": stmt.excluded.source,
                "title": stmt.excluded.title,
                "summary": stmt.excluded.summary,
                "published_at": stmt.excluded.published_at,
                "content_hash": stmt.excluded.content_hash,
            },
        )
        await self.db.execute(upsert)
        await self.db.flush()
        return len(payload)

    async def count_all(self) -> int:
        result = await self.db.execute(select(func.count()).select_from(NewsItem))
        return int(result.scalar_one())

    async def list_recent(self, limit: int = 25) -> list[NewsItem]:
        result = await self.db.execute(
            select(NewsItem).order_by(NewsItem.published_at.desc()).limit(limit)
        )
        return list(result.scalars().all())
