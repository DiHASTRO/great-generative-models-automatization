"""Три инструмента ДЗ №3 с Pydantic-валидацией аргументов."""
from pathlib import Path
from statistics import fmean
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.tools.db import connect_readonly

# ---------- get_aspect_stats ----------

class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AspectStatsArgs(ToolArgs):
    aspect: str = Field(min_length=2, max_length=50)
    days: int = Field(default=30, ge=1, le=365)

    @field_validator("aspect")
    @classmethod
    def aspect_allowed(cls, v: str) -> str:
        allowed = {"доставка", "качество", "цена", "поддержка", "упаковка", "батарея"}
        v = v.lower().strip()
        if v not in allowed:
            raise ValueError(f"aspect должен быть одним из: {sorted(allowed)}")
        return v


def get_aspect_stats(args: AspectStatsArgs) -> dict:
    """Статистика по аспекту за период: частота, средняя тональность, распределение."""
    conn = connect_readonly()
    try:
        rows = conn.execute(
            "SELECT a.sentiment, a.confidence, a.review_id, r.created_at "
            "FROM aspects a JOIN reviews r ON r.id = a.review_id "
            "WHERE a.name = ? AND r.created_at >= date('2026-12-31', ?) ",
            (args.aspect, f"-{args.days} days"),
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return {"aspect": args.aspect, "mentions": 0, "distribution": {}, "avg_confidence": 0.0}

    dist: dict[str, int] = {}
    for r in rows:
        dist[r["sentiment"]] = dist.get(r["sentiment"], 0) + 1
    avg_conf = fmean(r["confidence"] for r in rows)
    return {
        "aspect": args.aspect,
        "mentions": len(rows),
        "distribution": dist,
        "avg_confidence": round(avg_conf, 3),
    }


# ---------- search_reviews ----------

class SearchReviewsArgs(ToolArgs):
    query: str = Field(min_length=1, max_length=100)
    tone: Optional[Literal["positive", "negative", "neutral"]] = None
    limit: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_safe(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query не может быть пустым")
        return v


def search_reviews(args: SearchReviewsArgs) -> dict:
    """Поиск отзывов по подстроке в тексте. Параметризованный SQL, read-only."""
    conn = connect_readonly()
    try:
        sql = "SELECT id, text, overall_tone, created_at FROM reviews WHERE text_lower LIKE ?"
        params: list = [f"%{args.query.lower()}%"]
        if args.tone:
            sql += " AND overall_tone = ?"
            params.append(args.tone)
        sql += " ORDER BY id LIMIT ?"
        params.append(args.limit)
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    return {
        "query": args.query,
        "count": len(rows),
        "results": [
            {"id": r["id"], "text": r["text"][:200], "tone": r["overall_tone"], "created_at": r["created_at"]}
            for r in rows
        ],
    }


# ---------- create_support_ticket ----------

class CreateTicketArgs(ToolArgs):
    review_text: str = Field(min_length=5, max_length=2000)
    priority: Literal["low", "medium", "high"] = "medium"
    reason: str = Field(default="auto", max_length=200)


def create_support_ticket(args: CreateTicketArgs, *, path: Path | None = None) -> dict:
    """Создаёт тикет в data/tickets.json. Запись разрешена только в выделенный файл."""
    from datetime import datetime, timezone
    import json

    path = path or Path(__file__).resolve().parent.parent.parent / "data" / "tickets.json"
    tickets = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    ticket = {
        "id": len(tickets) + 1,
        "review_text": args.review_text,
        "priority": args.priority,
        "reason": args.reason,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(ticket)
    path.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ticket_id": ticket["id"], "priority": ticket["priority"], "status": "created"}
