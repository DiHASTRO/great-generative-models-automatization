"""Детерминированная генерация data/reviews.db.

Запуск: python -m scripts.seed_db
"""
import json
import random
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "reviews.db"
CASES_PATH = ROOT / "data" / "test_cases.json"

ASPECTS = ["доставка", "качество", "цена", "поддержка", "упаковка", "батарея"]
SENTIMENTS = ["positive", "negative", "neutral"]

DDL = """
CREATE TABLE reviews (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    text_lower TEXT NOT NULL,
    created_at TEXT NOT NULL,
    overall_tone TEXT NOT NULL,
    contains_complaint INTEGER NOT NULL
);
CREATE TABLE aspects (
    id INTEGER PRIMARY KEY,
    review_id INTEGER NOT NULL REFERENCES reviews(id),
    name TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence REAL NOT NULL,
    quote TEXT NOT NULL
);
CREATE INDEX idx_aspects_name ON aspects(name);
CREATE INDEX idx_reviews_created_at ON reviews(created_at);
CREATE INDEX idx_reviews_text_lower ON reviews(text_lower);
"""


def _expand(base_cases: list[dict], target: int = 50) -> list[dict]:
    rng = random.Random(42)
    out = list(base_cases)
    i = 0
    while len(out) < target:
        src = base_cases[i % len(base_cases)]
        out.append({
            "id": len(out) + 1,
            "text": f"{src['text']} (вар. {len(out) + 1})",
            "expected_sentiment": src.get("expected_sentiment", "neutral"),
            "expected_aspects": src.get("expected_aspects", []),
        })
        i += 1
    return out[:target]


def main() -> None:
    rng = random.Random(42)
    base = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    rows = _expand(base, target=50)

    if DB_PATH.exists():
        DB_PATH.unlink()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.executescript(DDL)

    for i, row in enumerate(rows):
        rid = i + 1
        tone = row.get("expected_sentiment", "neutral")
        if tone == "mixed":
            tone = rng.choice(["positive", "negative"])
        complaint = tone == "negative"
        created_at = f"2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}T12:00:00"

        conn.execute(
            "INSERT INTO reviews(id, text, text_lower, created_at, overall_tone, contains_complaint) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (rid, row["text"], row["text"].lower(), created_at, tone, int(complaint)),
        )

        aspects = row.get("expected_aspects") or []
        if not aspects:
            aspects = [rng.choice(ASPECTS)]
        for name in aspects:
            sentiment = tone if rng.random() > 0.2 else rng.choice(SENTIMENTS)
            conn.execute(
                "INSERT INTO aspects(review_id, name, sentiment, confidence, quote) "
                "VALUES (?, ?, ?, ?, ?)",
                (rid, name.lower(), sentiment, round(rng.uniform(0.6, 0.99), 2), row["text"][:80]),
            )

    conn.commit()
    conn.close()
    print(f"OK: {DB_PATH} ({len(rows)} отзывов)")


if __name__ == "__main__":
    main()
