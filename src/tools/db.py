"""Read-only подключение к SQLite с историческими отзывами."""
from pathlib import Path

import sqlite3

ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT / "data" / "reviews.db"


def connect_readonly() -> sqlite3.Connection:
    """Открывает БД в режиме read-only. Любая запись — OperationalError."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"{DB_PATH} не найден. Запустите: python -m scripts.seed_db"
        )
    uri = f"file:{DB_PATH}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn
