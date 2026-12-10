"""SQLite storage. Only masked text is ever written here."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    product     TEXT    NOT NULL,
    rating      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    text_masked TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    # check_same_thread=False: FastAPI may run a request on a different thread
    # than the one that opened the connection. Fine for a single-user demo.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def insert_reviews(conn: sqlite3.Connection, rows: list[tuple[str, int, str]]) -> list[int]:
    """Insert (product, rating, text_masked) rows and return their new ids."""
    ids = []
    with conn:  # one transaction for the whole batch
        for product, rating, text_masked in rows:
            cur = conn.execute(
                "INSERT INTO reviews (product, rating, text_masked) VALUES (?, ?, ?)",
                (product, rating, text_masked),
            )
            ids.append(cur.lastrowid)
    return ids


def list_products(conn: sqlite3.Connection) -> list[str]:
    return [r["product"] for r in conn.execute("SELECT DISTINCT product FROM reviews ORDER BY product")]


def get_reviews(conn: sqlite3.Connection, product: str | None = None, limit: int = 50) -> list[dict]:
    sql = "SELECT id, product, rating, text_masked FROM reviews"
    params: list = []
    if product:
        sql += " WHERE product = ?"
        params.append(product)
    sql += " ORDER BY id LIMIT ?"
    params.append(limit)
    return [dict(r) for r in conn.execute(sql, params)]


def review_stats(
    conn: sqlite3.Connection,
    product: str | None = None,
    keyword: str | None = None,
    min_rating: int | None = None,
    max_rating: int | None = None,
) -> dict:
    """Exact counts the model can't reliably compute by reading: total, average, per-star counts.

    Filters are optional and combine with AND. Values always go in as
    parameters (?), never pasted into the SQL string, so model-supplied input
    can't inject SQL.
    """
    where, params = [], []
    if product:
        where.append("product = ?")
        params.append(product)
    if keyword:
        where.append("text_masked LIKE ?")
        params.append(f"%{keyword}%")
    if min_rating is not None:
        where.append("rating >= ?")
        params.append(min_rating)
    if max_rating is not None:
        where.append("rating <= ?")
        params.append(max_rating)
    clause = f" WHERE {' AND '.join(where)}" if where else ""

    row = conn.execute(
        f"SELECT COUNT(*) AS total, ROUND(AVG(rating), 2) AS avg FROM reviews{clause}", params
    ).fetchone()
    by_star = {str(s): 0 for s in range(1, 6)}
    for r in conn.execute(
        f"SELECT rating, COUNT(*) AS n FROM reviews{clause} GROUP BY rating", params
    ):
        by_star[str(r["rating"])] = r["n"]

    return {
        "filters": {"product": product, "keyword": keyword, "min_rating": min_rating, "max_rating": max_rating},
        "total_reviews": row["total"],
        "average_rating": row["avg"],
        "count_by_star": by_star,
    }
