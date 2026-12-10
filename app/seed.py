"""Load data/sample_reviews.json into the database, masking it the same way the API does.

Run: python -m app.seed
"""

import json
import os
from pathlib import Path

from . import db
from .masking import mask_text

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_reviews.json"


def main() -> None:
    path = os.environ.get("REVIEWS_DB", "data/reviews.db")
    conn = db.connect(path)
    reviews = json.loads(SAMPLE.read_text())["reviews"]

    rows, totals = [], {"name": 0, "email": 0, "phone": 0}
    for r in reviews:
        known = [r["reviewer_name"]] if r.get("reviewer_name") else []
        m = mask_text(r["text"], known_names=known)
        rows.append((r["product"], r["rating"], m.text))
        for k, v in m.counts.items():
            totals[k] += v

    with conn:
        conn.execute("DELETE FROM reviews")  # start fresh so re-running doesn't duplicate
    db.insert_reviews(conn, rows)
    print(f"Loaded {len(rows)} reviews into {path}. Masked: {totals}")


if __name__ == "__main__":
    main()
