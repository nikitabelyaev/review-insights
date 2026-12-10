"""FastAPI app: ingest reviews (masked on the way in), query stats, and ask Claude for insights.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import os
import sqlite3
from contextlib import asynccontextmanager
from functools import lru_cache

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from . import db
from .insights import InsightsError, PIILeakError, get_insights
from .masking import mask_text

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.conn = db.connect(os.environ.get("REVIEWS_DB", "data/reviews.db"))
    yield
    app.state.conn.close()


app = FastAPI(
    title="Review Insights API",
    description="Masks personal data in product reviews, then uses Claude with a SQL-backed tool to summarise them.",
    lifespan=lifespan,
)


# --- dependencies (swapped out in tests) ------------------------------------

def get_conn(request: Request) -> sqlite3.Connection:
    return request.app.state.conn


@lru_cache
def get_claude() -> anthropic.Anthropic:
    # Reads ANTHROPIC_API_KEY from the environment. Created on first use, so
    # the rest of the API works without a key.
    return anthropic.Anthropic()


# --- request and response shapes -------------------------------------------

class ReviewIn(BaseModel):
    product: str = Field(min_length=1, max_length=200)
    rating: int = Field(ge=1, le=5)
    text: str = Field(min_length=1, max_length=5000)
    reviewer_name: str | None = Field(default=None, description="Used only to mask the name in the text; never stored.")


class ReviewBatch(BaseModel):
    reviews: list[ReviewIn] = Field(min_length=1, max_length=500)

    # Shown as the pre-filled body on the /docs page. Without it, Swagger fills
    # every text field with the placeholder "string".
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "reviews": [
                        {
                            "product": "BrewMate Kettle",
                            "rating": 2,
                            "text": "Lid broke after a week. My name is Dan Brooks, call me at (555) 214-9087. Thanks, Dan",
                            "reviewer_name": "Dan Brooks",
                        }
                    ]
                }
            ]
        }
    )


class MaskedReview(BaseModel):
    id: int | None = None
    product: str
    rating: int
    text_masked: str
    masked_counts: dict[str, int]


class InsightsRequest(BaseModel):
    question: str = Field(
        default="What do customers like and dislike, and what should the sales team do about it?",
        min_length=3,
        max_length=1000,
    )
    product: str | None = Field(default=None, description="Exact product name. Leave out to ask about all products.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"question": "What do customers like and dislike, and what should the sales team do about it?"}
            ]
        }
    )


class InsightsResponse(BaseModel):
    answer: str
    model: str
    turns: int
    tool_calls: list[dict]
    input_tokens: int
    output_tokens: int


# --- endpoints -------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


def _mask_batch(batch: ReviewBatch) -> list[MaskedReview]:
    out = []
    for r in batch.reviews:
        known = [r.reviewer_name] if r.reviewer_name else []
        m = mask_text(r.text, known_names=known)
        out.append(MaskedReview(product=r.product, rating=r.rating, text_masked=m.text, masked_counts=m.counts))
    return out


@app.post("/mask", response_model=list[MaskedReview])
def mask_only(batch: ReviewBatch):
    """Preview masking without storing anything."""
    return _mask_batch(batch)


@app.post("/reviews", response_model=list[MaskedReview], status_code=201)
def ingest_reviews(batch: ReviewBatch, conn: sqlite3.Connection = Depends(get_conn)):
    """Mask a batch of reviews and store them. Raw text and reviewer names are never saved."""
    masked = _mask_batch(batch)
    ids = db.insert_reviews(conn, [(m.product, m.rating, m.text_masked) for m in masked])
    for m, new_id in zip(masked, ids):
        m.id = new_id
    return masked


@app.get("/stats")
def stats(
    product: str | None = None,
    keyword: str | None = None,
    min_rating: int | None = Query(default=None, ge=1, le=5),
    max_rating: int | None = Query(default=None, ge=1, le=5),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """The same query the model's tool runs, callable directly (no AI involved)."""
    return db.review_stats(conn, product=product, keyword=keyword, min_rating=min_rating, max_rating=max_rating)


@app.post("/insights", response_model=InsightsResponse)
def insights(
    req: InsightsRequest,
    conn: sqlite3.Connection = Depends(get_conn),
    client: anthropic.Anthropic = Depends(get_claude),
):
    """Ask Claude about the stored reviews. Claude calls get_review_stats for exact numbers."""
    try:
        result = get_insights(client, conn, req.question, req.product)
    except InsightsError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PIILeakError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=503, detail="Claude API key is invalid. Check ANTHROPIC_API_KEY.")
    except TypeError as e:
        # The SDK raises TypeError (not an API error) when no credentials are set at all.
        if "authentication" not in str(e):
            raise
        raise HTTPException(status_code=503, detail="No Claude API credentials found. Set ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        raise HTTPException(status_code=503, detail="Claude API rate limit hit. Try again shortly.")
    except anthropic.APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"Claude API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="Could not reach the Claude API.")
    return InsightsResponse(**result.__dict__)
