"""The one tool the model can call, and the code that runs it.

The model never touches the database. It only asks for a tool by name with some
arguments; this module checks those arguments and runs the query.
"""

import json
import sqlite3

from . import db

# What the model sees: a name, a description of when to use it, and a JSON Schema
# for the arguments. The description matters most; it's how the model decides
# to call the tool instead of guessing numbers.
GET_REVIEW_STATS = {
    "name": "get_review_stats",
    "description": (
        "Get exact statistics about stored product reviews: total count, average star "
        "rating, and the count for each star (1-5). Use this whenever the answer needs a "
        "number, such as how many reviews mention something or what share are negative. "
        "Do not estimate counts from the sample reviews; call this tool instead. All "
        "filters are optional and combine with AND."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "product": {"type": "string", "description": "Exact product name. Omit for all products."},
            "keyword": {
                "type": "string",
                "description": "Only count reviews whose text contains this word or phrase (case-insensitive).",
            },
            "min_rating": {"type": "integer", "minimum": 1, "maximum": 5},
            "max_rating": {"type": "integer", "minimum": 1, "maximum": 5},
        },
        "additionalProperties": False,
    },
}

TOOLS = [GET_REVIEW_STATS]


class ToolInputError(ValueError):
    pass


def _check_rating(value, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
        raise ToolInputError(f"{name} must be a whole number from 1 to 5, got {value!r}")
    return value


def _check_text(value, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolInputError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def run_tool(conn: sqlite3.Connection, name: str, tool_input: dict) -> tuple[str, bool]:
    """Run a tool call from the model. Returns (result_text, is_error).

    Errors are returned to the model rather than raised, so it can read the
    message and try again with fixed arguments.
    """
    if name != "get_review_stats":
        return f"Unknown tool: {name}", True
    unknown = set(tool_input) - set(GET_REVIEW_STATS["input_schema"]["properties"])
    if unknown:
        return f"Unknown arguments: {sorted(unknown)}", True
    try:
        stats = db.review_stats(
            conn,
            product=_check_text(tool_input.get("product"), "product"),
            keyword=_check_text(tool_input.get("keyword"), "keyword"),
            min_rating=_check_rating(tool_input.get("min_rating"), "min_rating"),
            max_rating=_check_rating(tool_input.get("max_rating"), "max_rating"),
        )
    except ToolInputError as e:
        return str(e), True
    return json.dumps(stats), False
