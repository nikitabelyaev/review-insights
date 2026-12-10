import json

import pytest

from app import db
from app.tools import run_tool


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.insert_reviews(
        c,
        [
            ("Kettle", 5, "fast and quiet"),
            ("Kettle", 1, "lid broke"),
            ("Kettle", 2, "the LID hinge snapped"),
            ("Backpack", 4, "light and comfy"),
        ],
    )
    return c


def test_stats_for_everything(conn):
    out, is_error = run_tool(conn, "get_review_stats", {})
    stats = json.loads(out)
    assert not is_error
    assert stats["total_reviews"] == 4
    assert stats["average_rating"] == 3.0
    assert stats["count_by_star"] == {"1": 1, "2": 1, "3": 0, "4": 1, "5": 1}


def test_filters_combine(conn):
    out, _ = run_tool(conn, "get_review_stats", {"product": "Kettle", "keyword": "lid", "max_rating": 2})
    stats = json.loads(out)
    assert stats["total_reviews"] == 2  # keyword match is case-insensitive


def test_no_matches(conn):
    stats = json.loads(run_tool(conn, "get_review_stats", {"product": "Nope"})[0])
    assert stats["total_reviews"] == 0
    assert stats["average_rating"] is None


@pytest.mark.parametrize(
    "tool_input",
    [{"min_rating": 9}, {"min_rating": "5"}, {"product": ""}, {"colour": "red"}],
)
def test_bad_input_is_returned_as_an_error_not_raised(conn, tool_input):
    out, is_error = run_tool(conn, "get_review_stats", tool_input)
    assert is_error
    assert out


def test_unknown_tool(conn):
    assert run_tool(conn, "drop_table", {}) == ("Unknown tool: drop_table", True)


def test_sql_injection_attempt_is_just_a_search_string(conn):
    out, is_error = run_tool(conn, "get_review_stats", {"keyword": "'; DROP TABLE reviews; --"})
    assert not is_error
    assert json.loads(out)["total_reviews"] == 0
    assert db.review_stats(conn)["total_reviews"] == 4
