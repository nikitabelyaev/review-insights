"""API tests. Claude is replaced by a scripted fake, so these run offline and cost nothing."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_claude


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(id_, name, tool_input):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=tool_input)


def reply(stop_reason, *content):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=list(content),
        model="fake-model",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


class FakeClaude:
    """Returns scripted replies in order and records every request it receives."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # Copy the message list: the loop keeps appending to the same list object.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REVIEWS_DB", str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def use_fake(fake):
    app.dependency_overrides[get_claude] = lambda: fake


SAMPLE = {
    "reviews": [
        {"product": "Kettle", "rating": 5, "text": "Love it. Thanks, Sarah", "reviewer_name": "Sarah Lin"},
        {"product": "Kettle", "rating": 1, "text": "Lid broke. Email me: bob@example.com or 555-123-4567"},
        {"product": "Kettle", "rating": 2, "text": "Lid hinge snapped. My name is Carl Diaz."},
    ]
}


def test_ingest_masks_and_never_stores_raw_text(client):
    res = client.post("/reviews", json=SAMPLE)
    assert res.status_code == 201
    body = res.json()
    assert [r["id"] for r in body] == [1, 2, 3]
    assert body[1]["text_masked"] == "Lid broke. Email me: [EMAIL] or [PHONE]"
    assert body[1]["masked_counts"] == {"name": 0, "email": 1, "phone": 1}

    stored = " ".join(r["text_masked"] for r in client.app.state.conn.execute("SELECT text_masked FROM reviews"))
    for raw in ["Sarah", "bob@example.com", "555-123-4567", "Carl", "Diaz"]:
        assert raw not in stored


def test_mask_preview_does_not_store(client):
    assert client.post("/mask", json=SAMPLE).status_code == 200
    assert client.get("/stats").json()["total_reviews"] == 0


def test_validation(client):
    bad = {"reviews": [{"product": "Kettle", "rating": 7, "text": "hi"}]}
    assert client.post("/reviews", json=bad).status_code == 422


def test_stats_endpoint(client):
    client.post("/reviews", json=SAMPLE)
    stats = client.get("/stats", params={"keyword": "lid"}).json()
    assert stats["total_reviews"] == 2
    assert stats["average_rating"] == 1.5


def test_insights_runs_the_tool_loop(client):
    client.post("/reviews", json=SAMPLE)
    fake = FakeClaude(
        [
            # Turn 1: Claude asks for a tool instead of answering.
            reply("tool_use", tool_use_block("toolu_1", "get_review_stats", {"keyword": "lid"})),
            # Turn 2: having seen the result, Claude answers.
            reply("end_turn", text_block("2 of 3 reviews mention the lid.")),
        ]
    )
    use_fake(fake)

    res = client.post("/insights", json={"question": "What's wrong with the kettle?"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["answer"] == "2 of 3 reviews mention the lid."
    assert body["turns"] == 2
    assert body["input_tokens"] == 200
    assert body["tool_calls"][0]["name"] == "get_review_stats"
    assert json.loads(body["tool_calls"][0]["output"])["total_reviews"] == 2

    # The second request must carry: the question, Claude's tool request, and our result.
    second = fake.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    tool_result = second[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "toolu_1"
    assert tool_result["is_error"] is False


def test_only_masked_text_reaches_the_model(client):
    client.post("/reviews", json=SAMPLE)
    fake = FakeClaude([reply("end_turn", text_block("ok"))])
    use_fake(fake)
    client.post("/insights", json={})
    sent = fake.requests[0]["messages"][0]["content"]
    assert "[EMAIL]" in sent and "[PHONE]" in sent
    assert "bob@example.com" not in sent and "Carl" not in sent


def test_bad_tool_input_goes_back_to_the_model_as_an_error(client):
    client.post("/reviews", json=SAMPLE)
    fake = FakeClaude(
        [
            reply("tool_use", tool_use_block("toolu_1", "get_review_stats", {"min_rating": 9})),
            reply("end_turn", text_block("done")),
        ]
    )
    use_fake(fake)
    res = client.post("/insights", json={})
    assert res.status_code == 200
    assert fake.requests[1]["messages"][2]["content"][0]["is_error"] is True


def test_loop_stops_at_the_turn_limit(client):
    client.post("/reviews", json=SAMPLE)
    endless = [reply("tool_use", tool_use_block(f"t{i}", "get_review_stats", {})) for i in range(20)]
    use_fake(FakeClaude(endless))
    res = client.post("/insights", json={})
    assert res.status_code == 422
    assert "turns" in res.json()["detail"]


def test_insights_with_no_reviews(client):
    use_fake(FakeClaude([]))
    assert client.post("/insights", json={}).status_code == 422


def test_missing_api_key_gives_a_clear_error(client, monkeypatch):
    import anthropic

    for var in ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"]:
        monkeypatch.delenv(var, raising=False)
    client.post("/reviews", json=SAMPLE)
    use_fake(anthropic.Anthropic())
    res = client.post("/insights", json={})
    assert res.status_code == 503
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_unknown_product_lists_the_real_ones(client):
    client.post("/reviews", json=SAMPLE)
    use_fake(FakeClaude([]))
    res = client.post("/insights", json={"product": "string"})
    assert res.status_code == 422
    assert "Known products: Kettle" in res.json()["detail"]


def test_docs_examples_use_real_values(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert schemas["InsightsRequest"]["examples"][0] == {
        "question": "What do customers like and dislike, and what should the sales team do about it?"
    }
    assert schemas["ReviewBatch"]["examples"][0]["reviews"][0]["product"] == "BrewMate Kettle"
