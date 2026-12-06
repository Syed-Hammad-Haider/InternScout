"""The agent loop, driven by FakeLLM: scripted model replies, no network, no API key."""
import json

from internscout import tools
from internscout.agent import MAX_STEPS, run_agent
from internscout.fake_llm import FakeLLM


def test_plain_answer_without_tools():
    out = run_agent("Write me a poem", client=FakeLLM(["I only help with internship search."]))
    assert out["answer"] == "I only help with internship search."
    assert out["trace"] == []


def test_tool_call_then_answer():
    fake = FakeLLM([[("search_internships", {"keyword": "AI", "remote_only": True})], "Here they are."])
    out = run_agent("Remote AI internships?", client=fake)

    assert out["answer"] == "Here they are."
    assert [s["tool"] for s in out["trace"]] == ["search_internships"]
    expected = tools.search_internships(keyword="AI", remote_only=True)
    assert out["trace"][0]["result"] == expected

    # the tool result was sent back to the model on the second call
    tool_msgs = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"]) == expected


def test_system_prompt_and_tools_are_sent():
    fake = FakeLLM(["ok"])
    run_agent("hi", client=fake)
    req = fake.requests[0]
    assert req["messages"][0]["role"] == "system"
    assert req["messages"][-1] == {"role": "user", "content": "hi"}
    assert req["tools"] == tools.TOOL_SCHEMAS
    assert req["temperature"] == 0


def test_history_is_included():
    fake = FakeLLM(["ok"])
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    run_agent("now", client=fake, history=history)
    assert [m["content"] for m in fake.requests[0]["messages"][1:]] == ["earlier", "reply", "now"]


def test_broken_json_arguments_do_not_crash():
    fake = FakeLLM([[("search_internships", "{not json")], "Sorry, let me try again."])
    out = run_agent("anything", client=fake)
    assert "error" in out["trace"][0]["result"]
    assert out["answer"] == "Sorry, let me try again."


def test_unknown_tool_returns_error():
    fake = FakeLLM([[("delete_everything", {})], "done"])
    out = run_agent("anything", client=fake)
    assert out["trace"][0]["result"] == {"error": "unknown tool delete_everything"}


def test_step_limit_stops_a_looping_model():
    fake = FakeLLM([[("search_internships", {})]] * (MAX_STEPS + 5))
    out = run_agent("loop forever", client=fake)
    assert out["hit_step_limit"] is True
    assert len(fake.requests) == MAX_STEPS


def test_unconfirmed_shortlist_call_saves_nothing():
    some_id = tools.LISTINGS[0]["id"]
    fake = FakeLLM([[("add_to_shortlist", {"listing_id": some_id, "note": "x", "confirmed": False})], "Shall I?"])
    out = run_agent("add it", client=fake)
    assert out["trace"][0]["result"]["ok"] is False
    assert tools.SHORTLIST == []
