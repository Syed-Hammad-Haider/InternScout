"""Errors and retries: a failing tool is retried once; a Groq 429 means back off and retry."""
import time

import pytest

from internscout import agent, reliability, tools, tracing
from internscout.agent import run_agent
from internscout.fake_llm import FakeLLM, FakeRateLimitError
from internscout.tools import call_tool

SEARCH = [("search_internships", {"keyword": "AI"})]


@pytest.fixture
def waits(monkeypatch):
    """Record backoff waits instead of really sleeping."""
    slept = []
    monkeypatch.setattr(agent, "_sleep", slept.append)
    return slept


def flaky(fail_times, exc=RuntimeError("database hiccup")):
    """A tool that fails `fail_times` times, then works."""
    calls = {"n": 0}

    def tool(**kwargs):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise exc
        return {"total": 1, "results": []}
    tool.calls = calls
    return tool


# ---- tools ------------------------------------------------------------------------------------

def test_tool_that_fails_once_is_retried_and_works(monkeypatch):
    tool = flaky(1)
    monkeypatch.setitem(tools.TOOLS, "search_internships", tool)
    out = call_tool("search_internships", {})
    assert out.result == {"total": 1, "results": []}
    assert out.attempts == 2 and tool.calls["n"] == 2
    assert out.errors == ("RuntimeError: database hiccup",)
    assert out.malformed is False


def test_tool_that_keeps_failing_gives_a_graceful_error(monkeypatch):
    tool = flaky(99)
    monkeypatch.setitem(tools.TOOLS, "search_internships", tool)
    out = call_tool("search_internships", {})
    assert tool.calls["n"] == 2                      # retried exactly once, not forever
    assert "not working right now" in out.result["error"]
    assert "database hiccup" in out.result["error"]
    assert out.malformed is False                    # the model's call was fine; the tool wasn't


def test_slow_tool_times_out_then_is_retried(monkeypatch):
    calls = {"n": 0}

    def slow_first(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(0.5)
        return {"total": 0, "results": []}
    monkeypatch.setitem(tools.TOOLS, "search_internships", slow_first)
    out = call_tool("search_internships", {}, timeout=0.1)
    assert out.result == {"total": 0, "results": []}
    assert out.attempts == 2
    assert "timed out after 0.1s" in out.errors[0]


def test_tool_that_always_times_out(monkeypatch):
    monkeypatch.setitem(tools.TOOLS, "search_internships", lambda **kw: time.sleep(0.5))
    out = call_tool("search_internships", {}, timeout=0.05)
    assert out.attempts == 2 and "timed out" in out.result["error"]


def test_invalid_arguments_are_not_retried(monkeypatch):
    tool = flaky(0)
    monkeypatch.setitem(tools.TOOLS, "search_internships", tool)
    out = call_tool("search_internships", {"limit": 0})
    assert out.malformed is True and out.attempts == 0 and tool.calls["n"] == 0


def test_shortlist_is_safe_to_repeat():
    some_id = tools.LISTINGS[0]["id"]
    tools.add_to_shortlist(some_id, "x", confirmed=True)
    again = tools.add_to_shortlist(some_id, "x", confirmed=True)
    assert again["already_saved"] is True and len(tools.SHORTLIST) == 1


def test_agent_recovers_from_a_broken_tool_and_traces_it(monkeypatch):
    monkeypatch.setitem(tools.TOOLS, "search_internships", flaky(99))
    fake = FakeLLM([SEARCH, "Search is down right now, sorry."])
    out = run_agent("AI internships?", client=fake)
    assert out["answer"] == "Search is down right now, sorry."
    assert out["trace"][0]["attempts"] == 2
    assert "not working right now" in out["trace"][0]["result"]["error"]
    ev = next(e for e in out["events"] if e["type"] == "tool")
    assert ev["attempts"] == 2 and len(ev["retry_errors"]) == 2
    assert "(2 attempts, FAILED)" in tracing.format_trace(out["events"])


# ---- Groq 429 ---------------------------------------------------------------------------------

def test_429_then_success(waits):
    fake = FakeLLM([FakeRateLimitError(), FakeRateLimitError(), "Here you go."])
    out = run_agent("x", client=fake)
    assert out["answer"] == "Here you go."
    assert out["stopped_reason"] is None
    assert len(waits) == 2
    assert 2.0 <= waits[0] <= 2.5 and 4.0 <= waits[1] <= 5.0   # exponential backoff + up to 25% jitter
    assert out["usage"]["steps"] == 1                          # failed calls don't count as steps


def test_retry_after_header_is_respected(waits):
    run_agent("x", client=FakeLLM([FakeRateLimitError(retry_after=7), "ok"]))
    assert waits == [7.0]


def test_wait_is_capped(waits):
    run_agent("x", client=FakeLLM([FakeRateLimitError(retry_after=3600), "ok"]))
    assert waits == [reliability.MAX_WAIT_S]


def test_429_every_time_stops_cleanly(waits):
    tries = reliability.RATE_LIMIT_TRIES
    fake = FakeLLM([FakeRateLimitError()] * tries)
    out = run_agent("x", client=fake)
    assert out["stopped_reason"] == "rate_limited"
    assert f"after {tries} tries" in out["answer"]
    assert len(fake.requests) == tries and len(waits) == tries - 1


def test_429_in_the_middle_of_a_run(waits):
    fake = FakeLLM([SEARCH, FakeRateLimitError(), "Found some."])
    out = run_agent("x", client=fake)
    assert out["answer"] == "Found some." and len(out["trace"]) == 1 and len(waits) == 1


def test_429_waits_are_traced(waits):
    out = run_agent("x", client=FakeLLM([FakeRateLimitError(retry_after=3), "ok"]))
    ev = [e for e in out["events"] if e["type"] == "rate_limited"]
    assert len(ev) == 1 and ev[0]["wait_s"] == 3 and ev[0]["attempt"] == 1
    assert "429 rate limited (try 1), waiting 3.0 s" in tracing.format_trace(out["events"])


def test_other_api_errors_are_not_retried(waits):
    class AuthError(Exception):
        status_code = 401
    fake = FakeLLM([AuthError("bad key"), "never reached"])
    with pytest.raises(AuthError):
        run_agent("x", client=fake)
    assert waits == [] and len(fake.requests) == 1


def test_real_client_does_not_retry_on_its_own(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    assert agent.make_client().max_retries == 0   # our backoff is the only retry, so it's traced


# ---- Groq rejects a tool call (400 tool validation) -----------------------------------------------

def test_provider_rejected_tool_call_is_malformed_not_a_crash():
    from internscout.fake_llm import FakeToolValidationError
    fake = FakeLLM([FakeToolValidationError(), [("search_internships", {"keyword": "AI"})], "Found some."])
    out = run_agent("AI internships?", client=fake)
    assert out["answer"] == "Found some." and out["stopped_reason"] is None
    assert out["malformed_calls"] == 1
    assert out["trace"][0]["malformed"] is True and out["trace"][0]["tool"] == "search_internships"
    feedback = fake.requests[1]["messages"][-1]
    assert feedback["role"] == "user" and "instead of sending null" in feedback["content"]
    ev = [e for e in out["events"] if e["type"] == "tool"]
    assert ev[0]["rejected_by"] == "provider"


def test_repeated_provider_rejections_stop_at_the_step_limit():
    from internscout.agent import Budget
    from internscout.fake_llm import FakeToolValidationError
    fake = FakeLLM([FakeToolValidationError()] * 5)
    out = run_agent("x", client=fake, budget=Budget(max_steps=3))
    assert out["stopped_reason"] == "max_steps" and out["malformed_calls"] == 3


def test_other_400_errors_still_raise():
    class BadRequest(Exception):
        status_code = 400
    with pytest.raises(BadRequest):
        run_agent("x", client=FakeLLM([BadRequest("context length exceeded"), "never"]))


# ---- connection errors, timeouts, 5xx ---------------------------------------------------------------

class APIConnectionError(Exception):  # same name as the openai SDK's class
    pass


class ServerError(Exception):
    status_code = 503


@pytest.mark.parametrize("err", [APIConnectionError("Connection error."), ServerError("overloaded"),
                                 TimeoutError("read timed out")])
def test_transient_error_then_success(waits, err):
    out = run_agent("x", client=FakeLLM([err, "Back."]))
    assert out["answer"] == "Back." and out["stopped_reason"] is None and len(waits) == 1
    ev = [e for e in out["events"] if e["type"] == "api_retry"]
    assert len(ev) == 1 and ev[0]["reason"] == type(err).__name__


def test_provider_down_every_time_stops_cleanly(waits):
    tries = reliability.RATE_LIMIT_TRIES
    out = run_agent("x", client=FakeLLM([APIConnectionError("down")] * tries))
    assert out["stopped_reason"] == "provider_unavailable" and "couldn't reach the model" in out["answer"]
    assert len(waits) == tries - 1
