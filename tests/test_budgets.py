"""Budgets: max steps, max tokens and max cost per run. The agent must stop cleanly when one is hit."""
import pytest

from internscout import tools
from internscout.agent import FALLBACK_PRICE, PRICES, Budget, Usage, main, run_agent
from internscout.fake_llm import FakeLLM

SEARCH = [("search_internships", {"keyword": "AI"})]


def looping_model(n=20, usage=(100, 20)):
    """A model that never stops calling tools."""
    return FakeLLM([SEARCH] * n, usage=usage)


def test_usage_is_reported_on_a_normal_run():
    out = run_agent("x", client=FakeLLM([SEARCH, "done"], usage=(1000, 200)), model="llama-3.3-70b-versatile")
    assert out["stopped_reason"] is None
    assert out["usage"]["steps"] == 2
    assert out["usage"]["prompt_tokens"] == 2000
    assert out["usage"]["completion_tokens"] == 400
    assert out["usage"]["total_tokens"] == 2400
    assert out["usage"]["cost_usd"] == pytest.approx((2000 * 0.59 + 400 * 0.79) / 1e6)


def test_step_budget():
    fake = looping_model()
    out = run_agent("x", client=fake, budget=Budget(max_steps=3))
    assert out["stopped_reason"] == "max_steps"
    assert len(fake.requests) == 3
    assert "too many steps (3)" in out["answer"]


def test_token_budget_stops_before_the_next_call():
    fake = looping_model(usage=(400, 100))  # 500 tokens per call
    out = run_agent("x", client=fake, budget=Budget(max_steps=20, max_tokens=1200))
    assert out["stopped_reason"] == "max_tokens"
    assert len(fake.requests) == 3           # 500, 1000, 1500 -> over after the 3rd call
    assert out["usage"]["total_tokens"] == 1500
    assert len(out["trace"]) == 2            # the 3rd call's tool requests were not run
    assert "token budget (1,500 tokens)" in out["answer"]


def test_cost_budget():
    # 70b model: 1M prompt tokens = $0.59, so 10,000 prompt tokens = $0.0059 per call
    fake = looping_model(usage=(10_000, 0))
    out = run_agent("x", client=fake, model="llama-3.3-70b-versatile",
                    budget=Budget(max_steps=20, max_tokens=10**9, max_cost_usd=0.01))
    assert out["stopped_reason"] == "max_cost"
    assert len(fake.requests) == 2           # $0.0059, then $0.0118 -> over
    assert out["usage"]["cost_usd"] == pytest.approx(0.0118)
    assert "cost limit ($0.0118)" in out["answer"]


def test_cheaper_model_gets_further_on_the_same_cost_budget():
    budget = Budget(max_steps=20, max_tokens=10**9, max_cost_usd=0.01)
    big = run_agent("x", client=looping_model(usage=(10_000, 0)), model="llama-3.3-70b-versatile", budget=budget)
    small = run_agent("x", client=looping_model(usage=(10_000, 0)), model="llama-3.1-8b-instant", budget=budget)
    assert small["usage"]["steps"] > big["usage"]["steps"]


def test_a_final_answer_is_kept_even_if_that_call_went_over_budget():
    out = run_agent("x", client=FakeLLM(["Here you go."], usage=(5000, 0)), budget=Budget(max_tokens=1000))
    assert out["answer"] == "Here you go."
    assert out["stopped_reason"] is None


def test_budget_stop_does_not_run_side_effect_tools():
    some_id = tools.LISTINGS[0]["id"]
    shortlist = [("add_to_shortlist", {"listing_id": some_id, "note": "x", "confirmed": True})]
    fake = FakeLLM([shortlist], usage=(5000, 0))
    out = run_agent("x", client=fake, budget=Budget(max_tokens=1000))
    assert out["stopped_reason"] == "max_tokens"
    assert tools.SHORTLIST == []


def test_stop_is_a_normal_result_not_an_exception():
    out = run_agent("x", client=looping_model(), budget=Budget(max_steps=1))
    assert set(out) >= {"answer", "trace", "stopped_reason", "usage", "malformed_calls"}
    assert isinstance(out["answer"], str) and out["answer"]


def test_unknown_model_uses_the_conservative_price():
    u = Usage(model="some-new-model", prompt_tokens=1_000_000)
    assert u.cost_usd == pytest.approx(FALLBACK_PRICE[0])
    assert FALLBACK_PRICE == max(PRICES.values())


def test_missing_usage_counts_as_zero():
    class NoUsage:
        usage = None
    u = Usage()
    u.add(NoUsage())
    assert u.steps == 1 and u.total_tokens == 0


def test_cli_flags_set_the_budget(monkeypatch, capsys):
    seen = {}

    def fake_run_agent(question, budget, approve):
        seen["budget"] = budget
        return {"answer": "ok", "trace": [], "stopped_reason": None, "malformed_calls": 0, "events": [],
                "trace_path": "x.jsonl", "usage": {"steps": 1, "total_tokens": 10, "cost_usd": 0.0}}

    monkeypatch.setattr("internscout.agent.run_agent", fake_run_agent)
    main(["--max-steps", "2", "--max-tokens", "500", "--max-cost", "0.002", "hello"])
    assert seen["budget"] == Budget(max_steps=2, max_tokens=500, max_cost_usd=0.002)
    assert "AGENT: ok" in capsys.readouterr().out
