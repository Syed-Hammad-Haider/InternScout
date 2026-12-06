"""Tracing: every step goes to traces/<run_id>.jsonl, and --trace prints it readably."""
import json

import pytest

from internscout import agent, tracing
from internscout.agent import Budget, run_agent
from internscout.fake_llm import FakeLLM

SEARCH = ("search_internships", {"keyword": "AI", "limit": 3})


def run_two_steps():
    return run_agent("AI internships?", client=FakeLLM([[SEARCH], "Here they are."], usage=(1000, 50)),
                     model="llama-3.3-70b-versatile")


def test_one_file_per_run_in_the_trace_dir(trace_tmp):
    out = run_two_steps()
    files = list(trace_tmp.glob("*.jsonl"))
    assert len(files) == 1 and str(files[0]) == out["trace_path"]
    run_two_steps()
    assert len(list(trace_tmp.glob("*.jsonl"))) == 2


def test_file_has_every_step_in_order():
    out = run_two_steps()
    events = tracing.load(out["trace_path"])
    assert [e["type"] for e in events] == ["run_start", "model", "tool", "model", "run_end"]
    assert events == out["events"]                      # file and in-memory copy agree
    assert len({e["run_id"] for e in events}) == 1


def test_model_events_have_ms_tokens_and_cost():
    events = tracing.load(run_two_steps()["trace_path"])
    model = [e for e in events if e["type"] == "model"]
    assert [m["tool_calls"] for m in model] == [["search_internships"], []]
    for m in model:
        assert m["ms"] >= 0
        assert (m["prompt_tokens"], m["completion_tokens"]) == (1000, 50)
        assert m["cost_usd"] == pytest.approx((1000 * 0.59 + 50 * 0.79) / 1e6)
    assert model[1]["answer_chars"] == len("Here they are.")


def test_tool_event_has_tool_args_result_size_and_ms():
    out = run_two_steps()
    tool = next(e for e in tracing.load(out["trace_path"]) if e["type"] == "tool")
    assert tool["tool"] == "search_internships"
    assert tool["args"] == {"keyword": "AI", "limit": 3}
    assert tool["result_chars"] == len(json.dumps(out["trace"][0]["result"]))
    assert tool["ms"] >= 0
    assert tool["malformed"] is False and tool["error"] is None


def test_run_end_matches_the_returned_usage():
    out = run_two_steps()
    end = tracing.load(out["trace_path"])[-1]
    assert end["usage"] == out["usage"]
    assert end["stopped_reason"] is None and end["ms"] >= 0


def test_malformed_calls_and_budget_stops_are_traced():
    fake = FakeLLM([[("search_internships", {"limit": 0})]] * 5)
    out = run_agent("x", client=fake, budget=Budget(max_steps=2))
    events = tracing.load(out["trace_path"])
    tools_ev = [e for e in events if e["type"] == "tool"]
    assert all(e["malformed"] for e in tools_ev)
    assert "limit" in tools_ev[0]["error"]
    assert events[-1]["stopped_reason"] == "max_steps"


def test_custom_tracer_is_used(tmp_path):
    t = tracing.Tracer(directory=tmp_path, run_id="fixed-id")
    out = run_agent("x", client=FakeLLM(["hi"]), tracer=t)
    assert out["trace_path"] == str(tmp_path / "fixed-id.jsonl")


def test_readable_format():
    text = tracing.format_trace(run_two_steps()["events"])
    lines = text.splitlines()
    assert lines[0].startswith("run ") and "model=llama-3.3-70b-versatile" in lines[0]
    assert "Q: AI internships?" in text
    assert "-> search_internships" in text
    assert 'search_internships({"keyword": "AI", "limit": 3})' in text
    assert "-> answer (14 chars)" in text
    assert "end: 2 steps, 2,100 tok" in lines[-1]


def test_unknown_event_types_still_print():
    assert "retry" in tracing.format_trace([{"run_id": "r", "ts": "t", "type": "retry", "wait_s": 2}])


def test_cli_trace_flag_prints_steps(monkeypatch, capsys):
    monkeypatch.setattr(agent, "make_client", lambda: FakeLLM([[SEARCH], "Done."]))
    agent.main(["--trace", "AI internships?"])
    out = capsys.readouterr().out
    assert "-> search_internships" in out and "AGENT: Done." in out and "(trace: " in out


def test_cli_without_trace_flag_is_quiet(monkeypatch, capsys):
    monkeypatch.setattr(agent, "make_client", lambda: FakeLLM([[SEARCH], "Done."]))
    agent.main(["AI internships?"])
    assert "-> search_internships" not in capsys.readouterr().out


def test_tracing_cli_prints_newest_file(capsys):
    run_two_steps()
    tracing.main([])
    assert "-> search_internships" in capsys.readouterr().out


def test_tracing_cli_with_no_traces(capsys):
    tracing.main([])
    assert "No traces" in capsys.readouterr().out
