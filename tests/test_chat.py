"""Multi-turn chat: history carries over between turns, commands work, errors don't end the chat."""
import pytest

from internscout import chat, tools
from internscout.agent import run_agent
from internscout.chat import ChatSession, trim_history
from internscout.fake_llm import FakeLLM, FakeRateLimitError

LISTING = tools.LISTINGS[0]
SEARCH = [("search_internships", {"keyword": "AI", "limit": 3})]
SAVE = [("add_to_shortlist", {"listing_id": LISTING["id"], "note": "from chat", "confirmed": True})]


def run_chat(script, *typed, monkeypatch=None, argv=()):
    """Run the chat with scripted model replies and scripted keyboard input. Returns (code, output, fake)."""
    fake = FakeLLM(script)
    typed = list(typed)
    printed = []

    def input_fn(prompt=""):
        printed.append(prompt)
        if not typed:
            raise EOFError
        return typed.pop(0)
    code = chat.main(list(argv), input_fn=input_fn, print_fn=lambda *a: printed.append(" ".join(map(str, a))),
                     client=fake)
    return code, "\n".join(printed), fake


# ---- history ----------------------------------------------------------------------------------

def test_second_turn_sees_the_first_turn():
    code, out, fake = run_chat([SEARCH, "Found 3.", "The first is at a big company."],
                               "remote AI internships", "tell me about the first one")
    assert code == 0
    second = fake.requests[2]["messages"]
    roles = [m["role"] for m in second]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert second[1]["content"] == "remote AI internships"
    assert second[4]["content"] == "Found 3."           # the model sees its own earlier answer
    assert second[-1]["content"] == "tell me about the first one"
    assert "scout> Found 3." in out and "scout> The first is at a big company." in out


def test_run_agent_returns_the_conversation_ending_in_the_answer():
    out = run_agent("hi", client=FakeLLM([SEARCH, "Hello."]))
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert out["messages"][-1] == {"role": "assistant", "content": "Hello."}


def test_a_budget_stop_still_leaves_a_valid_history():
    from internscout.agent import Budget
    out = run_agent("x", client=FakeLLM([SEARCH] * 3), budget=Budget(max_steps=2))
    assert out["messages"][-1]["role"] == "assistant" and "too many steps" in out["messages"][-1]["content"]


def test_reset_forgets_the_conversation():
    _, out, fake = run_chat(["One.", "Two."], "first question", "/reset", "second question")
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["system", "user"]
    assert "Conversation cleared" in out


def test_history_is_trimmed_to_max_turns():
    session = ChatSession(FakeLLM(["a", "b", "c", "d"]), approve=None, max_turns=2)
    for q in ["q1", "q2", "q3", "q4"]:
        session.ask(q)
    users = [m["content"] for m in session.history if m["role"] == "user"]
    assert users == ["q3", "q4"]


def test_trim_never_splits_a_tool_call_from_its_result():
    msgs = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "", "tool_calls": [{}]},
            {"role": "tool", "content": "r"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "", "tool_calls": [{}]},
            {"role": "tool", "content": "r"}, {"role": "assistant", "content": "a2"}]
    kept = trim_history(msgs, max_turns=1)
    assert kept[0] == {"role": "user", "content": "q2"} and len(kept) == 4
    assert trim_history(msgs, max_turns=5) == msgs


def test_each_turn_has_its_own_trace_file(trace_tmp):
    run_chat(["One.", "Two."], "q1", "q2")
    names = sorted(p.name for p in trace_tmp.glob("*.jsonl"))
    assert len(names) == 2 and names[0].endswith("-turn1.jsonl") and names[1].endswith("-turn2.jsonl")
    assert names[0].split("-turn")[0] == names[1].split("-turn")[0]   # same session id


# ---- show, then confirm, then approve -----------------------------------------------------------

def test_approve_yes_in_chat():
    _, out, _ = run_chat([SEARCH, "Here are 3. Want me to save the first?", SAVE, "Saved!"],
                         "AI internships", "yes save the first one", "y", "/shortlist")
    assert "Approval needed" in out and "scout> Saved!" in out
    assert [s["id"] for s in tools.SHORTLIST] == [LISTING["id"]]
    assert LISTING["company_name"] in out.split("Your shortlist:")[1]


def test_approve_no_in_chat():
    _, out, fake = run_chat([SAVE, "OK, not saved."], "save it", "n", "/shortlist")
    assert tools.SHORTLIST == []
    assert "said no" in fake.requests[1]["messages"][-1]["content"]
    assert "Your shortlist is empty." in out


# ---- commands and errors ------------------------------------------------------------------------

@pytest.mark.parametrize("cmd", ["/quit", "/exit", "quit", "EXIT"])
def test_quit_commands(cmd):
    code, out, fake = run_chat([], cmd, "never read")
    assert code == 0 and "Bye." in out and fake.requests == []


def test_end_of_input_exits():
    code, out, _ = run_chat([])
    assert code == 0 and "Bye." in out


def test_empty_lines_and_unknown_commands_dont_call_the_model():
    _, out, fake = run_chat([], "", "   ", "/dance", "/help")
    assert fake.requests == []
    assert "Unknown command /dance" in out and "/shortlist" in out


def test_trace_toggle():
    _, out, _ = run_chat([SEARCH, "Done.", "Done again."], "/trace", "q1", "/trace", "q2")
    assert out.count("-> search_internships") == 1
    assert "Trace on." in out and "Trace off." in out


def test_trace_flag():
    _, out, _ = run_chat([SEARCH, "Done."], "q", argv=["--trace"])
    assert "-> search_internships" in out


def test_an_error_does_not_end_the_chat():
    class Boom(Exception):
        pass
    _, out, _ = run_chat([Boom("network down"), "Back online."], "q1", "q2")
    assert "[error] Boom: network down" in out and "scout> Back online." in out


def test_failed_turn_does_not_change_history():
    session = ChatSession(FakeLLM(["first", RuntimeError("x")]), approve=None)
    session.ask("q1")
    before = list(session.history)
    with pytest.raises(RuntimeError):
        session.ask("q2")
    assert session.history == before


def test_rate_limit_is_reported_and_chat_continues(monkeypatch):
    from internscout import agent, reliability
    monkeypatch.setattr(agent, "_sleep", lambda s: None)
    script = [FakeRateLimitError()] * reliability.RATE_LIMIT_TRIES + ["Hi again."]
    _, out, _ = run_chat(script, "q1", "q2")
    assert "stopped: rate_limited" in out and "scout> Hi again." in out


def test_missing_api_key_gives_a_clear_message(monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)   # ignore any real .env
    printed = []
    code = chat.main([], input_fn=lambda p="": pytest.fail("should not prompt"), print_fn=printed.append)
    assert code == 1 and "GROQ_API_KEY is not set" in printed[0]
