"""Human approval: add_to_shortlist asks y/n before saving. Never auto-approve."""
import pytest

from internscout import agent, tools, tracing
from internscout.agent import run_agent
from internscout.approval import terminal_approve
from internscout.fake_llm import FakeLLM
from internscout.tools import call_tool

LISTING = tools.LISTINGS[0]
ID = LISTING["id"]
SAVE = {"listing_id": ID, "note": "great fit", "confirmed": True}


def keyboard(*answers):
    """Fake input(): returns the given answers in order and records the prompts."""
    answers = list(answers)
    prompts = []

    def input_fn(prompt=""):
        prompts.append(prompt)
        ans = answers.pop(0)
        if isinstance(ans, BaseException):
            raise ans
        return ans
    input_fn.prompts = prompts
    return input_fn


def approver(*answers, out=None):
    kb = keyboard(*answers)
    fn = lambda req: terminal_approve(req, input_fn=kb, print_fn=(out.append if out is not None else lambda *a: None))
    fn.keyboard = kb
    return fn


# ---- the terminal prompt ----------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["y", "Y", "yes", " YES "])
def test_yes_saves(answer):
    o = call_tool("add_to_shortlist", SAVE, approve=approver(answer))
    assert o.approved is True and o.result["ok"] is True
    assert tools.SHORTLIST == [{"id": ID, "note": "great fit"}]


@pytest.mark.parametrize("answer", ["n", "no", "N", ""])  # Enter = the default, which is No
def test_no_does_not_save(answer):
    o = call_tool("add_to_shortlist", SAVE, approve=approver(answer))
    assert o.approved is False and o.result["ok"] is False and o.result["declined"] is True
    assert "NOT saved" in o.result["error"]
    assert tools.SHORTLIST == []


def test_prompt_shows_the_listing():
    out = []
    call_tool("add_to_shortlist", SAVE, approve=approver("n", out=out))
    text = "\n".join(out)
    assert LISTING["company_name"] in text and LISTING["title"] in text
    assert ID in text and "great fit" in text


def test_unclear_answer_asks_again():
    a = approver("maybe", "sure?", "y")
    assert call_tool("add_to_shortlist", SAVE, approve=a).approved is True
    assert len(a.keyboard.prompts) == 3


def test_three_unclear_answers_mean_no():
    a = approver("what", "huh", "ok")
    assert call_tool("add_to_shortlist", SAVE, approve=a).approved is False
    assert tools.SHORTLIST == []


@pytest.mark.parametrize("exc", [EOFError(), KeyboardInterrupt()])
def test_closing_input_means_no(exc):
    assert call_tool("add_to_shortlist", SAVE, approve=approver(exc)).approved is False
    assert tools.SHORTLIST == []


# ---- never auto-approve -----------------------------------------------------------------------

def test_no_approver_means_nothing_is_saved():
    o = call_tool("add_to_shortlist", SAVE)
    assert o.approved is False and o.result["ok"] is False
    assert tools.SHORTLIST == []


def test_approver_that_crashes_counts_as_no():
    def broken(req):
        raise RuntimeError("terminal went away")
    assert call_tool("add_to_shortlist", SAVE, approve=broken).approved is False
    assert tools.SHORTLIST == []


@pytest.mark.parametrize("value", [1, "yes", "y", [True], None])
def test_only_a_real_true_from_the_approver_counts(value):
    assert call_tool("add_to_shortlist", SAVE, approve=lambda req: value).approved is False
    assert tools.SHORTLIST == []


# ---- when not to ask --------------------------------------------------------------------------

def never_called(req):
    pytest.fail("the human should not have been asked")


@pytest.mark.parametrize("args", [
    {"listing_id": ID, "note": "x", "confirmed": False},          # the tool refuses on its own
    {"listing_id": "no-such-id", "note": "x", "confirmed": True},  # unknown listing
    {"listing_id": ID, "note": "x", "confirmed": "yes"},           # malformed
])
def test_no_question_when_nothing_would_be_saved(args):
    o = call_tool("add_to_shortlist", args, approve=never_called)
    assert o.approved is None and tools.SHORTLIST == []


def test_already_saved_does_not_ask_again():
    call_tool("add_to_shortlist", SAVE, approve=approver("y"))
    o = call_tool("add_to_shortlist", SAVE, approve=never_called)
    assert o.result["already_saved"] is True


def test_read_only_tools_never_ask():
    assert call_tool("search_internships", {}, approve=never_called).approved is None
    assert call_tool("get_listing", {"listing_id": ID}, approve=never_called).approved is None


def test_a_retry_does_not_ask_twice(monkeypatch):
    calls = {"n": 0}
    real = tools.TOOLS["add_to_shortlist"]

    def flaky_save(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("disk busy")
        return real(**kw)
    monkeypatch.setitem(tools.TOOLS, "add_to_shortlist", flaky_save)
    a = approver("y")
    o = call_tool("add_to_shortlist", SAVE, approve=a)
    assert o.result["ok"] is True and o.attempts == 2
    assert len(a.keyboard.prompts) == 1


# ---- through the agent ------------------------------------------------------------------------

def test_agent_yes_flow():
    fake = FakeLLM([[("add_to_shortlist", SAVE)], "Saved it."])
    out = run_agent("yes, save that one", client=fake, approve=approver("y"))
    assert out["answer"] == "Saved it." and len(tools.SHORTLIST) == 1
    assert out["trace"][0]["approved"] is True
    ev = [e for e in out["events"] if e["type"] == "approval"]
    assert len(ev) == 1 and ev[0]["approved"] is True
    assert "add_to_shortlist: APPROVED by user" in tracing.format_trace(out["events"])


def test_agent_no_flow_tells_the_model():
    fake = FakeLLM([[("add_to_shortlist", SAVE)], "OK, I didn't save it."])
    out = run_agent("save it", client=fake, approve=approver("n"))
    assert tools.SHORTLIST == []
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert "said no" in sent_back
    assert "DECLINED" in tracing.format_trace(out["events"])


def test_agent_default_is_refuse_not_approve():
    out = run_agent("save it", client=FakeLLM([[("add_to_shortlist", SAVE)], "Couldn't save."]))
    assert tools.SHORTLIST == [] and out["trace"][0]["approved"] is False


def test_cli_asks_in_the_terminal(monkeypatch, capsys):
    monkeypatch.setattr(agent, "make_client", lambda: FakeLLM([[("add_to_shortlist", SAVE)], "Saved."]))
    kb = keyboard("y")
    monkeypatch.setattr("builtins.input", kb)
    agent.main(["save", "it"])
    assert kb.prompts == ["Save it? [y/N]: "]
    assert "Approval needed" in capsys.readouterr().out
    assert len(tools.SHORTLIST) == 1
