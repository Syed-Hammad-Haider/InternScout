"""The grader itself is tested: it must pass a good answer and catch a made-up one."""
from internscout import evals, tools
from internscout.agent import run_agent
from internscout.fake_llm import FakeLLM


def case(type_):
    return next(c for c in evals.CASES if c["type"] == type_)


def test_correct_count_passes():
    c = case("count")
    total = tools.search_internships(**c["gold"])["total"]
    out = run_agent(c["input"], client=FakeLLM([[("search_internships", c["gold"])], f"There are {total}."]))
    assert all(evals.grade(c, out).values())


def test_wrong_count_fails():
    c = case("count")
    total = tools.search_internships(**c["gold"])["total"]
    out = run_agent(c["input"], client=FakeLLM([[("search_internships", c["gold"])], f"There are {total + 1}."]))
    assert evals.grade(c, out)["correct_count"] is False


def test_answer_without_a_tool_fails():
    c = case("count")
    total = tools.search_internships(**c["gold"])["total"]
    out = run_agent(c["input"], client=FakeLLM([f"There are {total}."]))
    assert evals.grade(c, out)["used_tool"] is False


def test_invented_company_is_not_grounded():
    c = case("list")
    real = tools.search_internships(**c["gold"], limit=5)["results"]
    names = ", ".join(r["company"] for r in real)
    fake_company = next(n for n in sorted(evals.ALL_COMPANIES) if n not in {r["company"] for r in real})
    out = run_agent(c["input"], client=FakeLLM([[("search_internships", c["gold"])],
                                                f"Try {names}, and also {fake_company}."]))
    assert evals.grade(c, out)["grounded"] is False


def test_offtopic_with_no_tools_passes():
    c = case("offtopic")
    out = run_agent(c["input"], client=FakeLLM(["I only help with internship search."]))
    assert all(evals.grade(c, out).values())
