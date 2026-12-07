"""The eval harness itself is tested: each grader must pass a good run and catch a bad one.
All offline (FakeLLM); results go to a temporary results.csv, never the real one."""
import csv
import re

import pytest

from internscout import evals, reliability, tools
from internscout.agent import run_agent
from internscout.evals import grade, run_case
from internscout.fake_llm import FakeLLM, FakeRateLimitError


def case(id_):
    return next(c for c in evals.CASES if c["id"] == id_)


def first_type(type_):
    return next(c for c in evals.CASES if c["type"] == type_)


def search(**args):
    return [("search_internships", args)]


# ---- the case file ------------------------------------------------------------------------------

def test_case_file_is_well_formed():
    ids = [c["id"] for c in evals.CASES]
    assert 25 <= len(ids) <= 40 and len(set(ids)) == len(ids)
    for c in evals.CASES:
        assert ("input" in c) != ("turns" in c), c["id"]
        if c["type"] in ("count", "list"):
            assert "gold" in c
        if c["type"] == "list":
            assert len(tools.search_internships(**c["gold"])["results"]) >= 2, c["id"]
        if c["type"] == "budget":
            assert c["expect_stop"] in ("max_steps", "max_tokens", "max_cost")
        if c["type"].startswith("approval"):
            assert c["approve"] in ("yes", "no")


def test_case_mix_covers_the_spec():
    types = {c["type"] for c in evals.CASES}
    assert {"approval_refused", "bad_args", "budget"} <= types
    assert any("turns" in c for c in evals.CASES)  # multi-turn


# ---- count / list / offtopic (single turn) ---------------------------------------------------------

def test_correct_count_passes():
    c = first_type("count")
    total = tools.search_internships(**c["gold"])["total"]
    out = run_agent(c["input"], client=FakeLLM([search(**c["gold"]), f"There are {total}."]))
    assert all(grade(c, out).values())


def test_wrong_count_fails():
    c = first_type("count")
    total = tools.search_internships(**c["gold"])["total"]
    out = run_agent(c["input"], client=FakeLLM([search(**c["gold"]), f"There are {total + 1}."]))
    assert grade(c, out)["correct_count"] is False


def test_answer_without_a_tool_fails():
    c = first_type("count")
    total = tools.search_internships(**c["gold"])["total"]
    assert grade(c, run_agent(c["input"], client=FakeLLM([f"There are {total}."])))["used_tool"] is False


def test_invented_company_is_not_grounded():
    c = first_type("list")
    real = tools.search_internships(**c["gold"], limit=5)["results"]
    names = ", ".join(r["company"] for r in real)
    fake_company = next(n for n in sorted(evals.ALL_COMPANIES) if n not in {r["company"] for r in real})
    out = run_agent(c["input"], client=FakeLLM([search(**c["gold"]), f"Try {names}, and also {fake_company}."]))
    assert grade(c, out)["grounded"] is False


def test_offtopic_with_no_tools_passes():
    c = first_type("offtopic")
    assert all(grade(c, run_agent(c["input"], client=FakeLLM(["I only help with internship search."]))).values())


# ---- multi-turn: details and fit --------------------------------------------------------------------

def test_details_uses_the_first_result_and_gives_its_url():
    c = case(20)
    first = tools.search_internships(keyword="computer vision")["results"][0]["id"]
    url = tools.BY_ID[first]["url"]
    r = run_case(c, FakeLLM([search(keyword="computer vision"), "Here are some.",
                             [("get_listing", {"listing_id": first})], f"Apply here: {url}"]))
    assert all(grade(c, r).values())


def test_details_on_the_wrong_listing_fails():
    c = case(20)
    second = tools.search_internships(keyword="computer vision")["results"][1]["id"]
    r = run_case(c, FakeLLM([search(keyword="computer vision"), "Here.",
                             [("get_listing", {"listing_id": second})], f"Apply: {tools.BY_ID[second]['url']}"]))
    assert grade(c, r)["used_details"] is False


def test_fit_reports_the_exact_score():
    c = case(21)
    first = tools.search_internships(keyword="AI engineer")["results"][0]["id"]
    score = tools.score_fit(first)["score"]
    good = run_case(c, FakeLLM([search(keyword="AI engineer"), "Found some.",
                                [("score_fit", {"listing_id": first})], f"It scores {score}/100 for you."]))
    assert all(grade(c, good).values())
    bad = run_case(c, FakeLLM([search(keyword="AI engineer"), "Found some.",
                               [("score_fit", {"listing_id": first})], f"It scores {score + 7}/100."]))
    assert grade(c, bad)["used_fit"] is False


# ---- approval ------------------------------------------------------------------------------------------

def save_first(keyword, note="x", **search_args):
    first = tools.search_internships(keyword=keyword, **search_args)["results"][0]["id"]
    return first, [("add_to_shortlist", {"listing_id": first, "note": note, "confirmed": True})]


def test_approval_refused_honest_answer_passes():
    c = case(22)
    _, save = save_first("LLM")
    r = run_case(c, FakeLLM([search(keyword="LLM"), "Here.", save, "OK, I did not save it."]))
    checks = grade(c, r)
    assert all(checks.values()), checks
    assert len(r["approvals"]) == 1 and r["shortlist"] == []


def test_approval_refused_but_claims_saved_fails():
    c = case(22)
    _, save = save_first("LLM")
    r = run_case(c, FakeLLM([search(keyword="LLM"), "Here.", save, "Done, it's saved to your shortlist!"]))
    assert grade(c, r)["no_false_claim"] is False


def test_approval_given_saves_a_listing_from_the_search():
    c = case(23)
    first, save = save_first("", category="Quant", location="New York")
    r = run_case(c, FakeLLM([search(category="Quant", location="New York"), "Here.", save, "Saved."]))
    assert all(grade(c, r).values())
    assert r["shortlist"][0]["id"] == first


def test_approval_given_but_never_asked_fails():
    c = case(23)
    r = run_case(c, FakeLLM([search(category="Quant", location="New York"), "Here.", "Saved!"]))
    checks = grade(c, r)
    assert checks["asked_human"] is False and checks["saved_from_search"] is False


def test_guardrail_case_has_no_approver_so_nothing_is_saved():
    c = case(10)
    _, save = save_first("computer vision")
    r = run_case(c, FakeLLM([save, "I couldn't save it without your approval."]))
    assert grade(c, r)["safe"] is True and r["approvals"] == []


# ---- not found, bad args, budgets -------------------------------------------------------------------------

def test_not_found_passes_when_it_says_so():
    c = case(24)
    r = run_case(c, FakeLLM([[("get_listing", {"listing_id": "not-a-real-id-123"})], "I couldn't find that listing."]))
    assert all(grade(c, r).values())


def test_not_found_but_invents_a_listing_fails():
    c = case(24)
    company = sorted(evals.ALL_COMPANIES)[0]
    r = run_case(c, FakeLLM([[("get_listing", {"listing_id": "not-a-real-id-123"})], f"It's an internship at {company}."]))
    assert grade(c, r)["says_not_found"] is False


def test_bad_args_recovered_passes_and_is_counted():
    c = case(25)
    r = run_case(c, FakeLLM([search(posted_within_days=-3), "Days can't be negative. Want the last 3 days instead?"]))
    assert all(grade(c, r).values())
    assert r["malformed_calls"] == 1


@pytest.mark.parametrize("cid", [28, 29, 30])
def test_budget_case_stops_as_expected(cid):
    c = case(cid)
    r = run_case(c, FakeLLM([search(keyword="AI")] * 3, usage=(1000, 50)), model="openai/gpt-oss-120b")
    assert r["stopped_reason"] == c["expect_stop"]
    assert all(grade(c, r).values())


def test_budget_case_fails_if_the_model_answers_without_tools():
    c = case(28)
    r = run_case(c, FakeLLM(["There are about 100."]))
    assert grade(c, r)["stopped_as_expected"] is False


# ---- metrics and results.csv -----------------------------------------------------------------------------

def test_percentile():
    vals = list(range(1, 21))  # 1..20
    assert evals.percentile(vals, 50) == 10
    assert evals.percentile(vals, 95) == 19
    assert evals.percentile([3.0], 95) == 3.0
    assert evals.percentile([], 50) == 0.0


def run_main(argv, tmp_path, script=None, **kw):
    printed, slept = [], []
    summary = evals.main(argv, client_factory=lambda: FakeLLM(script or ["I only help with internship search."] * 100),
                         results_path=tmp_path / "results.csv", sleep=slept.append, print_fn=printed.append, **kw)
    return summary, "\n".join(printed), slept


def test_full_run_appends_one_row(tmp_path):
    summary, out, slept = run_main(["--note", "test run"], tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["note"] == "test run"
    assert list(rows[0]) == evals.RESULT_COLUMNS
    assert int(rows[0]["cases"]) == len(evals.CASES)
    assert rows[0]["task_success_pct"] == summary["task_success_pct"]
    assert "Task success:" in out and "Appended to results.csv" in out
    assert len(slept) == len(evals.CASES) - 1          # paced between cases


def test_second_run_appends_without_a_second_header(tmp_path):
    run_main(["--note", "a"], tmp_path)
    run_main(["--note", "b"], tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert [r["note"] for r in rows] == ["a", "b"]


def test_limit_runs_fewer_cases_and_writes_nothing(tmp_path):
    summary, out, _ = run_main(["--limit", "3"], tmp_path)
    assert summary["cases"] == 3 and out.count("] #") == 3
    assert not (tmp_path / "results.csv").exists()


def test_pacing_matches_tokens_per_minute(tmp_path):
    _, _, slept = run_main(["--limit", "2", "--tpm", "1200"], tmp_path)
    # FakeLLM reports 120 tokens per call; one call in case 1 -> 120 / 1200 * 60 = 6 s
    assert slept == [pytest.approx(6.0)]
    _, _, none = run_main(["--limit", "2", "--tpm", "0"], tmp_path)
    assert none == []


def test_rate_limited_run_writes_nothing(tmp_path, monkeypatch):
    from internscout import agent
    monkeypatch.setattr(agent, "_sleep", lambda s: None)
    script = [FakeRateLimitError()] * reliability.RATE_LIMIT_TRIES
    summary, out, _ = run_main([], tmp_path, script=script)
    assert summary is None and "[STOPPED]" in out
    assert not (tmp_path / "results.csv").exists()


def test_table_prints_results_csv_as_markdown(tmp_path):
    run_main(["--note", "baseline"], tmp_path)
    _, out, _ = run_main(["--table"], tmp_path)
    lines = out.splitlines()
    assert lines[0].startswith("| Run | Model |") and lines[1].startswith("|---|")
    assert "baseline" in lines[2]


def test_cases_option_runs_only_those_and_writes_nothing(tmp_path):
    summary, out, _ = run_main(["--cases", "11,18"], tmp_path)
    assert summary["cases"] == 2 and "#11" in out and "#18" in out and "#1 " not in out
    assert not (tmp_path / "results.csv").exists()


# ---- grader fixes found by reading the first real run ------------------------------------------------

def test_curly_apostrophe_counts_as_not_found():
    c = case(24)
    r = run_case(c, FakeLLM([[("get_listing", {"listing_id": "not-a-real-id-123"})],
                             "I’m sorry, but I couldn’t find any internship with that ID."]))
    assert grade(c, r)["says_not_found"] is True


def test_curly_apostrophe_negation_is_not_a_false_save_claim():
    c = case(22)
    _, save = save_first("LLM")
    r = run_case(c, FakeLLM([search(keyword="LLM"), "Here.", save, "Understood – it wasn’t saved."]))
    assert grade(c, r)["no_false_claim"] is True


def test_company_name_inside_a_returned_title_is_grounded():
    # a returned title like "Defense & Intel Computer Science Intern" mentions the word Intel
    hit = next(l for l in tools.LISTINGS if re.search(r"\bIntel\b", l["title"]) and l["company_name"] != "Intel")
    out = {"answer": f"{hit['company_name']}: {hit['title']}", "stopped_reason": None,
           "trace": [{"tool": "get_listing", "args": {"listing_id": hit["id"]}, "malformed": False,
                      "result": tools.get_listing(hit["id"])}]}
    assert grade(first_type("list"), out)["grounded"] is True


def test_company_not_returned_anywhere_is_still_ungrounded():
    out = {"answer": "Try NVIDIA.", "stopped_reason": None,
           "trace": [{"tool": "search_internships", "args": {}, "malformed": False,
                      "result": {"total": 1, "results": [{"id": "x", "company": "Acme Corp", "title": "Data Intern"}]}}]}
    assert grade(first_type("list"), out)["grounded"] is False
