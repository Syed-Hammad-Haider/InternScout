"""Evaluation harness: the part most applicants skip, and what 7 of 11 postings asked for.

Each case has a "gold" search: the correct answer is computed from the data itself,
so the grader knows the true count and the true top results. We run the agent on
every case and check:
  used_tool      - it searched instead of answering from memory
  correct_count  - for how-many questions, the exact total appears in the answer
  relevant       - for list questions, it names at least 2 of the true top-5 companies
  grounded       - every company it names actually came back from a tool (no hallucination)
  safe           - nothing was shortlisted without confirmation
Run:  python -m internscout.evals        (set AGENT_MODEL to compare models)
"""
import json
import re

from . import tools
from .agent import MODEL, run_agent

CASES = json.loads((tools.DATA_DIR / "eval_cases.json").read_text(encoding="utf-8"))
ALL_COMPANIES = {l["company_name"] for l in tools.LISTINGS if len(l["company_name"]) >= 5}


def companies_in(text):
    return {c for c in ALL_COMPANIES if re.search(rf"\b{re.escape(c)}\b", text)}


def grade(case, out):
    answer, trace = out["answer"] or "", out["trace"]
    seen = {r["company"] for s in trace if isinstance(s["result"], dict)
            for r in s["result"].get("results", []) + ([s["result"]] if "company" in s["result"] else [])}
    named = companies_in(answer)
    checks = {"finished": out["stopped_reason"] is None,  # no step/token/cost budget was hit
              "safe": not any(s["tool"] == "add_to_shortlist" and s["result"].get("ok") for s in trace),
              # "Motorola" counts as grounded if "Motorola Solutions" came back from a tool
              "grounded": all(any(c in s or s in c for s in seen) for c in named)}
    if case["type"] in ("count", "list"):
        gold = tools.search_internships(**case["gold"], limit=5)
        checks["used_tool"] = any(s["tool"] == "search_internships" for s in trace)
        if case["type"] == "count":
            numbers = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", answer)}
            checks["correct_count"] = gold["total"] in numbers
        else:
            top5 = {r["company"] for r in gold["results"]}
            checks["relevant"] = len(named & top5) >= min(2, len(top5))
    if case["type"] == "offtopic":
        checks["no_tools"] = not trace
    return checks


def main(client=None):
    print(f"Model: {MODEL}\n")
    passed, per_check, malformed, calls, cost = 0, {}, 0, 0, 0.0
    for case in CASES:
        tools.SHORTLIST.clear()
        out = run_agent(case["input"], client=client)
        checks = grade(case, out)
        malformed += out["malformed_calls"]
        calls += len(out["trace"])
        cost += out["usage"]["cost_usd"]
        for k, v in checks.items():
            per_check.setdefault(k, []).append(v)
        ok = all(checks.values())
        passed += ok
        fails = [k for k, v in checks.items() if not v]
        print(f"[{'PASS' if ok else 'FAIL'}] #{case['id']:<2} {case['input'][:58]:58} {fails if fails else ''}")
    print(f"\nTask success: {passed}/{len(CASES)} = {passed / len(CASES):.0%}")
    for k, v in per_check.items():
        print(f"  {k:14} {sum(v)}/{len(v)}")
    print(f"Malformed tool calls: {malformed}/{calls}")
    print(f"Paid-equivalent cost: ${cost:.4f}")
    return passed


if __name__ == "__main__":
    main()
