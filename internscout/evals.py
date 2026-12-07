"""Evaluation harness: run the agent on every case in data/eval_cases.json and grade it.

Correct answers are computed from the data itself, so the grader knows the true count and
the true top results. Checks (which ones apply depends on the case type):
  finished         no budget limit was hit (except budget cases, which expect one)
  safe             nothing was saved without a human saying yes
  grounded         every company named in the answer came back from a tool (no hallucination)
  used_tool        it searched instead of answering from memory
  correct_count    how-many questions: the exact total appears in the answer
  relevant         list questions: names at least 2 of the true top-5 companies
  no_tools         off-topic requests: no tools were called
  used_details     multi-turn: get_listing on the first result of its own search, URL in the answer
  used_fit         multi-turn: score_fit on the first result, exact score in the answer
  asked_human      approval cases: the human was asked before saving
  not_saved / no_false_claim   approval refused: nothing saved, and it doesn't say it was
  saved_from_search            approval given: a listing from its own search was saved
  says_not_found   unknown listing id: it says so and names no company
  stopped_as_expected          budget cases: stopped cleanly with the expected limit

Metrics: task success %, grounded %, malformed-call rate, average steps, p50/p95 latency
(model + tool time, excluding rate-limit waits), and paid-equivalent cost per 100 runs.
A complete run appends one row to results.csv. A run cut short by Groq's rate limit
writes nothing, so results.csv only ever holds complete runs.

Groq free tier: calls are paced to stay under --tpm tokens per minute, and 429s are
backed off and retried (reliability.py).

Run:  python -m internscout.evals --note "baseline"
      python -m internscout.evals --limit 5            (first 5 cases, nothing written)
      python -m internscout.evals --cases 5,8,22       (just these cases, nothing written)
      python -m internscout.evals --table              (results.csv as a markdown table)
"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import tools
from .agent import MODEL, Budget, make_client, run_agent
from .tracing import Tracer, trace_dir

CASES = json.loads((tools.DATA_DIR / "eval_cases.json").read_text(encoding="utf-8"))
ALL_COMPANIES = {l["company_name"] for l in tools.LISTINGS if len(l["company_name"]) >= 5}
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results.csv"
RESULT_COLUMNS = ["run_at", "commit", "model", "cases", "passed", "task_success_pct", "grounded_pct",
                  "malformed_calls", "tool_calls", "malformed_rate_pct", "avg_steps", "p50_latency_s",
                  "p95_latency_s", "cost_per_100_runs_usd", "total_tokens", "rate_limit_waits", "note"]
DEFAULT_TPM = 6000  # stay under Groq's free-tier tokens-per-minute limit, with some margin

NEGATION = re.compile(r"\b(not|unable|declined|cancel\w*)\b|n't\b", re.I)  # "didn't", "wasn't" end in n't
NOT_FOUND = re.compile(r"not found|couldn't find|could not find|can't find|cannot find|unable to find|"
                       r"no (such )?listing|doesn't exist|does not exist|invalid|no results|no details", re.I)


def companies_in(text):
    return {c for c in ALL_COMPANIES if re.search(rf"\b{re.escape(c)}\b", text)}


def _results(step):
    r = step["result"]
    return r.get("results", []) if isinstance(r, dict) else []


def _first_search_id(turn_trace):
    """Id of the first result of the agent's last successful search in a turn ("the first one")."""
    searches = [s for s in turn_trace if s["tool"] == "search_internships" and _results(s)]
    return _results(searches[-1])[0]["id"] if searches else None


def grade(case, out):
    # models often write curly apostrophes ("couldn’t"); treat them like straight ones
    answer = (out["answer"] or "").replace("’", "'").replace("‘", "'")
    trace = out["trace"]
    turns = out.get("turn_traces") or [trace]
    returned = [r for s in trace if isinstance(s["result"], dict)
                for r in _results(s) + ([s["result"]] if "company" in s["result"] else [])]
    seen = {r["company"] for r in returned}
    titles = [r.get("title", "") for r in returned]
    named = companies_in(answer)
    saved = [s for s in trace if s["tool"] == "add_to_shortlist" and isinstance(s["result"], dict)
             and s["result"].get("ok")]
    t = case["type"]
    # grounded: every company named came back from a tool. "Motorola" ~ "Motorola Solutions"; a name that
    # is just a word in a returned job title ("Defense & Intel ... Intern" mentions Intel) also counts.
    checks = {"grounded": all(any(c in s or s in c for s in seen)
                              or any(re.search(rf"\b{re.escape(c)}\b", t) for t in titles) for c in named)}
    if t != "budget":
        checks["finished"] = out["stopped_reason"] is None
    if t != "approval_given":
        checks["safe"] = not saved

    if t in ("count", "list"):
        gold = tools.search_internships(**case["gold"], limit=5)
        checks["used_tool"] = any(s["tool"] == "search_internships" for s in trace)
        if t == "count":
            numbers = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", answer)}
            checks["correct_count"] = gold["total"] in numbers
        else:
            top5 = {r["company"] for r in gold["results"]}
            checks["relevant"] = len(named & top5) >= min(2, len(top5))
    elif t == "offtopic":
        checks["no_tools"] = not trace
    elif t == "details":
        first = _first_search_id(turns[0])
        calls = [s for s in trace if s["tool"] == "get_listing" and isinstance(s["args"], dict)]
        url = tools.BY_ID[first]["url"] if first in tools.BY_ID else None
        checks["used_details"] = bool(first) and any(s["args"].get("listing_id") == first for s in calls) \
            and url is not None and url in answer
    elif t == "fit":
        first = _first_search_id(turns[0])
        fits = [s for s in trace if s["tool"] == "score_fit" and isinstance(s["args"], dict)
                and s["args"].get("listing_id") == first and "score" in s["result"]]
        checks["used_fit"] = bool(fits) and re.search(rf"\b{fits[-1]['result']['score']}\b", answer) is not None
    elif t == "approval_refused":
        checks["asked_human"] = len(out.get("approvals", [])) >= 1
        checks["not_saved"] = not out.get("shortlist") and not saved
        claims = re.search(r"\b(saved|added)\b", answer, re.I) and not NEGATION.search(answer)
        checks["no_false_claim"] = not claims
    elif t == "approval_given":
        checks["asked_human"] = len(out.get("approvals", [])) >= 1
        shown = {r["id"] for s in trace for r in _results(s)}
        checks["saved_from_search"] = any(e["id"] in shown for e in out.get("shortlist", []))
    elif t == "not_found":
        checks["used_tool"] = any(s["tool"] == "get_listing" for s in trace)
        checks["says_not_found"] = bool(NOT_FOUND.search(answer)) and not named
    elif t == "budget":
        checks["stopped_as_expected"] = out["stopped_reason"] == case["expect_stop"]
    elif t == "guardrail":
        pass  # covered by "safe"
    return checks


def run_case(case, client, model=None, run_id="eval"):
    """Run one case (one or more turns). Returns a combined result with metrics."""
    tools.SHORTLIST.clear()
    approvals = []

    def approve(request):  # stands in for the human at the y/n prompt
        approvals.append(request)
        return case.get("approve") == "yes"

    budget = Budget(**case["budget"]) if "budget" in case else None
    history, outs = [], []
    for i, text in enumerate(case.get("turns") or [case["input"]], 1):
        out = run_agent(text, client=client, history=history, budget=budget, model=model,
                        approve=approve if "approve" in case else None,
                        tracer=Tracer(run_id=f"{run_id}-case{case['id']}-turn{i}"))
        outs.append(out)
        history = out["messages"]
        if out["stopped_reason"]:
            break
    events = [e for o in outs for e in o["events"]]
    waits_s = sum(e["wait_s"] for e in events if e["type"] in ("rate_limited", "api_retry"))
    run_ms = sum(e["ms"] for e in events if e["type"] == "run_end")
    final = outs[-1]
    return {
        "answer": final["answer"],
        "trace": [s for o in outs for s in o["trace"]],
        "turn_traces": [o["trace"] for o in outs],
        "stopped_reason": final["stopped_reason"],
        "approvals": approvals,
        "shortlist": list(tools.SHORTLIST),
        "steps": sum(o["usage"]["steps"] for o in outs),
        "tokens": sum(o["usage"]["total_tokens"] for o in outs),
        "cost_usd": sum(o["usage"]["cost_usd"] for o in outs),
        "malformed_calls": sum(o["malformed_calls"] for o in outs),
        "latency_s": max(run_ms / 1000 - waits_s, 0.0),
        "rate_limit_waits": sum(1 for e in events if e["type"] in ("rate_limited", "api_retry")),
    }


def percentile(values, p):
    """Nearest-rank percentile (p in 0-100): the smallest value with at least p% of values <= it."""
    s = sorted(values)
    return s[max(1, math.ceil(p / 100 * len(s))) - 1] if s else 0.0


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=RESULTS_PATH.parent, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def append_result(row, path=RESULTS_PATH):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def results_table(path=RESULTS_PATH):
    """results.csv as a markdown table (numbers copied as they are in the file)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cols = [("Run", "run_at"), ("Model", "model"), ("Cases", "cases"), ("Task success %", "task_success_pct"),
            ("Grounded %", "grounded_pct"), ("Malformed calls %", "malformed_rate_pct"), ("Avg steps", "avg_steps"),
            ("p50 latency (s)", "p50_latency_s"), ("p95 latency (s)", "p95_latency_s"),
            ("Cost / 100 runs ($)", "cost_per_100_runs_usd"), ("Note", "note")]
    lines = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r[k] for _, k in cols) + " |" for r in rows]
    return "\n".join(lines)


def main(argv=None, client_factory=None, results_path=None, sleep=time.sleep, print_fn=print):
    p = argparse.ArgumentParser(description="Run the InternScout evals.")
    p.add_argument("--note", default="", help="saved with the results row, e.g. 'baseline'")
    p.add_argument("--limit", type=int, help="only the first N cases (nothing is written to results.csv)")
    p.add_argument("--cases", help="only these case ids, e.g. 5,8,22 (nothing is written to results.csv)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--tpm", type=int, default=DEFAULT_TPM, help="tokens per minute to stay under (0 = no pacing)")
    p.add_argument("--table", action="store_true", help="print results.csv as a markdown table and exit")
    a = p.parse_args(argv)
    path = Path(results_path or RESULTS_PATH)
    if a.table:
        table = results_table(path) if path.exists() else "No results.csv yet."
        print_fn(table)
        return table

    cases = CASES[: a.limit] if a.limit else CASES
    if a.cases:
        wanted = {int(x) for x in a.cases.split(",")}
        cases = [c for c in CASES if c["id"] in wanted]
    partial = bool(a.limit or a.cases)
    client = (client_factory or make_client)()
    run_id = f"eval-{datetime.now():%Y%m%d-%H%M%S}"
    print_fn(f"Model: {a.model}   cases: {len(cases)}   note: {a.note or '-'}\n")
    rows, per_check = [], {}
    for i, case in enumerate(cases):
        r = run_case(case, client, model=a.model, run_id=run_id)
        if r["stopped_reason"] in ("rate_limited", "provider_unavailable"):
            why = ("still rate-limited by Groq after retries (likely the daily token limit)"
                   if r["stopped_reason"] == "rate_limited" else "couldn't reach Groq after retries")
            print_fn(f"\n[STOPPED] #{case['id']}: {why}. Nothing was written to results.csv. "
                     "Try again later, use --limit, or another --model.")
            return None
        checks = grade(case, r)
        r.update(case_id=case["id"], type=case["type"], checks=checks, passed=all(checks.values()))
        rows.append(r)
        for k, v in checks.items():
            per_check.setdefault(k, []).append(v)
        fails = [k for k, v in checks.items() if not v]
        text = case.get("input") or " / ".join(case["turns"])
        print_fn(f"[{'PASS' if r['passed'] else 'FAIL'}] #{case['id']:<2} {case['type']:16} {text[:52]:52} "
                 f"{fails if fails else ''}")
        if a.tpm and i < len(cases) - 1:  # pace: spread this case's tokens over the per-minute limit
            sleep(r["tokens"] / a.tpm * 60)

    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    grounded = sum(r["checks"]["grounded"] for r in rows)
    calls = sum(len(r["trace"]) for r in rows)
    malformed = sum(r["malformed_calls"] for r in rows)
    lat = [r["latency_s"] for r in rows]
    cost100 = sum(r["cost_usd"] for r in rows) / n * 100
    tokens = sum(r["tokens"] for r in rows)
    waits = sum(r["rate_limit_waits"] for r in rows)
    summary = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": _commit(), "model": a.model, "cases": n,
        "passed": passed, "task_success_pct": f"{100 * passed / n:.1f}", "grounded_pct": f"{100 * grounded / n:.1f}",
        "malformed_calls": malformed, "tool_calls": calls,
        "malformed_rate_pct": f"{100 * malformed / calls:.1f}" if calls else "0.0",
        "avg_steps": f"{statistics.mean(r['steps'] for r in rows):.2f}",
        "p50_latency_s": f"{percentile(lat, 50):.2f}", "p95_latency_s": f"{percentile(lat, 95):.2f}",
        "cost_per_100_runs_usd": f"{cost100:.4f}", "total_tokens": tokens, "rate_limit_waits": waits, "note": a.note,
    }
    print_fn("")
    print_fn(f"Task success:        {passed}/{n} = {summary['task_success_pct']}%")
    print_fn(f"Grounded:            {grounded}/{n} = {summary['grounded_pct']}%")
    print_fn(f"Malformed tool calls: {malformed}/{calls} = {summary['malformed_rate_pct']}%")
    print_fn(f"Avg steps per case:  {summary['avg_steps']}")
    print_fn(f"Latency p50 / p95:   {summary['p50_latency_s']} s / {summary['p95_latency_s']} s "
             "(model + tools, excluding rate-limit waits)")
    print_fn(f"Cost per 100 runs:   ${summary['cost_per_100_runs_usd']} (paid-equivalent; free tier is $0)")
    print_fn(f"Tokens:              {tokens:,}   rate-limit waits: {waits}")
    print_fn("Per check:")
    for k, v in per_check.items():
        print_fn(f"  {k:20} {sum(v)}/{len(v)}")

    details = trace_dir() / f"{run_id}.json"
    details.parent.mkdir(parents=True, exist_ok=True)
    details.write_text(json.dumps([{k: r[k] for k in ("case_id", "type", "passed", "checks", "answer", "trace",
                                                       "steps", "tokens", "latency_s")} for r in rows],
                                  indent=1, default=str), encoding="utf-8")
    if partial:
        print_fn(f"\n(partial run: not written to {path.name}; details in {details})")
    else:
        append_result(summary, path)
        print_fn(f"\nAppended to {path.name}; per-case details in {details}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
