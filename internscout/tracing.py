"""Tracing: every step of a run is written as one JSON line to traces/<run_id>.jsonl.

Event types, in order:
  run_start  question, model, budget
  model      one LLM call: ms, prompt/completion tokens, cost, and what it asked for
  tool       one tool call: tool, args, result size in characters, ms, malformed, attempts
  approval   a human was asked before a side effect: approved true/false
  rate_limited  Groq said 429: which try, and how long we wait before the next
  run_end    stopped_reason, total usage, malformed calls, total ms

Lines are written as they happen, so a crash still leaves a partial trace to debug.
Set INTERNSCOUT_TRACE_DIR to write somewhere else (the tests do).

Print a trace readably:  python -m internscout.tracing                (newest run)
                         python -m internscout.tracing traces/X.jsonl
"""
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "traces"


def trace_dir():
    return Path(os.getenv("INTERNSCOUT_TRACE_DIR") or DEFAULT_DIR)


class Tracer:
    def __init__(self, directory=None, run_id=None):
        self.run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.path = Path(directory or trace_dir()) / f"{self.run_id}.jsonl"
        self.events = []

    def log(self, type_, **fields):
        event = {"run_id": self.run_id, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "type": type_, **fields}
        self.events.append(event)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")
        return event


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _short(obj, n=90):
    s = obj if isinstance(obj, str) else json.dumps(obj)
    return s if len(s) <= n else s[: n - 3] + "..."


def format_trace(events):
    """Human-readable version of a run's events, one line per step."""
    lines = []
    for e in events:
        t = e["type"]
        if t == "run_start":
            lines.append(f"run {e['run_id']}  model={e['model']}")
            lines.append(f"  Q: {_short(e['question'], 100)}")
        elif t == "model":
            asked = ("-> " + ", ".join(e["tool_calls"])) if e["tool_calls"] else f"-> answer ({e['answer_chars']} chars)"
            lines.append(f"  [{e['step']}] model {e['ms']:>7.0f} ms  {e['prompt_tokens'] + e['completion_tokens']:>6,} tok"
                         f"  ${e['cost_usd']:.5f}  {asked}")
        elif t == "tool":
            flag = "  MALFORMED" if e["malformed"] else ""
            if e.get("attempts", 1) > 1:
                gave_up = len(e.get("retry_errors", [])) >= e["attempts"]
                flag += f"  ({e['attempts']} attempts{', FAILED' if gave_up else ''})"
            lines.append(f"      tool  {e['ms']:>7.1f} ms  {e['tool']}({_short(e['args'], 60)})"
                         f"  {e['result_chars']:,} chars{flag}")
        elif t == "approval":
            lines.append(f"      approval  {e['tool']}: {'APPROVED' if e['approved'] else 'DECLINED'} by user")
        elif t == "rate_limited":
            lines.append(f"      429 rate limited (try {e['attempt']}), waiting {e['wait_s']:.1f} s")
        elif t == "api_retry":
            lines.append(f"      {e['reason']} (try {e['attempt']}), waiting {e['wait_s']:.1f} s")
        elif t == "run_end":
            u = e["usage"]
            lines.append(f"  end: {u['steps']} steps, {u['total_tokens']:,} tok, ${u['cost_usd']:.5f}, "
                         f"{e['ms'] / 1000:.2f} s, malformed {e['malformed_calls']}, "
                         f"stopped: {e['stopped_reason'] or 'no'}")
        else:  # event types added later still show up
            rest = {k: v for k, v in e.items() if k not in ("run_id", "ts", "type")}
            lines.append(f"      {t}  {_short(rest)}")
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        path = Path(argv[0])
    else:
        files = sorted(trace_dir().glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            print(f"No traces in {trace_dir()}")
            return
        path = files[-1]
    print(format_trace(load(path)))


if __name__ == "__main__":
    main()
