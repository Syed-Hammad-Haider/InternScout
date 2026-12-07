"""A tool-calling agent loop written from scratch (no framework).

user message -> model -> (tool calls? run them, send results back, repeat) -> final answer.
Every step goes into `trace` so we can debug and evaluate it.

Each run has a Budget: max steps, max tokens and max cost. When one is used up the
agent stops cleanly with a short message and `stopped_reason`, instead of running on.

Saving to the shortlist asks you y/n in the terminal first (approval.py); nothing is auto-approved.
Every model call and tool call is also logged to traces/<run_id>.jsonl (see tracing.py).

Run:  put GROQ_API_KEY in .env (see .env.example), then
      python -m internscout.agent "Newest remote AI internships?"
      python -m internscout.agent --trace "AI internships in Texas"     (print the trace too)
      python -m internscout.agent --max-tokens 4000 "How many quant internships?"
Tests pass a fake client instead (internscout/fake_llm.py), so they never call the network.
"""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

from .approval import terminal_approve
from .reliability import ProviderUnavailable, RateLimited, call_with_backoff, provider_rejected_tool_call
from .tools import TOOL_SCHEMAS, call_tool
from .tracing import Tracer, format_trace

SYSTEM = (
    "You are InternScout, helping a student find Summer 2027 US internships. "
    "Always use search_internships to answer; only mention companies and roles that appear in tool results. "
    "For how-many questions, report the exact 'total' from the tool. Never invent listings or numbers. "
    "When the user asks whether a listing fits them, call score_fit and explain its score, matched and missing "
    "skills; never make up or adjust a fit score. "
    "Only add to the shortlist after the user explicitly confirms a specific listing. "
    "If a request is not about internships, say briefly that you only help with internship search."
)
MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-120b")

# USD per 1M tokens (input, output): Groq on-demand prices from console.groq.com/docs/models (Dec 2026).
# On the free tier you pay nothing, but tracking the paid-equivalent cost shows what a run would cost.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}
FALLBACK_PRICE = max(PRICES.values())  # unknown model: assume the priciest, so budgets stay safe


@dataclass
class Budget:
    """Limits for one run. Checked after every model call, so a run can go over by at most one call."""
    max_steps: int = 6           # model calls; stops a model that loops forever
    max_tokens: int = 12_000     # prompt + completion tokens over the whole run
    max_cost_usd: float = 0.01   # paid-equivalent cost over the whole run


MAX_STEPS = Budget().max_steps


def cost_usd(model, prompt_tokens, completion_tokens):
    price_in, price_out = PRICES.get(model, FALLBACK_PRICE)
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


@dataclass
class Usage:
    model: str = MODEL
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self):
        return cost_usd(self.model, self.prompt_tokens, self.completion_tokens)

    def add(self, resp):
        """Count one model call. Returns this call's (prompt_tokens, completion_tokens)."""
        self.steps += 1
        u = getattr(resp, "usage", None)  # some providers omit usage; count it as 0
        p, c = getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0
        self.prompt_tokens += p
        self.completion_tokens += c
        return p, c

    def over(self, budget):
        """Name of the first limit that is used up, or None."""
        if self.total_tokens >= budget.max_tokens:
            return "max_tokens"
        if self.cost_usd >= budget.max_cost_usd:
            return "max_cost"
        return None

    def as_dict(self):
        return {"steps": self.steps, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "total_tokens": self.total_tokens,
                "cost_usd": round(self.cost_usd, 6)}


STOP_MESSAGES = {
    "max_steps": "I stopped because this request took too many steps ({steps}). Try a simpler or more specific question.",
    "max_tokens": "I stopped because this request used its token budget ({total_tokens:,} tokens). Try a narrower question.",
    "max_cost": "I stopped because this request reached its cost limit (${cost_usd:.4f}). Try a narrower question.",
    "rate_limited": "Groq's rate limit is still being hit after {tries} tries. Please wait a minute and ask again.",
    "provider_unavailable": "I couldn't reach the model after {tries} tries (connection or server error). "
                            "Please check your connection and try again.",
}


def make_client():
    """The real Groq client. Imported here (not at the top) so tests never need it."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # reads GROQ_API_KEY from .env if present
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and put your Groq key in it.")
    # Groq speaks the OpenAI API format, so the same SDK works for both.
    # max_retries=0: the SDK would otherwise retry 429s silently; we do it ourselves so it's traced
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1",
                  max_retries=0, timeout=60)


def run_agent(user_msg, client=None, history=None, budget=None, model=None, tracer=None, approve=None):
    """`approve(request) -> bool` is asked before any side effect (approval.py). None = always refuse."""
    client = client or make_client()
    budget = budget or Budget()
    usage = Usage(model=model or MODEL)
    tracer = tracer or Tracer()
    messages = [{"role": "system", "content": SYSTEM}] + (history or []) + [{"role": "user", "content": user_msg}]
    trace = []  # tool steps with full results (the evals grade these)
    run_t0 = time.perf_counter()
    tracer.log("run_start", question=user_msg, model=usage.model, budget=asdict(budget), history_messages=len(history or []))

    def finish(answer, stopped_reason=None):
        out = {"answer": answer, "trace": trace, "stopped_reason": stopped_reason, "usage": usage.as_dict(),
               "malformed_calls": sum(s["malformed"] for s in trace)}
        tracer.log("run_end", stopped_reason=stopped_reason, usage=out["usage"], malformed_calls=out["malformed_calls"],
                   answer_chars=len(answer), ms=_ms(run_t0))
        messages.append({"role": "assistant", "content": answer})
        # `messages` (minus the system prompt) is the conversation so far: pass it back as `history`
        return {**out, "trace_path": str(tracer.path), "events": tracer.events, "messages": messages[1:]}

    def stop(reason):
        return finish(STOP_MESSAGES[reason].format(**usage.as_dict()), stopped_reason=reason)

    for _ in range(budget.max_steps):
        t0 = time.perf_counter()
        try:  # a 429 from Groq means wait and try again (reliability.call_with_backoff)
            resp = call_with_backoff(
                lambda: client.chat.completions.create(model=usage.model, messages=messages, tools=TOOL_SCHEMAS,
                                                       temperature=0),
                on_wait=lambda attempt, wait, why: tracer.log("rate_limited" if why == "rate_limited" else "api_retry",
                                                              step=usage.steps + 1, attempt=attempt,
                                                              wait_s=round(wait, 2), reason=why),
                sleep=_sleep)
        except RateLimited as e:
            return finish(STOP_MESSAGES["rate_limited"].format(tries=e.tries), stopped_reason="rate_limited")
        except ProviderUnavailable as e:
            return finish(STOP_MESSAGES["provider_unavailable"].format(tries=e.tries),
                          stopped_reason="provider_unavailable")
        except Exception as e:
            rejected = provider_rejected_tool_call(e)
            if rejected is None:
                raise
            # Groq refused the model's tool call (it didn't match the schema). Like any bad tool call:
            # count it as malformed, tell the model what was wrong, and let it try again. It uses a step.
            name, detail = rejected
            usage.steps += 1
            err = (f"Your {name} call was rejected before it ran: {detail[:400]}. "
                   "Leave out optional arguments you don't need instead of sending null, and call again.")
            trace.append({"tool": name, "args": None, "result": {"error": err}, "malformed": True, "ms": _ms(t0),
                          "result_chars": len(err), "attempts": 0, "approved": None})
            tracer.log("tool", step=usage.steps, tool=name, args=None, result_chars=len(err), ms=_ms(t0),
                       malformed=True, attempts=0, retry_errors=[], error=err, rejected_by="provider")
            messages.append({"role": "user", "content": f"[tool error] {err}"})
            continue
        p_tok, c_tok = usage.add(resp)
        msg = resp.choices[0].message
        tracer.log("model", step=usage.steps, ms=_ms(t0), prompt_tokens=p_tok, completion_tokens=c_tok,
                   cost_usd=round(cost_usd(usage.model, p_tok, c_tok), 8),
                   tool_calls=[tc.function.name for tc in msg.tool_calls or []], answer_chars=len(msg.content or ""))
        if not msg.tool_calls:  # the model is done and answers in text: keep the answer even if at the limit
            return finish(msg.content or "")
        if reason := usage.over(budget):  # out of budget: don't run more tools or call the model again
            return stop(reason)
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            name = tc.function.name
            t0 = time.perf_counter()
            # validates the arguments first (bad ones come back as an error, not a crash), asks the
            # human if the tool needs approval, then runs it with a timeout and one retry
            o = call_tool(name, tc.function.arguments, approve=approve)
            ms = _ms(t0)
            if o.approved is not None:  # a human was asked (or no one could be): record their answer
                tracer.log("approval", step=usage.steps, tool=name, args=o.args, approved=o.approved)
            content = json.dumps(o.result, default=str)
            step = {"tool": name, "args": o.args, "result": o.result, "malformed": o.malformed,
                    "ms": ms, "result_chars": len(content), "attempts": o.attempts, "approved": o.approved}
            trace.append(step)
            tracer.log("tool", step=usage.steps, tool=name, args=o.args, result_chars=len(content), ms=ms,
                       malformed=o.malformed, attempts=o.attempts, retry_errors=list(o.errors),
                       error=o.result.get("error") if isinstance(o.result, dict) else None)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
    return stop("max_steps")


_sleep = time.sleep  # tests replace this so backoff doesn't really wait


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 2)


def main(argv=None):
    p = argparse.ArgumentParser(description="Ask InternScout a question.")
    p.add_argument("question", nargs="*")
    p.add_argument("--max-steps", type=int, default=Budget.max_steps)
    p.add_argument("--max-tokens", type=int, default=Budget.max_tokens)
    p.add_argument("--max-cost", type=float, default=Budget.max_cost_usd, help="USD per run")
    p.add_argument("--trace", action="store_true", help="print every step (also saved to traces/)")
    a = p.parse_args(argv)
    out = run_agent(" ".join(a.question) or "Show me the newest AI engineer internships",
                    budget=Budget(a.max_steps, a.max_tokens, a.max_cost), approve=terminal_approve)
    if a.trace:
        print(format_trace(out["events"]) + "\n")
    print("AGENT:", out["answer"])
    u = out["usage"]
    print(f"(steps {u['steps']}, tokens {u['total_tokens']:,}, cost ${u['cost_usd']:.5f}, "
          f"malformed calls {out['malformed_calls']}, stopped: {out['stopped_reason'] or 'no'})")
    print(f"(trace: {out['trace_path']})")


if __name__ == "__main__":
    main()
