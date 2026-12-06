"""A tool-calling agent loop written from scratch (no framework).

user message -> model -> (tool calls? run them, send results back, repeat) -> final answer.
Every step goes into `trace` so we can debug and evaluate it.

Each run has a Budget: max steps, max tokens and max cost. When one is used up the
agent stops cleanly with a short message and `stopped_reason`, instead of running on.

Run:  put GROQ_API_KEY in .env (see .env.example), then
      python -m internscout.agent "Newest remote AI internships?"
      python -m internscout.agent --max-tokens 4000 "How many quant internships?"
Tests pass a fake client instead (internscout/fake_llm.py), so they never call the network.
"""
import argparse
import json
import os
from dataclasses import dataclass

from .tools import TOOL_SCHEMAS, call_tool

SYSTEM = (
    "You are InternScout, helping a student find Summer 2027 US internships. "
    "Always use search_internships to answer; only mention companies and roles that appear in tool results. "
    "For how-many questions, report the exact 'total' from the tool. Never invent listings or numbers. "
    "Only add to the shortlist after the user explicitly confirms a specific listing. "
    "If a request is not about internships, say briefly that you only help with internship search."
)
MODEL = os.getenv("AGENT_MODEL", "llama-3.3-70b-versatile")

# USD per 1M tokens (input, output), from Groq's paid on-demand pricing; check groq.com/pricing.
# On the free tier you pay nothing, but tracking the paid-equivalent cost shows what a run would cost.
PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}
FALLBACK_PRICE = PRICES["llama-3.3-70b-versatile"]  # unknown model: assume the pricier one


@dataclass
class Budget:
    """Limits for one run. Checked after every model call, so a run can go over by at most one call."""
    max_steps: int = 6           # model calls; stops a model that loops forever
    max_tokens: int = 12_000     # prompt + completion tokens over the whole run
    max_cost_usd: float = 0.01   # paid-equivalent cost over the whole run


MAX_STEPS = Budget().max_steps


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
        price_in, price_out = PRICES.get(self.model, FALLBACK_PRICE)
        return (self.prompt_tokens * price_in + self.completion_tokens * price_out) / 1_000_000

    def add(self, resp):
        self.steps += 1
        u = getattr(resp, "usage", None)  # some providers omit usage; count it as 0
        self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(u, "completion_tokens", 0) or 0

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
}


def make_client():
    """The real Groq client. Imported here (not at the top) so tests never need it."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # reads GROQ_API_KEY from .env if present
    # Groq speaks the OpenAI API format, so the same SDK works for both.
    return OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")


def run_agent(user_msg, client=None, history=None, budget=None, model=None):
    client = client or make_client()
    budget = budget or Budget()
    usage = Usage(model=model or MODEL)
    messages = [{"role": "system", "content": SYSTEM}] + (history or []) + [{"role": "user", "content": user_msg}]
    trace = []

    def finish(answer, stopped_reason=None):
        return {"answer": answer, "trace": trace, "stopped_reason": stopped_reason, "usage": usage.as_dict(),
                "malformed_calls": sum(s["malformed"] for s in trace)}

    def stop(reason):
        return finish(STOP_MESSAGES[reason].format(**usage.as_dict()), stopped_reason=reason)

    for _ in range(budget.max_steps):
        resp = client.chat.completions.create(model=usage.model, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        usage.add(resp)
        msg = resp.choices[0].message
        if not msg.tool_calls:  # the model is done and answers in text: keep the answer even if at the limit
            return finish(msg.content or "")
        if reason := usage.over(budget):  # out of budget: don't run more tools or call the model again
            return stop(reason)
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            name = tc.function.name
            try:  # validates the arguments first; bad ones come back as an error, not a crash
                args, result, malformed = call_tool(name, tc.function.arguments)
            except Exception as e:  # the tool itself failed (retries come in a later step)
                args, result, malformed = tc.function.arguments, {"error": f"{name} failed: {e}"}, False
            trace.append({"tool": name, "args": args, "result": result, "malformed": malformed})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    return stop("max_steps")


def main(argv=None):
    p = argparse.ArgumentParser(description="Ask InternScout a question.")
    p.add_argument("question", nargs="*")
    p.add_argument("--max-steps", type=int, default=Budget.max_steps)
    p.add_argument("--max-tokens", type=int, default=Budget.max_tokens)
    p.add_argument("--max-cost", type=float, default=Budget.max_cost_usd, help="USD per run")
    a = p.parse_args(argv)
    out = run_agent(" ".join(a.question) or "Show me the newest AI engineer internships",
                    budget=Budget(a.max_steps, a.max_tokens, a.max_cost))
    for step in out["trace"]:
        flag = "  [MALFORMED]" if step["malformed"] else ""
        print(f"-> {step['tool']}({step['args']}) = {json.dumps(step['result'])[:300]}{flag}")
    print("\nAGENT:", out["answer"])
    u = out["usage"]
    print(f"(steps {u['steps']}, tokens {u['total_tokens']:,}, cost ${u['cost_usd']:.5f}, "
          f"malformed calls {out['malformed_calls']}, stopped: {out['stopped_reason'] or 'no'})")


if __name__ == "__main__":
    main()
