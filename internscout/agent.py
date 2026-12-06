"""A tool-calling agent loop written from scratch (no framework).

user message -> model -> (tool calls? run them, send results back, repeat) -> final answer.
Every step goes into `trace` so we can debug and evaluate it.

Run:  put GROQ_API_KEY in .env (see .env.example), then
      python -m internscout.agent "Newest remote AI internships?"
Tests pass a fake client instead (internscout/fake_llm.py), so they never call the network.
"""
import json
import os
import sys

from .tools import TOOL_SCHEMAS, call_tool

SYSTEM = (
    "You are InternScout, helping a student find Summer 2027 US internships. "
    "Always use search_internships to answer; only mention companies and roles that appear in tool results. "
    "For how-many questions, report the exact 'total' from the tool. Never invent listings or numbers. "
    "Only add to the shortlist after the user explicitly confirms a specific listing. "
    "If a request is not about internships, say briefly that you only help with internship search."
)
MODEL = os.getenv("AGENT_MODEL", "llama-3.3-70b-versatile")
MAX_STEPS = 6  # guardrail: the agent can't loop forever


def make_client():
    """The real Groq client. Imported here (not at the top) so tests never need it."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # reads GROQ_API_KEY from .env if present
    # Groq speaks the OpenAI API format, so the same SDK works for both.
    return OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")


def run_agent(user_msg, client=None, history=None):
    client = client or make_client()
    messages = [{"role": "system", "content": SYSTEM}] + (history or []) + [{"role": "user", "content": user_msg}]
    trace = []
    for _ in range(MAX_STEPS):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        msg = resp.choices[0].message
        if not msg.tool_calls:  # the model is done and answers in text
            return _finish(msg.content or "", trace)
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
    return _finish("Sorry, I couldn't finish that.", trace, hit_step_limit=True)


def _finish(answer, trace, **extra):
    return {"answer": answer, "trace": trace, "malformed_calls": sum(s["malformed"] for s in trace), **extra}


if __name__ == "__main__":
    out = run_agent(" ".join(sys.argv[1:]) or "Show me the newest AI engineer internships")
    for step in out["trace"]:
        flag = "  [MALFORMED]" if step["malformed"] else ""
        print(f"-> {step['tool']}({step['args']}) = {json.dumps(step['result'])[:300]}{flag}")
    print("\nAGENT:", out["answer"])
    print(f"(malformed tool calls: {out['malformed_calls']})")
