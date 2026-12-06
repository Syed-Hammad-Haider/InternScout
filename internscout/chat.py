"""Multi-turn chat in the terminal.

    python -m internscout.chat            (add --trace to see every step)

Each message you type is one agent run. The conversation (including earlier tool results)
is passed back in as history, so follow-ups like "save the second one" work. Only the
last MAX_TURNS turns are kept, to stay inside Groq's free-tier token limits.
Budgets, retries and tracing apply to every turn; saving to the shortlist asks you y/n.
"""
import argparse
import sys
import uuid
from datetime import datetime

from . import tools
from .agent import MODEL, Budget, make_client, run_agent
from .approval import terminal_approve
from .tracing import Tracer, format_trace

MAX_TURNS = 6
HELP = ("Commands: /help  /reset (forget the conversation)  /shortlist  /trace (show steps on/off)  /quit\n"
        "Try: 'remote AI internships', then 'tell me more about the first one', then 'save it'.")


def trim_history(messages, max_turns=MAX_TURNS):
    """Keep the last `max_turns` user turns. Cuts only at a user message, so a tool call is
    never separated from its result (the API rejects a tool result without its call)."""
    user_idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(user_idx) <= max_turns:
        return messages
    return messages[user_idx[-max_turns]:]


class ChatSession:
    def __init__(self, client, approve, budget=None, model=None, max_turns=MAX_TURNS):
        self.client, self.approve, self.budget, self.model = client, approve, budget, model
        self.max_turns = max_turns
        self.history = []
        self.turn = 0
        self.session_id = f"{datetime.now():%Y%m%d-%H%M%S}-chat-{uuid.uuid4().hex[:4]}"

    def ask(self, text):
        self.turn += 1
        out = run_agent(text, client=self.client, history=self.history, budget=self.budget, model=self.model,
                        approve=self.approve, tracer=Tracer(run_id=f"{self.session_id}-turn{self.turn}"))
        self.history = trim_history(out["messages"], self.max_turns)
        return out

    def reset(self):
        self.history = []


def format_shortlist():
    if not tools.SHORTLIST:
        return "Your shortlist is empty."
    lines = ["Your shortlist:"]
    for i, s in enumerate(tools.SHORTLIST, 1):
        l = tools.BY_ID[s["id"]]
        lines.append(f"  {i}. {l['company_name']}: {l['title']}  ({s['note']})\n     {l['url']}")
    return "\n".join(lines)


def main(argv=None, input_fn=None, print_fn=None, client=None):
    input_fn = input_fn or input
    print_fn = print_fn or print
    p = argparse.ArgumentParser(description="Chat with InternScout.")
    p.add_argument("--trace", action="store_true", help="print every step of each turn")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS, help="turns of history to keep")
    p.add_argument("--max-steps", type=int, default=Budget.max_steps)
    p.add_argument("--max-tokens", type=int, default=Budget.max_tokens)
    p.add_argument("--max-cost", type=float, default=Budget.max_cost_usd, help="USD per turn")
    a = p.parse_args(argv)

    try:
        client = client or make_client()
    except RuntimeError as e:
        print_fn(str(e))
        return 1
    session = ChatSession(client, approve=lambda req: terminal_approve(req, input_fn, print_fn),
                          budget=Budget(a.max_steps, a.max_tokens, a.max_cost), max_turns=a.max_turns)
    show_trace = a.trace
    print_fn(f"InternScout chat ({MODEL}). Ask about Summer 2027 US internships. /help for commands.")

    while True:
        try:
            text = input_fn("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("\nBye.")
            return 0
        if not text:
            continue
        cmd = text.lower()
        if cmd in ("/quit", "/exit", "quit", "exit"):
            print_fn("Bye.")
            return 0
        if cmd == "/help":
            print_fn(HELP)
            continue
        if cmd == "/reset":
            session.reset()
            print_fn("Conversation cleared (your shortlist is kept).")
            continue
        if cmd == "/shortlist":
            print_fn(format_shortlist())
            continue
        if cmd == "/trace":
            show_trace = not show_trace
            print_fn(f"Trace {'on' if show_trace else 'off'}.")
            continue
        if cmd.startswith("/"):
            print_fn(f"Unknown command {text}. {HELP}")
            continue

        try:
            out = session.ask(text)
        except Exception as e:  # e.g. network down or bad key: report it and keep the chat alive
            print_fn(f"[error] {type(e).__name__}: {e}")
            continue
        if show_trace:
            print_fn(format_trace(out["events"]))
        print_fn(f"\nscout> {out['answer']}")
        u = out["usage"]
        print_fn(f"       ({u['steps']} steps, {u['total_tokens']:,} tokens, ${u['cost_usd']:.5f}"
                 f"{', stopped: ' + out['stopped_reason'] if out['stopped_reason'] else ''})")


if __name__ == "__main__":
    sys.exit(main())
