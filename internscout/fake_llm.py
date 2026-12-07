"""A fake LLM client for tests: same shape as the OpenAI/Groq client, but no network.

You give it a script: one entry per model call, in order.
  - a string            -> the model answers with that text (no tool calls)
  - a list of (name, args) pairs -> the model asks for those tool calls

    fake = FakeLLM([
        [("search_internships", {"keyword": "AI"})],   # step 1: call a tool
        "There are 42 AI internships.",                 # step 2: final answer
    ])
    run_agent("How many AI internships?", client=fake)

`fake.requests` keeps every request the agent sent, so tests can check the messages.
Every reply reports `usage` tokens (default 100 prompt + 20 completion) so budgets can be tested.
Arguments can also be a raw string, to simulate a model sending broken JSON.
An exception in the script is raised instead of replying, e.g. FakeRateLimitError() for a 429.
"""
import json
from dataclasses import dataclass, field
from types import SimpleNamespace


class FakeToolValidationError(Exception):
    """Looks like Groq's 400 when a tool call doesn't match the schema (e.g. null for an optional field)."""
    status_code = 400

    def __init__(self, tool="search_internships"):
        super().__init__(f"Error code: 400 - Tool call validation failed: tool call validation failed: "
                         f"parameters for tool {tool} did not match schema: errors: "
                         f"[`/keyword`: expected string, but got null]")


class FakeRateLimitError(Exception):
    """Looks like openai.RateLimitError to our code: status_code 429 and optional retry-after header."""
    status_code = 429

    def __init__(self, retry_after=None):
        super().__init__("Error code: 429 - Rate limit reached (fake)")
        headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=429, headers=headers)


@dataclass
class _Function:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _Function
    type: str = "function"

    def model_dump(self):  # the real SDK objects are pydantic models with this method
        return {"id": self.id, "type": self.type,
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


@dataclass
class _Message:
    content: str | None = None
    tool_calls: list | None = None
    role: str = "assistant"


@dataclass
class _Choice:
    message: _Message
    finish_reason: str = "stop"


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class _Response:
    choices: list
    usage: _Usage = field(default_factory=_Usage)
    model: str = "fake-llm"


class FakeLLM:
    def __init__(self, script, usage=(100, 20)):
        self.script = list(script)
        self.usage = usage
        self.requests = []
        self.chat = self  # so `client.chat.completions.create(...)` works
        self.completions = self

    def create(self, **kwargs):
        # snapshot: the agent keeps appending to the same list after this call
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        if not self.script:
            raise AssertionError("FakeLLM ran out of scripted replies")
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        usage = _Usage(self.usage[0], self.usage[1], sum(self.usage))
        if isinstance(step, str):
            return _Response([_Choice(_Message(content=step))], usage)
        calls = [_ToolCall(id=f"call_{len(self.requests)}_{i}",
                           function=_Function(name, args if isinstance(args, str) else json.dumps(args)))
                 for i, (name, args) in enumerate(step)]
        return _Response([_Choice(_Message(content=None, tool_calls=calls), finish_reason="tool_calls")], usage)
