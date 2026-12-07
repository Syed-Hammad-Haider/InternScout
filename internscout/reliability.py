"""Errors and retries.

Tools: a tool that raises an exception or runs longer than TOOL_TIMEOUT_S is tried once
more. If it fails again, the model gets a polite error message instead of the app crashing.
Invalid arguments are NOT retried here: retrying the same bad input can't help, so the
model gets the validation error and has to fix the call itself (see tools.call_tool).

Groq 429 (rate limit), dropped connections, timeouts and 5xx server errors: wait and try
again, up to RATE_LIMIT_TRIES calls in total. The wait
is Groq's `retry-after` header when it sends one, otherwise 2s, 4s, 8s, ... plus a little
random jitter, capped at MAX_WAIT_S.
"""
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

TOOL_TIMEOUT_S = 5.0
TOOL_ATTEMPTS = 2           # first try + one retry
RATE_LIMIT_TRIES = 5
BASE_WAIT_S = 2.0
MAX_WAIT_S = 60.0

# A Python thread can't be killed, so a timed-out tool keeps running in the background;
# the pool just stops waiting for it. Fine for our in-memory tools.
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")


class ToolTimeout(Exception):
    pass


class RateLimited(Exception):
    """Still rate-limited after every retry."""

    def __init__(self, tries):
        super().__init__(f"rate limited after {tries} tries")
        self.tries = tries


class ProviderUnavailable(Exception):
    """Connection errors, timeouts or 5xx from the LLM provider after every retry."""

    def __init__(self, tries, cause):
        super().__init__(f"LLM provider unavailable after {tries} tries: {type(cause).__name__}")
        self.tries = tries


def run_with_timeout(fn, kwargs, timeout):
    future = _pool.submit(fn, **kwargs)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        raise ToolTimeout(f"timed out after {timeout:g}s") from None


def run_tool_with_retry(name, fn, kwargs, timeout=None, attempts=None):
    """Returns (result, attempts_used, errors). Never raises for a failing tool."""
    timeout = TOOL_TIMEOUT_S if timeout is None else timeout
    attempts = TOOL_ATTEMPTS if attempts is None else attempts
    errors = []
    for attempt in range(1, attempts + 1):
        try:
            return run_with_timeout(fn, kwargs, timeout), attempt, errors
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
    msg = (f"The {name} tool is not working right now (tried {attempts} times; last error: {errors[-1]}). "
           "Tell the user it is temporarily unavailable instead of guessing an answer.")
    return {"error": msg}, attempts, errors


def status_code(exc):
    """HTTP status of an API error (openai.RateLimitError has .status_code == 429)."""
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)


def provider_rejected_tool_call(exc):
    """Groq checks tool calls against our JSON schema itself and answers 400 when they don't
    match (e.g. the model sent null for an optional field). That is a malformed tool call by
    the model, not a crash: returns (tool_name, message), or None for any other error."""
    text = str(exc)
    if status_code(exc) != 400 or not re.search(r"tool call validation failed|tool_use_failed", text, re.I):
        return None
    m = re.search(r"for tool ([A-Za-z_][\w-]*)", text)
    return (m.group(1) if m else "unknown"), text


def retry_after_s(exc):
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def backoff_wait(attempt, exc=None):
    """Seconds to wait before retry number `attempt` (1, 2, ...)."""
    server = retry_after_s(exc) if exc is not None else None
    if server is not None:
        return min(server, MAX_WAIT_S)
    wait = BASE_WAIT_S * 2 ** (attempt - 1)
    return min(wait + random.uniform(0, wait * 0.25), MAX_WAIT_S)


TRANSIENT_ERRORS = ("APIConnectionError", "APITimeoutError")  # openai SDK names (no import needed)


def is_transient(exc):
    """A dropped connection, a timeout or a server error (5xx): worth waiting and trying again."""
    code = status_code(exc)
    if isinstance(code, int) and code >= 500:
        return True
    return type(exc).__name__ in TRANSIENT_ERRORS or isinstance(exc, (ConnectionError, TimeoutError))


def call_with_backoff(fn, on_wait=None, sleep=time.sleep, tries=None):
    """Call fn(). On a 429, a dropped connection, a timeout or a 5xx: wait and try again.
    Other errors (bad key, bad request...) are raised unchanged, since retrying can't fix them."""
    tries = RATE_LIMIT_TRIES if tries is None else tries
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            limited = status_code(e) == 429
            if not limited and not is_transient(e):
                raise
            if attempt == tries:
                raise (RateLimited(tries) if limited else ProviderUnavailable(tries, e)) from e
            wait = backoff_wait(attempt, e)
            if on_wait:
                on_wait(attempt, wait, "rate_limited" if limited else type(e).__name__)
            sleep(wait)
