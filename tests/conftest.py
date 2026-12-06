"""Shared test setup. Rules for every test:
1. No network: any attempt to open a socket fails the test.
2. Fresh state: the in-memory shortlist is emptied and no real API key is visible.
3. Traces go to a temporary folder, never the repo's traces/.
4. Nothing may wait for keyboard input: an unexpected input() fails the test.
"""
import builtins
import socket

import pytest

from internscout import tools


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("Tests must not use the network (use FakeLLM instead)")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def no_keyboard(monkeypatch):
    # pytest.fail raises a BaseException, so `except Exception` in the code can't hide it
    monkeypatch.setattr(builtins, "input", lambda *a: pytest.fail("unexpected input() prompt in a test"))


@pytest.fixture(autouse=True)
def trace_tmp(monkeypatch, tmp_path):
    d = tmp_path / "traces"
    monkeypatch.setenv("INTERNSCOUT_TRACE_DIR", str(d))
    return d


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    tools.SHORTLIST.clear()
    yield
    tools.SHORTLIST.clear()
