"""Shared test setup. Rules for every test:
1. No network: connecting anywhere except this machine (127.0.0.1 / ::1) fails the test.
   Loopback is allowed because the Windows asyncio event loop talks to itself over it.
2. Fresh state: the in-memory shortlist is emptied and no real API key is visible.
3. Traces go to a temporary folder, never the repo's traces/.
4. Nothing may wait for keyboard input: an unexpected input() fails the test.
"""
import builtins
import socket

import pytest

from internscout import tools


LOOPBACK = {"127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    real_connect = socket.socket.connect

    def refuse(*args, **kwargs):
        raise RuntimeError("Tests must not use the network (use FakeLLM instead)")

    def connect(self, address):
        if isinstance(address, tuple) and address[0] in LOOPBACK:
            return real_connect(self, address)
        refuse()
    monkeypatch.setattr(socket.socket, "connect", connect)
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
