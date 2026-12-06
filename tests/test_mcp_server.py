"""MCP server: lists the same tools as the agent, validates the same way, and asks before saving."""
import os
import sys
from pathlib import Path

import anyio
import pytest

mcp = pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.types import ElicitResult  # noqa: E402

from internscout import tools  # noqa: E402
from internscout.mcp_server import server  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"search_internships", "get_listing", "score_fit", "add_to_shortlist"}
LISTING = tools.LISTINGS[0]
SAVE = {"listing_id": LISTING["id"], "note": "via MCP", "confirmed": True}


def run(coro_fn, **client_kwargs):
    """Connect an in-process MCP client to the server and run coro_fn(client)."""
    async def main():
        async with Client(server, **client_kwargs) as c:
            return await coro_fn(c)
    return anyio.run(main)


def user_says(action, save=None, seen=None):
    async def callback(context, params):
        if seen is not None:
            seen.append(params.message)
        return ElicitResult(action=action, content=None if save is None else {"save": save})
    return callback


def text(result):
    return " ".join(getattr(c, "text", "") for c in result.content)


# ---- listing --------------------------------------------------------------------------------------

def test_lists_the_same_tools_as_the_agent():
    async def go(c):
        return (await c.list_tools()).tools
    listed = run(go)
    assert {t.name for t in listed} == EXPECTED == set(tools.TOOLS)
    by_name = {t.name: t for t in listed}
    for s in tools.TOOL_SCHEMAS:
        fn = s["function"]
        t = by_name[fn["name"]]
        assert t.description == fn["description"]
        assert set(t.input_schema["properties"]) == set(fn["parameters"]["properties"])
        assert set(t.input_schema.get("required", [])) == set(fn["parameters"].get("required", []))


def test_read_only_tools_are_marked_read_only():
    async def go(c):
        return {t.name: t.annotations for t in (await c.list_tools()).tools}
    ann = run(go)
    assert all(ann[n].read_only_hint for n in ["search_internships", "get_listing", "score_fit"])
    assert ann["add_to_shortlist"].read_only_hint is False


def test_stdio_subprocess_lists_its_tools():
    """Start `python -m internscout.mcp_server` the way Claude Desktop does and list its tools."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "internscout.mcp_server"],
                                   env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=str(ROOT))

    async def main():
        with anyio.fail_after(60):
            async with Client(params) as c:
                return {t.name for t in (await c.list_tools()).tools}
    assert anyio.run(main) == EXPECTED


# ---- calling ---------------------------------------------------------------------------------------

def test_search_gives_the_same_answer_as_the_tool():
    async def go(c):
        return await c.call_tool("search_internships", {"keyword": "AI", "location": "Texas", "limit": 3})
    r = run(go)
    assert not r.is_error
    total = tools.search_internships(keyword="AI", location="Texas")["total"]
    assert f'"total": {total}' in text(r)


def test_score_fit_over_mcp():
    async def go(c):
        return await c.call_tool("score_fit", {"listing_id": LISTING["id"]})
    r = run(go)
    assert not r.is_error and '"score":' in text(r)


@pytest.mark.parametrize("name, args", [
    ("search_internships", {"limit": 0}),
    ("search_internships", {"category": "Biology"}),
    ("get_listing", {}),
    ("add_to_shortlist", {"listing_id": LISTING["id"], "note": "x", "confirmed": "true"}),
])
def test_invalid_arguments_are_a_tool_error_not_a_crash(name, args):
    async def go(c):
        return await c.call_tool(name, args)
    r = run(go)
    assert r.is_error
    assert tools.SHORTLIST == []


# ---- approval through elicitation ----------------------------------------------------------------

def test_user_approves_in_the_client():
    seen = []

    async def go(c):
        return await c.call_tool("add_to_shortlist", SAVE)
    r = run(go, elicitation_callback=user_says("accept", save=True, seen=seen))
    assert not r.is_error and '"ok": true' in text(r)
    assert tools.SHORTLIST == [{"id": LISTING["id"], "note": "via MCP"}]
    assert LISTING["company_name"] in seen[0] and "via MCP" in seen[0]


@pytest.mark.parametrize("action, save", [("accept", False), ("decline", None), ("cancel", None)])
def test_user_says_no_in_the_client(action, save):
    async def go(c):
        return await c.call_tool("add_to_shortlist", SAVE)
    r = run(go, elicitation_callback=user_says(action, save))
    assert "said no" in text(r)
    assert tools.SHORTLIST == []


def test_client_that_cannot_ask_never_saves():
    async def go(c):
        try:
            return text(await c.call_tool("add_to_shortlist", SAVE))
        except Exception as e:  # the SDK refuses: the client didn't declare elicitation support
            return str(e)
    message = run(go)  # no elicitation_callback: the client can't show a prompt
    assert "elicitation capability" in message
    assert tools.SHORTLIST == []


def test_no_prompt_when_nothing_would_be_saved():
    seen = []

    async def go(c):
        return await c.call_tool("add_to_shortlist", {**SAVE, "confirmed": False})
    r = run(go, elicitation_callback=user_says("accept", save=True, seen=seen))
    assert seen == [] and tools.SHORTLIST == []
    assert "not confirmed" in text(r)
