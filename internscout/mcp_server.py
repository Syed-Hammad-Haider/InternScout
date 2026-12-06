"""MCP server: the same InternScout tools, for any MCP client (e.g. Claude Desktop), over stdio.

    python -m internscout.mcp_server

Built with the official `mcp` Python SDK (v2, where FastMCP is called MCPServer).
Each tool is a thin wrapper around tools.call_tool, so MCP calls get exactly the same
Pydantic validation, timeouts and retries as the agent. Invalid arguments come back as an
MCP tool error the client's model can read and fix.

Human approval: add_to_shortlist asks the user through MCP *elicitation* (a yes/no form the
client shows), using the SDK's Resolve/Elicit so it works on old and new protocol versions.
If the user declines or cancels, nothing is saved. A client that can't show prompts gets an
error and nothing is saved. There is no auto-approve here either.

Note: stdout is the MCP channel, so nothing in this process may print to it.
The shortlist lives in memory: it lasts as long as the client keeps the server running.
"""
from typing import Annotated, Literal

from mcp.server.mcpserver import AcceptedElicitation, Elicit, ElicitationResult, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, StrictBool

from . import tools

DESCRIPTIONS = {s["function"]["name"]: s["function"]["description"] for s in tools.TOOL_SCHEMAS}
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

server = MCPServer(
    name="internscout",
    instructions=(
        "Search ~2,400 real, active Summer 2027 US internships (SimplifyJobs data). "
        "Use search_internships for any question about listings and report its 'total' for counts. "
        "Only mention companies and roles that the tools returned. "
        "score_fit compares a listing to the user's own skills profile. "
        "add_to_shortlist saves a listing only after the user approves it in a prompt."
    ),
)


def _run(name, args, approve=None):
    o = tools.call_tool(name, args, approve=approve)
    if o.malformed:
        raise ToolError(o.result["error"])  # shown to the client's model as a tool error
    return o.result


@server.tool(description=DESCRIPTIONS["search_internships"], annotations=READ_ONLY)
def search_internships(keyword: str = "", location: str = "", remote_only: bool = False,
                       posted_within_days: int | None = None,
                       category: Literal["", "AI/ML/Data", "Software", "Hardware", "Product", "Quant"] = "",
                       limit: int = 8) -> dict:
    return _run("search_internships", {"keyword": keyword, "location": location, "remote_only": remote_only,
                                       "posted_within_days": posted_within_days, "category": category,
                                       "limit": limit})


@server.tool(description=DESCRIPTIONS["get_listing"], annotations=READ_ONLY)
def get_listing(listing_id: str) -> dict:
    return _run("get_listing", {"listing_id": listing_id})


@server.tool(description=DESCRIPTIONS["score_fit"], annotations=READ_ONLY)
def score_fit(listing_id: str) -> dict:
    return _run("score_fit", {"listing_id": listing_id})


class Approval(BaseModel):
    save: bool = Field(description="Save this internship to your shortlist?")


def confirm_with_user(listing_id: str, note: str, confirmed: bool):
    """Runs before add_to_shortlist. Returns Elicit(...) to ask the user, or a plain 'no' when
    nothing would be saved anyway (bad arguments, confirmed=false, unknown or already saved)."""
    _, kwargs, bad = tools.validate_call("add_to_shortlist",
                                         {"listing_id": listing_id, "note": note, "confirmed": confirmed})
    request = None if bad else tools.approval_request("add_to_shortlist", kwargs)
    if request is None:
        return Approval(save=False)
    l = request["listing"]
    message = "\n".join([
        "Save to your InternScout shortlist?",
        f"{l['company']}: {l['title']}",
        f"{', '.join(l['locations'])} | posted {l['posted']}",
        f"Note: {request['note']}",
    ])
    return Elicit(message, Approval)


@server.tool(description=DESCRIPTIONS["add_to_shortlist"],
             annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                                         open_world_hint=False))
async def add_to_shortlist(listing_id: str, note: str, confirmed: StrictBool,
                           approval: Annotated[ElicitationResult[Approval], Resolve(confirm_with_user)]) -> dict:
    # Only an explicit "accept" with save=true counts as yes. Decline, cancel or save=false is a no.
    approved = isinstance(approval, AcceptedElicitation) and approval.data.save is True
    # call_tool makes the final decision with the human's answer (it ignores it if nothing would be saved)
    return _run("add_to_shortlist", {"listing_id": listing_id, "note": note, "confirmed": confirmed},
                approve=lambda req: approved)


def main():
    server.run()  # stdio by default


if __name__ == "__main__":
    main()
