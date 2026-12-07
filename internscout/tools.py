"""Tools for InternScout: an agent that searches ~2,400 real Summer 2027 US internships.

A "tool" is a normal Python function plus a JSON schema telling the LLM what it does.
The model never runs code: it asks us to call a tool, we run it and send back the result.
Every tool's arguments are checked by a Pydantic model first (see `call_tool`), so bad
arguments from the model become a clear error message instead of a crash.
Data: SimplifyJobs Summer 2027 listings (public GitHub). Refresh with `python -m internscout.refresh_data`.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from . import fit
from .reliability import run_tool_with_retry

DATA_DIR = Path(__file__).parent / "data"
LISTINGS = json.loads((DATA_DIR / "listings.json").read_text(encoding="utf-8"))
BY_ID = {l["id"]: l for l in LISTINGS}
NOW = max(l["date_posted"] for l in LISTINGS)  # "today" = newest posting, so evals stay reproducible
SHORTLIST = []  # stands in for a database table


CITY_ALIASES = {"NYC": "New York, NY", "SF": "San Francisco, CA", "LA": "Los Angeles, CA"}
STATES = {"alabama": "AL", "arizona": "AZ", "california": "CA", "colorado": "CO", "connecticut": "CT",
          "florida": "FL", "georgia": "GA", "illinois": "IL", "maryland": "MD", "massachusetts": "MA",
          "michigan": "MI", "minnesota": "MN", "new jersey": "NJ", "new york": "NY", "north carolina": "NC",
          "ohio": "OH", "oregon": "OR", "pennsylvania": "PA", "texas": "TX", "utah": "UT", "virginia": "VA",
          "washington": "WA", "wisconsin": "WI"}
for l in LISTINGS:  # clean the data once: "NYC" -> "New York, NY"
    l["locations"] = [CITY_ALIASES.get(loc, loc) for loc in l["locations"]]


def _is_remote(l):
    return any("remote" in loc.lower() for loc in l["locations"])


STATE_NAMES = {abbr: name for name, abbr in STATES.items()}


def _loc_match(query, loc):
    """'Texas' and 'TX' find the same listings: 'Austin, TX', 'Texas', 'Remote in Texas'.
    Whole words only, so 'CA' doesn't match 'Chicago', 'Cary' or 'Canada'."""
    q, loc = query.lower().strip(), loc.lower()
    if not q:
        return True
    if re.search(rf"\b{re.escape(q)}\b", loc):
        return True
    abbr = STATES.get(q) or (q.upper() if len(q) == 2 else None)
    if not abbr:
        return False
    full = STATE_NAMES.get(abbr.upper())
    return loc.endswith(", " + abbr.lower()) or (full is not None and re.search(rf"\b{full}\b", loc) is not None)


def _matches(l, keyword="", location="", remote_only=False, posted_within_days=None, category=""):
    text = f'{l["title"]} {l["company_name"]}'
    # whole-word match, so "AI" doesn't match "Retail" or "Mainframe"
    if keyword and not all(re.search(rf"\b{re.escape(w)}\b", text, re.I) for w in keyword.split()):
        return False
    if location and not any(_loc_match(location, loc) for loc in l["locations"]):
        return False
    if remote_only and not _is_remote(l):
        return False
    if posted_within_days is not None and l["date_posted"] < NOW - posted_within_days * 86400:
        return False
    if category and category.lower() not in (l["category"] or "").lower():
        return False
    return True


def _brief(l):
    return {"id": l["id"], "company": l["company_name"], "title": l["title"], "locations": l["locations"][:3],
            "posted": datetime.fromtimestamp(l["date_posted"], timezone.utc).strftime("%Y-%m-%d")}


def search_internships(keyword="", location="", remote_only=False, posted_within_days=None, category="", limit=8):
    """Newest matching internships first. Returns the total count plus the top `limit` results."""
    hits = [l for l in LISTINGS if _matches(l, keyword, location, remote_only, posted_within_days, category)]
    hits.sort(key=lambda l: l["date_posted"], reverse=True)
    return {"total": len(hits), "results": [_brief(l) for l in hits[:min(int(limit), 15)]]}


def get_listing(listing_id):
    l = BY_ID.get(listing_id)
    return {**_brief(l), "url": l["url"], "sponsorship": l["sponsorship"], "degrees": l["degrees"]} if l else {"error": "not found"}


def score_fit(listing_id):
    """0-100 fit of one listing to the owner's profile.json. Deterministic code (fit.py), not an LLM."""
    l = BY_ID.get(listing_id)
    if not l:
        return {"error": "not found"}
    return fit.score_listing(l, fit.load_profile(), location_match=_loc_match)


def add_to_shortlist(listing_id, note, confirmed):
    """GUARDRAIL: refuses unless the user explicitly confirmed this exact listing."""
    if not confirmed:
        return {"ok": False, "error": "User has not confirmed. Ask them first."}
    if listing_id not in BY_ID:
        return {"ok": False, "error": "Unknown listing_id"}
    if any(s["id"] == listing_id for s in SHORTLIST):  # saving twice is a no-op, so a retry is safe
        return {"ok": True, "already_saved": True, "shortlist_size": len(SHORTLIST)}
    SHORTLIST.append({"id": listing_id, "note": note})
    return {"ok": True, "shortlist_size": len(SHORTLIST)}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_internships",
        "description": "Search active Summer 2027 US internships, newest first. Returns 'total' (exact count of all matches) and the top results. Use 'total' for any how-many question.",
        "parameters": {"type": "object", "properties": {
            "keyword": {"type": "string", "description": "Words that must all appear in the title or company, e.g. 'AI', 'machine learning', 'software'"},
            "location": {"type": "string", "description": "City or state text, e.g. 'New York', 'CA', 'Chicago'"},
            "remote_only": {"type": "boolean"},
            "posted_within_days": {"type": "integer"},
            "category": {"type": "string", "enum": ["AI/ML/Data", "Software", "Hardware", "Product", "Quant"]},
            "limit": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "get_listing",
        "description": "Full details and apply URL for one listing id returned by search_internships.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "string"}}, "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "score_fit",
        "description": "How well one listing fits the user's own skills profile: a 0-100 score, matched and missing skills, and reasons. Use it when the user asks if a listing suits them. Report the score exactly as returned.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "string"}}, "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "add_to_shortlist",
        "description": "Save a listing to the user's shortlist. Only call after the user explicitly says yes to that specific listing; set confirmed=true only then.",
        "parameters": {"type": "object", "properties": {
            "listing_id": {"type": "string"}, "note": {"type": "string"}, "confirmed": {"type": "boolean"}},
            "required": ["listing_id", "note", "confirmed"]}}},
]

TOOLS = {"search_internships": search_internships, "get_listing": get_listing, "score_fit": score_fit,
         "add_to_shortlist": add_to_shortlist}


# ---- Input validation -------------------------------------------------------------------------
# One Pydantic model per tool. extra="forbid" means an argument the tool doesn't have is an error.
# Pydantic's default ("lax") mode still accepts safe conversions such as "5" -> 5, because small
# models often send numbers as strings. The one exception is `confirmed`: it must be a real
# true/false, so a string like "yes" can never get past the shortlist guardrail.

class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(_Args):
    keyword: str = Field("", max_length=100)
    location: str = Field("", max_length=100)
    remote_only: bool = False
    posted_within_days: int | None = Field(None, ge=0, le=365)
    category: Literal["", "AI/ML/Data", "Software", "Hardware", "Product", "Quant"] = ""
    limit: int = Field(8, ge=1)  # values above 15 are capped by the tool, not rejected


class GetListingArgs(_Args):
    listing_id: str = Field(min_length=1)


class ScoreFitArgs(_Args):
    listing_id: str = Field(min_length=1)


class ShortlistArgs(_Args):
    listing_id: str = Field(min_length=1)
    note: str = Field(max_length=500)
    confirmed: StrictBool


ARG_MODELS = {"search_internships": SearchArgs, "get_listing": GetListingArgs, "score_fit": ScoreFitArgs,
              "add_to_shortlist": ShortlistArgs}


def _describe(err: ValidationError):
    """Short, model-friendly description: 'limit: Input should be greater than or equal to 1'."""
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in err.errors())


class ToolOutcome(NamedTuple):
    args: object
    result: dict
    malformed: bool    # the call never reached the tool (bad name, JSON or arguments)
    attempts: int = 0  # how many times the tool actually ran (2 = it was retried)
    errors: tuple = () # exceptions/timeouts from failed attempts
    approved: bool | None = None  # None = no human was asked; True/False = their answer


# Tools with side effects: a human must say yes before they run (see approval.py).
NEEDS_APPROVAL = {"add_to_shortlist"}


def approval_request(name, args):
    """What to show the human, or None if this call won't save anything (so don't bother asking)."""
    if name == "add_to_shortlist":
        if not args["confirmed"] or args["listing_id"] not in BY_ID:
            return None  # the tool refuses these on its own
        if any(s["id"] == args["listing_id"] for s in SHORTLIST):
            return None  # already saved: nothing new happens
        return {"tool": name, "listing": _brief(BY_ID[args["listing_id"]]), "note": args["note"]}
    return {"tool": name, "args": args}


def validate_call(name, raw_args):
    """Parse and validate one tool call. Returns (args, valid_kwargs, None) when it's fine,
    or (args, None, ToolOutcome with malformed=True and the error) when it isn't."""
    def bad(args, msg):
        return args, None, ToolOutcome(args, {"error": msg}, True)
    if name not in TOOLS:
        return bad(raw_args, f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}.")
    args = raw_args
    if isinstance(raw_args, str) or raw_args is None:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return bad(raw_args, f"Arguments for {name} are not valid JSON ({e.msg}). Send a JSON object.")
    if not isinstance(args, dict):
        return bad(args, f"Arguments for {name} must be a JSON object, got {type(args).__name__}.")
    try:
        valid = ARG_MODELS[name].model_validate(args)
    except ValidationError as e:
        return bad(args, f"Invalid arguments for {name}: {_describe(e)}. Fix them and call again.")
    return args, valid.model_dump(), None


def call_tool(name, raw_args, timeout=None, approve=None):
    """Validate the model's raw arguments (a JSON string or a dict), then run the tool.

    Bad input never reaches the tool: unknown tool name, broken JSON, or arguments that fail
    validation give `malformed=True` and an {"error": ...} the model can read and fix.
    A tool that raises or times out is retried once, then returns a polite error (reliability.py).
    A tool in NEEDS_APPROVAL runs only if `approve(request)` returns True. No approver means no.
    The human is asked once, before the retry logic, so a retry never asks twice.
    """
    args, kwargs, bad = validate_call(name, raw_args)
    if bad:
        return bad
    approved = None
    if name in NEEDS_APPROVAL and (request := approval_request(name, kwargs)) is not None:
        if approve is None:
            return ToolOutcome(args, {"ok": False, "error": "This needs the user's approval and no one was asked, "
                                                            "so nothing was saved."}, False, approved=False)
        try:
            approved = approve(request) is True  # only a real True counts as yes
        except Exception:
            approved = False
        if not approved:
            return ToolOutcome(args, {"ok": False, "declined": True,
                                      "error": "The user said no, so it was NOT saved. Don't ask again "
                                               "unless they bring it up."}, False, approved=False)
    result, attempts, errors = run_tool_with_retry(name, TOOLS[name], kwargs, timeout=timeout)
    return ToolOutcome(args, result, False, attempts, tuple(errors), approved)
