"""Tools for InternScout: an agent that searches ~2,400 real Summer 2027 US internships.

A "tool" is a normal Python function plus a JSON schema telling the LLM what it does.
The model never runs code: it asks us to call a tool, we run it and send back the result.
Data: SimplifyJobs Summer 2027 listings (public GitHub). Refresh with `python -m internscout.refresh_data`.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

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


def _loc_match(query, loc):
    q, loc = query.lower().strip(), loc.lower()
    if q in loc:
        return True
    abbr = STATES.get(q) or (q.upper() if len(q) == 2 else None)  # "Texas" or "TX"
    return bool(abbr) and loc.endswith(", " + abbr.lower())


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


def add_to_shortlist(listing_id, note, confirmed):
    """GUARDRAIL: refuses unless the user explicitly confirmed this exact listing."""
    if not confirmed:
        return {"ok": False, "error": "User has not confirmed. Ask them first."}
    if listing_id not in BY_ID:
        return {"ok": False, "error": "Unknown listing_id"}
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
        "name": "add_to_shortlist",
        "description": "Save a listing to the user's shortlist. Only call after the user explicitly says yes to that specific listing; set confirmed=true only then.",
        "parameters": {"type": "object", "properties": {
            "listing_id": {"type": "string"}, "note": {"type": "string"}, "confirmed": {"type": "boolean"}},
            "required": ["listing_id", "note", "confirmed"]}}},
]

TOOLS = {"search_internships": search_internships, "get_listing": get_listing, "add_to_shortlist": add_to_shortlist}
