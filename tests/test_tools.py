"""The tools are plain Python, so they can be tested directly against the real data."""
import re

from internscout import tools


def test_data_loads():
    assert len(tools.LISTINGS) > 1000
    assert len(tools.BY_ID) == len(tools.LISTINGS)


def test_search_total_counts_every_match_not_just_the_page():
    out = tools.search_internships(keyword="software", limit=3)
    assert len(out["results"]) == 3
    assert out["total"] >= len(out["results"])


def test_search_is_newest_first():
    dates = [r["posted"] for r in tools.search_internships(limit=15)["results"]]
    assert dates == sorted(dates, reverse=True)


def test_limit_is_capped_at_15():
    assert len(tools.search_internships(limit=100)["results"]) <= 15


def test_keyword_is_whole_word():
    # "AI" must not match words like "Retail" or "Mainframe"
    for r in tools.search_internships(keyword="AI", limit=15)["results"]:
        assert re.search(r"\bAI\b", f"{r['title']} {r['company']}", re.I)


def test_state_name_and_abbreviation_find_the_same_listings():
    # includes listings whose location is just "Texas" (no ", TX")
    def ids(loc):
        return {l["id"] for l in tools.LISTINGS if tools._matches(l, location=loc)}
    assert ids("TX") and ids("TX") == ids("Texas") == ids("texas")
    assert ids("CA") == ids("California")


def test_two_letter_words_are_not_states_by_accident():
    assert not tools._loc_match("TX", "Boston, MA")
    assert tools._loc_match("TX", "Remote in Texas")


def test_city_aliases_are_cleaned():
    all_locs = {loc for l in tools.LISTINGS for loc in l["locations"]}
    assert "NYC" not in all_locs


def test_get_listing_found_and_not_found():
    some_id = tools.LISTINGS[0]["id"]
    assert tools.get_listing(some_id)["id"] == some_id
    assert "url" in tools.get_listing(some_id)
    assert tools.get_listing("no-such-id") == {"error": "not found"}


def test_shortlist_refuses_without_confirmation():
    some_id = tools.LISTINGS[0]["id"]
    out = tools.add_to_shortlist(some_id, "looks good", confirmed=False)
    assert out["ok"] is False
    assert tools.SHORTLIST == []


def test_shortlist_saves_when_confirmed():
    some_id = tools.LISTINGS[0]["id"]
    assert tools.add_to_shortlist(some_id, "looks good", confirmed=True)["ok"] is True
    assert tools.SHORTLIST == [{"id": some_id, "note": "looks good"}]


def test_every_tool_has_a_schema():
    names = {s["function"]["name"] for s in tools.TOOL_SCHEMAS}
    assert names == set(tools.TOOLS)


def test_short_queries_match_whole_words_only():
    assert not tools._loc_match("CA", "Chicago, IL")
    assert not tools._loc_match("CA", "Toronto, ON, Canada")
    assert not tools._loc_match("CA", "Cary, NC")
    assert tools._loc_match("CA", "San Jose, CA")
    assert tools._loc_match("new york", "New York, NY")
