"""call_tool: every tool's arguments are validated before the tool runs."""
import pytest

from internscout import tools
from internscout.tools import call_tool

SOME_ID = tools.LISTINGS[0]["id"]


@pytest.mark.parametrize("name, args", [
    ("search_internships", {}),
    ("search_internships", {"keyword": "AI", "location": "NY", "remote_only": True,
                            "posted_within_days": 7, "category": "AI/ML/Data", "limit": 5}),
    ("search_internships", '{"keyword": "software"}'),     # JSON string, as the API sends it
    ("search_internships", {"limit": 100}),               # too big: capped to 15, not rejected
    ("get_listing", {"listing_id": SOME_ID}),
    ("add_to_shortlist", {"listing_id": SOME_ID, "note": "x", "confirmed": False}),
])
def test_valid_calls_run_the_tool(name, args):
    _, result, malformed, *_ = call_tool(name, args)
    assert malformed is False
    assert "error" not in result or result.get("ok") is False  # shortlist refusal is a normal result


def test_safe_conversion_is_accepted():
    # small models often send numbers as strings; "5" is unambiguous so it's accepted
    _, result, malformed, *_ = call_tool("search_internships", {"limit": "5"})
    assert not malformed and len(result["results"]) == 5


def test_none_arguments_mean_no_arguments():
    assert call_tool("search_internships", None)[2] is False


@pytest.mark.parametrize("name, args, mentions", [
    ("search_internships", {"limit": 0}, "limit"),
    ("search_internships", {"limit": "lots"}, "limit"),
    ("search_internships", {"posted_within_days": -3}, "posted_within_days"),
    ("search_internships", {"category": "Biology"}, "category"),
    ("search_internships", {"keyword": "x" * 101}, "keyword"),
    ("search_internships", {"salary": 100}, "salary"),             # unknown argument
    ("search_internships", {"remote_only": "maybe"}, "remote_only"),
    ("get_listing", {}, "listing_id"),                              # missing required argument
    ("get_listing", {"listing_id": ""}, "listing_id"),
    ("get_listing", {"listing_id": 123}, "listing_id"),
    ("add_to_shortlist", {"listing_id": SOME_ID, "note": "x"}, "confirmed"),
    ("add_to_shortlist", {"listing_id": SOME_ID, "note": "x", "confirmed": "true"}, "confirmed"),
    ("add_to_shortlist", {"listing_id": SOME_ID, "note": "x", "confirmed": 1}, "confirmed"),
])
def test_invalid_arguments_become_a_clear_error(name, args, mentions):
    _, result, malformed, *_ = call_tool(name, args)
    assert malformed is True
    assert result["error"].startswith(f"Invalid arguments for {name}")
    assert mentions in result["error"]


def test_strict_confirmed_never_saves():
    call_tool("add_to_shortlist", {"listing_id": SOME_ID, "note": "x", "confirmed": "yes"})
    assert tools.SHORTLIST == []


@pytest.mark.parametrize("raw", ["{broken", "[1, 2]", '"just a string"', "42"])
def test_non_object_json_is_malformed(raw):
    _, result, malformed, *_ = call_tool("search_internships", raw)
    assert malformed is True and "error" in result


def test_unknown_tool_is_malformed_and_lists_real_tools():
    _, result, malformed, *_ = call_tool("hack", {})
    assert malformed is True
    assert "search_internships" in result["error"]


def test_schemas_and_models_agree():
    # the JSON schema the model sees must list the same arguments the Pydantic model accepts
    for schema in tools.TOOL_SCHEMAS:
        fn = schema["function"]
        model = tools.ARG_MODELS[fn["name"]]
        assert set(fn["parameters"]["properties"]) == set(model.model_fields), fn["name"]
        required = {n for n, f in model.model_fields.items() if f.is_required()}
        assert set(fn["parameters"].get("required", [])) == required, fn["name"]
