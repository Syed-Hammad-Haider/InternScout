"""score_fit: deterministic 0-100 fit score. Uses a fixed test profile, so editing profile.json can't break it."""
import json

import pytest
from pydantic import ValidationError

from internscout import fit, tools
from internscout.agent import run_agent
from internscout.fake_llm import FakeLLM
from internscout.fit import Profile, score_listing

ME = Profile(
    degree="Bachelor's", us_citizen=True, needs_sponsorship=False,
    skills=["Python", "LLM apps", "RAG", "embeddings", "Qdrant", "computer vision", "YOLOv8",
            "Flask", "FastAPI", "Docker", "AWS", "SQL", "Next.js"],
    target_roles=["AI Engineer", "Machine Learning", "Computer Vision"],
    preferred_categories=["AI/ML/Data", "Software"], locations=[], remote_ok=True)


def listing(title, category="AI/ML/Data", locations=("New York, NY",), degrees=("Bachelor's",), sponsorship="Other"):
    return {"id": "x1", "company_name": "Acme", "title": title, "category": category,
            "locations": list(locations), "degrees": list(degrees), "sponsorship": sponsorship}


def score(l, profile=ME):
    return score_listing(l, profile, location_match=tools._loc_match)


# ---- the score ----------------------------------------------------------------------------------

def test_strong_match_scores_100():
    r = score(listing("AI Engineer Intern"))
    assert r["score"] == 100 and r["eligible"]
    assert r["missing_skills"] == []
    assert r["breakdown"] == {"skills": 60.0, "role": 25, "location": 15}


def test_matched_and_missing_skills():
    r = score(listing("Computer Vision Intern"))
    assert "computer vision" in r["matched_skills"] and "PyTorch" in r["matched_skills"]  # via YOLOv8
    assert r["missing_skills"] == ["OpenCV"]
    assert r["breakdown"]["skills"] == pytest.approx(60 * 4 / 5)


def test_poor_match_scores_low():
    r = score(listing("Electrical Engineer Intern", category="Hardware"))
    assert r["matched_skills"] == [] and r["score"] == 15        # location points only
    assert "Not one of your target roles" in " ".join(r["reasons"])


def test_preferred_category_but_not_target_role():
    r = score(listing("Software Development Intern", category="Software"))
    assert r["breakdown"]["role"] == 10
    assert "Java or C++" in r["missing_skills"]


def test_title_wins_over_category_for_role_type():
    r = score(listing("Machine Learning Intern", category="Software"))
    assert r["role_types"] == ["AI / ML"]


def test_category_is_the_fallback_when_the_title_says_nothing():
    r = score(listing("Summer Intern", category="Quant"))
    assert r["role_types"] == ["Quant"]


def test_unknown_role_gives_half_skill_points():
    r = score(listing("Summer Intern", category="Other"))
    assert r["role_types"] == [] and r["breakdown"]["skills"] == 30


def test_ai_does_not_match_inside_other_words():
    assert fit.role_families(listing("Retail Operations Intern", category="Other")) == []


# ---- rules ----------------------------------------------------------------------------------------

def test_phd_only_is_capped():
    r = score(listing("AI Engineer Intern", degrees=["PhD"]))
    assert r["score"] == fit.DEGREE_CAP and r["eligible"]
    assert "PhD" in " ".join(r["reasons"])


def test_no_degree_listed_is_not_capped():
    assert score(listing("AI Engineer Intern", degrees=[]))["score"] == 100


def test_citizen_is_eligible_for_citizens_only_roles():
    r = score(listing("AI Engineer Intern", sponsorship="U.S. Citizenship is Required"))
    assert r["eligible"] and r["score"] == 100
    assert "citizenship" in " ".join(r["reasons"])


@pytest.mark.parametrize("sponsorship", ["Does Not Offer Sponsorship", "U.S. Citizenship is Required"])
def test_someone_needing_sponsorship_is_not_eligible(sponsorship):
    needs = ME.model_copy(update={"us_citizen": False, "needs_sponsorship": True})
    r = score(listing("AI Engineer Intern", sponsorship=sponsorship), needs)
    assert r["eligible"] is False and r["score"] == 0


def test_offers_sponsorship_is_fine_for_someone_needing_it():
    needs = ME.model_copy(update={"us_citizen": False, "needs_sponsorship": True})
    assert score(listing("AI Engineer Intern", sponsorship="Offers Sponsorship"), needs)["eligible"]


# ---- location ---------------------------------------------------------------------------------------

def test_location_preferences():
    texas = ME.model_copy(update={"locations": ["Texas"], "remote_ok": False})
    assert score(listing("AI Engineer Intern", locations=["Austin, TX"]), texas)["breakdown"]["location"] == 15
    assert score(listing("AI Engineer Intern", locations=["Boston, MA"]), texas)["breakdown"]["location"] == 0
    assert score(listing("AI Engineer Intern", locations=["Remote"]), texas)["breakdown"]["location"] == 0
    remote_ok = texas.model_copy(update={"remote_ok": True})
    assert score(listing("AI Engineer Intern", locations=["Remote in USA"]), remote_ok)["breakdown"]["location"] == 15


# ---- determinism and bounds ------------------------------------------------------------------------

def test_same_input_same_output():
    l = tools.LISTINGS[5]
    assert score(l) == score(l)


def test_every_real_listing_scores_between_0_and_100():
    for l in tools.LISTINGS:
        r = score(l)
        assert 0 <= r["score"] <= 100 and isinstance(r["score"], int)
        assert set(r["matched_skills"]).isdisjoint(r["missing_skills"])


# ---- the profile and the tool ----------------------------------------------------------------------

def test_the_real_profile_json_is_valid():
    p = fit.load_profile(fit.PROFILE_PATH)
    assert p.skills and p.us_citizen is True and p.needs_sponsorship is False


def test_a_broken_profile_is_rejected(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"skills": []}))
    with pytest.raises(ValidationError):
        fit.load_profile(bad)


def test_tool_uses_the_profile_from_env(tmp_path, monkeypatch):
    p = tmp_path / "p.json"
    p.write_text(ME.model_copy(update={"skills": ["Verilog"]}).model_dump_json())
    monkeypatch.setenv("INTERNSCOUT_PROFILE", str(p))
    ai = tools.search_internships(keyword="AI engineer", limit=1)["results"][0]["id"]
    assert "Python" in tools.score_fit(ai)["missing_skills"]


def test_tool_unknown_id():
    assert tools.score_fit("nope") == {"error": "not found"}


def test_tool_is_validated_and_callable_by_the_agent():
    some_id = tools.LISTINGS[0]["id"]
    out = run_agent("does it fit me?", client=FakeLLM([[("score_fit", {"listing_id": some_id})], "It's a good fit."]))
    assert out["trace"][0]["result"]["score"] == tools.score_fit(some_id)["score"]
    bad = run_agent("x", client=FakeLLM([[("score_fit", {})], "ok"]))
    assert bad["malformed_calls"] == 1
