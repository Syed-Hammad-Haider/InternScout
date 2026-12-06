"""score_fit: how well one listing fits the owner's profile (profile.json), as a 0-100 score.

This is plain, deterministic code, not an LLM: the same listing and profile always give the
same score, it costs nothing, and every point can be explained. The LLM only decides when
to call it and explains the result.

The listings have a title, category, locations, degrees and sponsorship, but no job
description. So the skills a role needs are inferred from its title (ROLE_FAMILIES),
falling back to its category. Then:

    skills    60 pts  share of the role's usual skills that the profile has
    role      25 pts  title matches a target role (25), or only the category is preferred (10)
    location  15 pts  a preferred location, or remote when remote is OK (no preference = 15)

Rules applied after the points:
    needs sponsorship + listing says no sponsorship / citizens only -> not eligible, score 0
    listing lists degrees and the profile's degree isn't one of them -> score capped at 30
"""
import json
import os
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

PROFILE_PATH = Path(__file__).resolve().parent.parent / "profile.json"

SKILL_POINTS, ROLE_POINTS, CATEGORY_POINTS, LOCATION_POINTS = 60, 25, 10, 15
DEGREE_CAP = 30

# (family, regex on the title, skills this kind of role usually needs)
ROLE_FAMILIES = [
    ("LLM / GenAI", r"\b(llms?|genai|generative|gen ai|nlp|language models?|agents?|agentic|rag)\b",
     ["Python", "LLM apps", "RAG", "embeddings", "vector databases"]),
    ("AI / ML", r"\b(ai|artificial intelligence|machine learning|ml|deep learning|mlops)\b",
     ["Python", "machine learning", "deep learning", "PyTorch", "SQL"]),
    ("Computer vision", r"\b(computer vision|vision|perception|imaging|image)\b",
     ["Python", "computer vision", "deep learning", "PyTorch", "OpenCV"]),
    ("Data science", r"\b(data scien\w*|analytics|data analy\w*|statistic\w*)\b",
     ["Python", "SQL", "statistics", "machine learning"]),
    ("Data engineering", r"\b(data engineer\w*|etl|data platform)\b",
     ["Python", "SQL", "Spark", "AWS"]),
    ("Software", r"\b(software|swe|developer|development|backend|back-end|programm\w*)\b",
     ["Python", "SQL", "REST APIs", "Docker", "Java or C++"]),
    ("Web / full-stack", r"\b(full[- ]?stack|front[- ]?end|web)\b",
     ["JavaScript", "React", "Next.js", "SQL", "REST APIs"]),
    ("Cloud / infra", r"\b(cloud|devops|infrastructure|sre|site reliability)\b",
     ["Docker", "AWS", "Linux", "Kubernetes"]),
    ("Hardware / embedded", r"\b(hardware|embedded|firmware|fpga|asic|electrical|circuits?|rf|silicon)\b",
     ["C or C++", "embedded systems", "electronics", "Verilog"]),
    ("Quant", r"\b(quant\w*|trading|trader)\b",
     ["Python", "C or C++", "probability", "statistics"]),
    ("Product", r"\b(product manag\w*|program manag\w*)\b",
     ["product sense", "SQL", "communication"]),
]
CATEGORY_FAMILY = {"AI/ML/Data": "AI / ML", "Software": "Software", "Software Engineering": "Software",
                   "Hardware": "Hardware / embedded", "Product": "Product", "Quant": "Quant"}

# A skill on the profile also shows these (all lower case). Kept small and explicit.
IMPLIES = {
    "rag": ["llm apps", "embeddings"],
    "qdrant": ["vector databases"],
    "yolov8": ["computer vision", "deep learning", "pytorch"],
    "computer vision": ["machine learning", "deep learning"],
    "flask": ["rest apis"],
    "fastapi": ["rest apis"],
    "next.js": ["react", "javascript"],
    "java": ["java or c++"], "c++": ["java or c++", "c or c++"], "c": ["c or c++"],
}

NO_SPONSORSHIP = {"Does Not Offer Sponsorship", "U.S. Citizenship is Required"}


class Profile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    degree: str = "Bachelor's"
    us_citizen: bool
    needs_sponsorship: bool
    skills: list[str] = Field(min_length=1)
    target_roles: list[str] = []
    preferred_categories: list[str] = []
    locations: list[str] = []
    remote_ok: bool = True


def load_profile(path=None):
    path = Path(path or os.getenv("INTERNSCOUT_PROFILE") or PROFILE_PATH)
    return Profile.model_validate(json.loads(path.read_text(encoding="utf-8")))


def known_skills(profile):
    """Profile skills plus what they imply, all lower case."""
    have = {s.lower() for s in profile.skills}
    for s in list(have):
        have.update(IMPLIES.get(s, []))
    return have


def role_families(listing):
    title = listing["title"]
    found = [(name, skills) for name, pattern, skills in ROLE_FAMILIES if re.search(pattern, title, re.I)]
    if not found and listing.get("category") in CATEGORY_FAMILY:
        name = CATEGORY_FAMILY[listing["category"]]
        found = [(n, s) for n, _, s in ROLE_FAMILIES if n == name]
    return found


def _title_has(title, phrase):
    return re.search(rf"\b{re.escape(phrase)}\b", title, re.I) is not None


def score_listing(listing, profile, location_match=None):
    """Score one listing (a dict from listings.json) against a Profile. Pure function."""
    location_match = location_match or (lambda pref, loc: pref.lower() in loc.lower())
    reasons = []

    # skills
    families = role_families(listing)
    required = list(dict.fromkeys(s for _, skills in families for s in skills))  # ordered, no duplicates
    have = known_skills(profile)
    matched = [s for s in required if s.lower() in have]
    missing = [s for s in required if s.lower() not in have]
    skill_pts = SKILL_POINTS * len(matched) / len(required) if required else SKILL_POINTS / 2
    if not required:
        reasons.append("Couldn't tell the role type from the title, so skills count as a half match.")

    # role
    target = next((r for r in profile.target_roles if _title_has(listing["title"], r)), None)
    if target:
        role_pts = ROLE_POINTS
        reasons.append(f"Title matches your target role '{target}'.")
    elif listing.get("category") in profile.preferred_categories:
        role_pts = CATEGORY_POINTS
        reasons.append(f"Category '{listing['category']}' is one you prefer, but the title isn't a target role.")
    else:
        role_pts = 0
        reasons.append("Not one of your target roles or categories.")

    # location
    locs = listing.get("locations") or []
    remote = any("remote" in l.lower() for l in locs)
    if not profile.locations:
        loc_pts = LOCATION_POINTS
    elif any(location_match(p, l) for p in profile.locations for l in locs):
        loc_pts = LOCATION_POINTS
        reasons.append("In one of your preferred locations.")
    elif remote and profile.remote_ok:
        loc_pts = LOCATION_POINTS
        reasons.append("Remote, which you're open to.")
    else:
        loc_pts = 0
        reasons.append("Not in your preferred locations.")

    score = skill_pts + role_pts + loc_pts
    eligible = True

    # rules
    if profile.needs_sponsorship and listing.get("sponsorship") in NO_SPONSORSHIP:
        eligible, score = False, 0
        reasons.append(f"Not eligible: '{listing['sponsorship']}' and you need sponsorship.")
    elif not profile.needs_sponsorship and listing.get("sponsorship") == "U.S. Citizenship is Required" \
            and profile.us_citizen:
        reasons.append("Requires U.S. citizenship, which you have (fewer applicants can apply).")
    degrees = listing.get("degrees") or []
    if eligible and degrees and profile.degree not in degrees:
        score = min(score, DEGREE_CAP)
        reasons.append(f"Asks for {' / '.join(degrees)}, not {profile.degree}: score capped at {DEGREE_CAP}.")

    return {
        "listing_id": listing["id"],
        "company": listing["company_name"],
        "title": listing["title"],
        "score": round(score),
        "eligible": eligible,
        "role_types": [name for name, _ in families],
        "matched_skills": matched,
        "missing_skills": missing,
        "breakdown": {"skills": round(skill_pts, 1), "role": role_pts, "location": loc_pts},
        "reasons": reasons,
        "note": "Skills are inferred from the job title (no job description in the data).",
    }
