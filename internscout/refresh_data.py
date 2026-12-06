"""Download the latest SimplifyJobs listings and keep active Summer 2027 internships.

Run:  python -m internscout.refresh_data     (re-run evals afterwards: gold answers are recomputed from the data)
"""
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/.github/scripts/listings.json"
FIELDS = ["id", "company_name", "title", "category", "locations", "date_posted", "url", "sponsorship", "degrees"]


def main():
    data = json.load(urllib.request.urlopen(URL))
    keep = [{k: l.get(k) for k in FIELDS} for l in data
            if l.get("active") and l.get("is_visible", True) and "Summer 2027" in l.get("terms", [])]
    out = Path(__file__).parent / "data" / "listings.json"
    out.write_text(json.dumps(keep), encoding="utf-8")
    print(f"Saved {len(keep)} active Summer 2027 listings")


if __name__ == "__main__":  # importing this file never downloads anything
    main()
