"""Download the latest SimplifyJobs listings and keep active Summer 2027 internships.

Run:  python refresh_data.py     (re-run evals afterwards: gold answers are recomputed from the data)
"""
import json
import urllib.request

URL = "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/.github/scripts/listings.json"
FIELDS = ["id", "company_name", "title", "category", "locations", "date_posted", "url", "sponsorship", "degrees"]

data = json.load(urllib.request.urlopen(URL))
keep = [{k: l.get(k) for k in FIELDS} for l in data
        if l.get("active") and l.get("is_visible", True) and "Summer 2027" in l.get("terms", [])]
json.dump(keep, open("listings.json", "w"))
print(f"Saved {len(keep)} active Summer 2027 listings")
