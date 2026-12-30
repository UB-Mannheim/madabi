import os
import time
import requests
import pandas as pd


base_url = "https://api.openalex.org/works"

# University of Mannheim
ror_id = "https://ror.org/031bsb921"

# OpenAlex requires a (free) API key to page through results
api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
if not api_key:
    raise SystemExit("OPENALEX_API_KEY is not set. Get a free key at https://openalex.org (Settings -> API key).")

# Sent as header so that the key does not show up in URLs or error messages
headers = {"Authorization": f"Bearer {api_key}"}

TYPE_MAP = {"dataset": "Dataset", "software": "software"}


def extract_authors(work):
    names = [(a.get("author") or {}).get("display_name") for a in work.get("authorships") or []]
    return "; ".join(name for name in names if name)


def extract_publisher(location):
    source = location.get("source") or {}
    return source.get("display_name") or location.get("raw_source_name") or ""


def extract_abstract(work):
    # OpenAlex stores abstracts as {word: [positions]}
    index = work.get("abstract_inverted_index") or {}
    words = sorted((pos, word) for word, positions in index.items() for pos in positions)
    return " ".join(word for _, word in words)


params = {
    "filter": f"authorships.institutions.ror:{ror_id},type:dataset|software",
    "select": "doi,title,type,publication_year,authorships,primary_location,abstract_inverted_index",
    "per-page": 100,
    "cursor": "*",
}

# Follow the cursor through all result pages
all_works = []
while True:
    response = requests.get(base_url, params=params, headers=headers)
    if response.status_code != 200:
        print("Error body from OpenAlex:\n", response.text)
        raise SystemExit("OpenAlex returned a non-200 response.")

    data = response.json()
    results = data.get("results") or []
    all_works.extend(results)
    print(f"Fetched {len(all_works)} of {data['meta'].get('count')} records")

    next_cursor = data["meta"].get("next_cursor")
    if not results or not next_cursor:
        break
    params["cursor"] = next_cursor
    time.sleep(0.2)

# Extract metadata
records_list = []
for work in all_works:
    doi = (work.get("doi") or "").replace("https://doi.org/", "")

    # Skip DOIs of single files inside a dataset (e.g. 10.7910/DVN/XXXXXX/YYYYYY)
    if doi.count("/") == 3:
        continue

    location = work.get("primary_location") or {}
    records_list.append({
        "PID": doi,
        "PID_Type": "DOI" if doi else "",
        "Title": work.get("title") or "",
        "Creators": extract_authors(work),
        "Description": extract_abstract(work),
        "Affiliations": "University of Mannheim",
        "Year": work.get("publication_year"),
        "License": location.get("license") or "",
        "Type": TYPE_MAP.get((work.get("type") or "").lower(), work.get("type") or ""),
        "Source": "OpenAlex",
        "Publisher": extract_publisher(location),
    })

df = pd.DataFrame(records_list)
df.to_csv("../data/openalex.csv", index=False)
print(f"Done! {len(df)} datasets saved to ../data/openalex.csv")
