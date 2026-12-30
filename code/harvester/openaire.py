import requests
import pandas as pd


# OpenAIRE Graph API endpoints
org_search_url = "https://api.openaire.eu/graph/v3/organizations"
rp_search_url = "https://api.openaire.eu/graph/v2/researchProducts"

# University of Mannheim
ror_id = "https://ror.org/031bsb921"
page_size = 100


def get_org_id_from_ror(ror_id):
    response = requests.get(org_search_url, params={"pid": ror_id, "pageSize": 1})
    response.raise_for_status()
    results = response.json().get("results", [])
    if not results:
        raise SystemExit(f"No OpenAIRE organization found for ROR {ror_id}.")
    print(f"Found organization: {results[0].get('legalName')} (id={results[0]['id']})")
    return results[0]["id"]


PID_PRIORITY = ("doi", "handle")
TYPE_MAP = {"dataset": "Dataset", "software": "software"}


def extract_pid(product):
    found = {}
    for pid in product.get("pids") or []:
        scheme = (pid.get("scheme") or "").lower()
        value = pid.get("value") or ""
        if scheme and value and scheme not in found:
            found[scheme] = value

    for instance in product.get("instances") or []:
        for alt in instance.get("alternateIdentifiers") or []:
            scheme = (alt.get("scheme") or "").lower()
            value = alt.get("value") or ""
            if scheme and value and scheme not in found:
                found[scheme] = value

    for scheme in PID_PRIORITY:
        if found.get(scheme):
            return found[scheme], "DOI" if scheme == "doi" else scheme.capitalize()
    return "", ""


def extract_authors(product):
    authors = product.get("authors") or []
    return "; ".join(a["fullName"] for a in authors if a.get("fullName"))


def extract_license(product):
    for instance in product.get("instances") or []:
        if instance.get("license"):
            return instance["license"]
    return ""


# Step 1: Resolve the OpenAIRE organization ID
params = {
    "type": "dataset,software",
    "relOrganizationId": get_org_id_from_ror(ror_id),
    "pageSize": page_size,
    "cursor": "*",
}

# Step 2: Follow the cursor through all result pages
all_products = []
while True:
    response = requests.get(rp_search_url, params=params)
    response.raise_for_status()
    data = response.json()
    results = data.get("results") or []
    all_products.extend(results)
    print(f"Fetched {len(all_products)} of {data['header'].get('numFound')} records")

    next_cursor = data["header"].get("nextCursor")
    if not results or not next_cursor:
        break
    params["cursor"] = next_cursor

# Step 3: Extract metadata
records_list = []
for product in all_products:
    pid, pid_type = extract_pid(product)

    # Skip DOIs of single files inside a dataset (e.g. 10.7910/DVN/XXXXXX/YYYYYY)
    if pid_type == "DOI" and pid.count("/") == 3:
        continue

    records_list.append({
        "PID": pid,
        "PID_Type": pid_type,
        "Title": product.get("mainTitle") or "",
        "Creators": extract_authors(product),
        "Description": (product.get("descriptions") or [""])[0],
        "Affiliations": "University of Mannheim",
        "Year": (product.get("publicationDate") or "")[:4],
        "License": extract_license(product),
        "Type": TYPE_MAP.get((product.get("type") or "").lower(), product.get("type") or ""),
        "Source": "OpenAIRE",
        "Publisher": product.get("publisher") or "",
    })

df = pd.DataFrame(records_list)
df.to_csv("../data/openaire.csv", index=False)
print(f"Done! {len(df)} datasets saved to ../data/openaire.csv")
