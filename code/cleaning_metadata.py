import pandas as pd
import requests
import re
from bs4 import BeautifulSoup
import ast
import html
from openpyxl import load_workbook
from openpyxl.styles import Font
from helper.normalize import normalize_doi, normalize_title, pid_key

# Load files
metadata_df = pd.read_csv('../data/unified_mannheim_metadata.csv')
openaire_df = pd.read_csv('../data/openaire.csv')
openalex_df = pd.read_csv('../data/openalex.csv')

metadata_df["PID"] = metadata_df["DOI"]
metadata_df["PID_Type"] = "DOI"

# Add OpenAIRE and OpenAlex records that are not in MaDaBi yet
def _pid_keys(df):
    return df.apply(lambda r: pid_key(r["PID"], r["PID_Type"]), axis=1)

def _doi_keys(df):
    keys = _pid_keys(df)
    is_doi = df["PID_Type"].fillna("").str.upper() == "DOI"
    return keys.where(is_doi, "").str.removeprefix("doi:")

def _title_keys(df):
    return df["Title"].apply(normalize_title)

def filter_new_records(df, reference_df):
    """Keep records that are not in reference_df. Records are compared by PID (DOI or Handle),
    so versions with their own PID are kept. Titles are only compared if the PID is missing
    on either side."""
    pids, titles = _pid_keys(df), _title_keys(df)
    ref_pids, ref_titles = _pid_keys(reference_df), _title_keys(reference_df)

    known_pid = (pids != "") & pids.isin(ref_pids)
    known_title = (titles != "") & (
        titles.isin(ref_titles[ref_pids == ""]) | ((pids == "") & titles.isin(ref_titles))
    )
    is_new = ~known_pid & ~known_title

    # Duplicates within the source: same PID, or same title if there is no PID
    keys = pids.where(pids != "", titles)
    return df[is_new & ~keys.where(is_new).duplicated()]

def get_datacite_versions(dois, batch_size=50):
    """Return {DOI: DOIs of its versions} for collective DOIs, e.g. the "all versions" DOI at Zenodo."""
    versions = {}
    for i in range(0, len(dois), batch_size):
        params = {"ids": ",".join(dois[i:i + batch_size]), "page[size]": batch_size}
        response = requests.get("https://api.datacite.org/dois", params=params)
        response.raise_for_status()
        for record in response.json()["data"]:
            versions[normalize_doi(record["id"])] = {
                normalize_doi(rel.get("relatedIdentifier"))
                for rel in record["attributes"].get("relatedIdentifiers") or []
                if rel.get("relationType") == "HasVersion"
            }
    return versions

# MADATA is still part of metadata_df here, so its records are not added again via OpenAIRE or OpenAlex.
# Records found in both sources (OpenAIRE or OpenAlex) are taken from OpenAIRE.
new_records_df = pd.concat([
    filter_new_records(openaire_df, metadata_df),
    filter_new_records(openalex_df, pd.concat([metadata_df, openaire_df]))
], ignore_index=True).drop(columns="Publisher")

# Skip collective DOIs if at least one of their versions is already included.
# DataCite only knows DOIs; Handle rows are left unchanged.
new_dois = _doi_keys(new_records_df)
included_dois = (set(_doi_keys(metadata_df)) | set(new_dois)) - {""}
versions = get_datacite_versions([doi for doi in new_dois if doi])
is_doi = new_records_df["PID_Type"].fillna("").str.upper() == "DOI"
is_collective = is_doi & new_dois.apply(lambda doi: bool(versions.get(doi, set()) & included_dois))
new_records_df = new_records_df[~is_collective]
print(f"New records: {new_records_df['Source'].value_counts().to_dict()}, "
      f"skipped collective DOIs: {is_collective.sum()}")

metadata_df = pd.concat([metadata_df, new_records_df], ignore_index=True)

# Precompiled regex patterns
_RE_CTRL          = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_RE_BSL_ESC       = re.compile(r"\\[nrt]")
_RE_ZWSP          = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060]")
_RE_MD_HEADINGS   = re.compile(r"(?m)^\s*#{1,6}\s*")
_RE_MD_EMPH       = re.compile(r"[*_~`]+")
_RE_WS            = re.compile(r"\s+")
_RE_LISTY_STR     = re.compile(r"^\s*\[\s*['\"]")
_RE_DOI           = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)
_MAX_LEN_DEFAULT  = 10000

_MISSING_TOKEN = "NA"

# Help functions
def _normalize_input(text):
    if text is None or pd.isna(text):
        return None

    if isinstance(text, (bytes, bytearray)):
        try:
            text = text.decode("utf-8", "replace")
        except Exception:
            text = str(text)

    return str(text)

def _apply_missing_token_if_needed(s: str) -> str:
    if s is None:
        return _MISSING_TOKEN

    if _is_missing_after_clean(s):
        return _MISSING_TOKEN

    if s.strip().lower() == "nan":
        return _MISSING_TOKEN

    return s

def _unwrap_listlike_string(s: str) -> str:
    if _RE_LISTY_STR.match(s) and s.rstrip().endswith("]"):
        try:
            parts = ast.literal_eval(s)
            if isinstance(parts, (list, tuple)) and parts:
                first = str(parts[0]).strip()
                if len(first) <= 10 and len(parts) > 1:
                    return str(parts[1]).strip()
                return first
        except Exception:
            return s
    return s

def _decode_html_and_strip_tags(s: str) -> str:
    s = html.unescape(s)
    s = BeautifulSoup(s, "html.parser").get_text(separator=" ")
    return s

def _remove_backslash_escapes(s: str) -> str:
    return _RE_BSL_ESC.sub(" ", s)

def _remove_control_and_zwsp(s: str) -> str:
    s = _RE_CTRL.sub(" ", s)
    s = _RE_ZWSP.sub("", s)
    return s

def _strip_markdown_light(s: str) -> str:
    s = _RE_MD_HEADINGS.sub("", s)
    s = _RE_MD_EMPH.sub("", s)
    return s

def _collapse_whitespace(s: str) -> str:
    return _RE_WS.sub(" ", s).strip()

# Cleaning functions
def _is_missing_after_clean(s: str) -> bool:
    t = s.strip()
    return t == "" or t == "-"

def clean_description(text, *, max_len: int = _MAX_LEN_DEFAULT) -> str:
    s = _normalize_input(text)
    if s is None:
        return _MISSING_TOKEN

    s = s.strip()
    s = _apply_missing_token_if_needed(s)
    if s == _MISSING_TOKEN:
        return s

    s = _unwrap_listlike_string(s)

    s = _decode_html_and_strip_tags(s)

    s = _remove_backslash_escapes(s)
    s = _remove_control_and_zwsp(s)

    s = _strip_markdown_light(s)

    s = _collapse_whitespace(s)

    s = _apply_missing_token_if_needed(s)
    if s == _MISSING_TOKEN:
        return s

    if max_len and len(s) > max_len:
        s = s[:max_len].rstrip() + "…"

    return s

def clean_title(text) -> str:
    s = _normalize_input(text)
    if s is None:
        return _MISSING_TOKEN

    s = s.replace("\n", " ").replace("\r", " ").replace("\t", " ")

    s = _remove_control_and_zwsp(s)

    s = _collapse_whitespace(s)

    s = _apply_missing_token_if_needed(s)

    return s

def clean_doi(value) -> str:
    if value is None or pd.isna(value):
        return _MISSING_TOKEN

    s = str(value).strip()
    if not s:
        return _MISSING_TOKEN

    match = _RE_DOI.search(s)
    if not match:
        return _MISSING_TOKEN

    doi = match.group(1)

    # Remove unwanted trailing characters
    doi = doi.rstrip("',;:\" ")

    if not doi:
        return _MISSING_TOKEN

    return f"https://doi.org/{doi}"

def clean_handle(value) -> str:
    if value is None or pd.isna(value):
        return _MISSING_TOKEN

    s = str(value).strip()
    if not s:
        return _MISSING_TOKEN

    s = re.sub(r"^https?://(hdl\.)?handle\.net/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^hdl:", "", s, flags=re.IGNORECASE).strip()
    if not s:
        return _MISSING_TOKEN

    return f"https://hdl.handle.net/{s}"

def clean_pid(value, pid_type) -> str:
    kind = "" if pid_type is None or (isinstance(pid_type, float) and pd.isna(pid_type)) else str(pid_type).upper()
    if kind == "DOI":
        return clean_doi(value)
    if kind == "HANDLE":
        return clean_handle(value)
    return _MISSING_TOKEN

# Apply cleaning functions
metadata_df["Description"] = metadata_df["Description"].apply(clean_description)
metadata_df["Title"] = metadata_df["Title"].apply(clean_title)
metadata_df["PID"] = [
    clean_pid(value, pid_type)
    for value, pid_type in zip(metadata_df["PID"], metadata_df["PID_Type"])
]
metadata_df = metadata_df.drop(columns=["DOI"])

# Reorder cols
desired_order = [
    "PID",
    "PID_Type",
    "Type",
    "Title",
    "Creators",
    "Description",
    "Affiliations",    
    "Year",
    "License"
]

existing_order = [col for col in desired_order if col in metadata_df.columns]
remaining_cols = [col for col in metadata_df.columns if col not in existing_order]
metadata_df = metadata_df[existing_order + remaining_cols]

# Ensure NA is consistent
metadata_df["Description"] = metadata_df["Description"].fillna(_MISSING_TOKEN)

# Add cols
metadata_df.insert(len(metadata_df.columns), "Anmerkungen", "")
metadata_df.insert(len(metadata_df.columns), "Projekt", "")
metadata_df.insert(len(metadata_df.columns), "Längsschnittstudie", "")
metadata_df.insert(0, "Status", "")
metadata_df.insert(1, "MADATA-ID", "")

# Delet col
metadata_df = metadata_df.drop(columns=["Date"])

# Delet MADATA metadata
metadata_df = metadata_df[~metadata_df["Source"].str.contains(r"\bMADATA\b", case=False, na=False)]


# Save to CSV
metadata_df.to_csv('../data/unified_mannheim_metadata_cleaned.csv', index=False)
# Save to JSON
metadata_df.to_json("../data/unified_mannheim_metadata_cleaned.json", orient="records")

# Save to XLSX with hyperlink objects for col PID
excel_path = '../data/unified_mannheim_metadata_cleaned.xlsx'
metadata_df.to_excel(excel_path, index=False, sheet_name='Datenbibliografie')

wb = load_workbook(excel_path)
ws = wb['Datenbibliografie']

pid_col_idx = metadata_df.columns.get_loc("PID") + 1
link_font = Font(color="0000EE", underline="single")

for row_idx in range(2, ws.max_row + 1):  # row 1 = header
    cell = ws.cell(row=row_idx, column=pid_col_idx)
    value = cell.value

    if isinstance(value, str) and value and value != _MISSING_TOKEN:
        cell.hyperlink = value
        cell.font = link_font

wb.save(excel_path)

print("Cleaned unified metadata saved to ../data/unified_mannheim_metadata_cleaned.csv")
