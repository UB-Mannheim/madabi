import re
import unicodedata


_RE_DOI = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)
_MISSING_DOI_TOKENS = {"", "nan", "none", "na", "n/a", "null", "doi:na"}


def extract_doi_from_text(value):
    """Extract the first DOI from a string (URL, prose, trailing punctuation)."""
    match = _RE_DOI.search(str(value))
    return match.group(1).rstrip("',;:\" ") if match else ""


def normalize_doi(raw):
    """Normalize a DOI for comparison: no URL prefix, lower case. Version suffixes (.v1) are kept."""
    s = str(raw).strip().lower()
    if s in _MISSING_DOI_TOKENS:
        return ""
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi[:\s=]+", "", s).strip()
    return "" if s in _MISSING_DOI_TOKENS else s


def normalize_handle(raw):
    """Normalize a Handle for comparison: no URL or hdl: prefix."""
    s = str(raw).strip()
    if s.lower() in _MISSING_DOI_TOKENS:
        return ""
    s = re.sub(r"^https?://(hdl\.)?handle\.net/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^hdl:", "", s, flags=re.IGNORECASE).strip()
    return "" if s.lower() in _MISSING_DOI_TOKENS else s


def pid_key(value, pid_type):
    """Comparison key that keeps DOI and Handle namespaces apart."""
    kind = str(pid_type).strip().upper()
    if kind == "DOI":
        doi = normalize_doi(extract_doi_from_text(value) or value)
        return f"doi:{doi}" if doi else ""
    if kind == "HANDLE":
        handle = normalize_handle(value)
        return f"handle:{handle}" if handle else ""
    return ""


def normalize_title(raw):
    """Normalize a title for comparison: no accents, punctuation or trailing parentheses, lower case."""
    s = str(raw).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower().strip()
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
