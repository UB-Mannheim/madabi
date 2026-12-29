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
