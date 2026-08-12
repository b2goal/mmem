from __future__ import annotations

import re
from dataclasses import dataclass, field

_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_RE = re.compile(r'"([^"]{2,80})"|\'([^\']{2,80})\'')
_WH_RE = re.compile(r"\b(?:what|when|where|who|why|how)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_IDENTIFIER_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*(?:[A-Z][a-z0-9]+)+\b"
    r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
    r"|\b[A-Z][A-Z0-9]{1,}\b"
    r"|\b[\w.-]+\.(?:py|ts|tsx|js|json|md)\b"
)


@dataclass
class QueryProfile:
    subject: str = ""
    keywords: list[str] = field(default_factory=list)
    answer_type: str = "text"
    temporal_cues: list[str] = field(default_factory=list)
    boundary: str = ""
    quoted: list[str] = field(default_factory=list)
    identifiers: list[str] = field(default_factory=list)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def build_query_profile(query: str) -> QueryProfile:
    keywords = tokenize(query)
    quoted = [match.group(1) or match.group(2) or "" for match in _QUOTED_RE.finditer(query)]
    quoted = [item.strip() for item in quoted if item.strip()]
    temporal = _DATE_RE.findall(query)
    numbers = _NUMBER_RE.findall(query)

    answer_type = "text"
    lowered = query.lower()
    if any(word in lowered for word in ("when", "date", "time", "timestamp")):
        answer_type = "temporal"
    elif any(word in lowered for word in ("how many", "count", "number")):
        answer_type = "number"
    elif any(word in lowered for word in ("which file", "path", "directory")):
        answer_type = "path"

    subject = quoted[0] if quoted else (keywords[0] if keywords else "")
    if _WH_RE.search(query) and len(keywords) > 1:
        subject = " ".join(keywords[:3])

    identifiers = list(dict.fromkeys(match.group(0) for match in _IDENTIFIER_RE.finditer(query)))

    return QueryProfile(
        subject=subject,
        keywords=keywords,
        answer_type=answer_type,
        temporal_cues=temporal + numbers,
        boundary="",
        quoted=quoted,
        identifiers=identifiers,
    )
