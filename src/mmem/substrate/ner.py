from __future__ import annotations

import re
from functools import lru_cache

_QUOTED_RE = re.compile(r'"([^"]{2,80})"|\'([^\']{2,80})\'')
_CAMEL_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")
_UPPER_RE = re.compile(r"\b[A-Z]{2,}\b")
_FILE_RE = re.compile(r"\b[\w./\\-]+\.(?:py|ts|tsx|js|json|md|mjs)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _spacy_nlp():
    import spacy

    return spacy.load("en_core_web_sm")


def _fallback_entities(text: str) -> list[str]:
    entities: list[str] = []
    for match in _QUOTED_RE.finditer(text):
        entities.append(match.group(1) or match.group(2) or "")
    entities.extend(_CAMEL_RE.findall(text))
    entities.extend(_UPPER_RE.findall(text))
    entities.extend(_FILE_RE.findall(text))
    return [entity.strip() for entity in entities if entity and entity.strip()]


def extract_entities(text: str, *, use_spacy: bool = True) -> list[str]:
    if use_spacy:
        try:
            doc = _spacy_nlp()(text)
            entities = [ent.text.strip() for ent in doc.ents if ent.text.strip()]
            if entities:
                return _dedupe_preserve_order(entities)
        except Exception:
            pass
    return _dedupe_preserve_order(_fallback_entities(text))


def normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = normalize_entity(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
