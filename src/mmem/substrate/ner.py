from __future__ import annotations

import os
import re
from functools import lru_cache

_QUOTED_RE = re.compile(r'"([^"]{2,80})"|\'([^\']{2,80})\'')
# Accept both ordinary CamelCase and identifiers such as OpenVINO, where the
# final component is an all-caps acronym without a lowercase tail.
_CAMEL_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]*)+\b")
_UPPER_RE = re.compile(r"\b[A-Z]{2,}\b")
_FILE_RE = re.compile(r"\b[\w./\\-]+\.(?:py|ts|tsx|js|json|md|mjs)\b", re.IGNORECASE)


def ner_mode() -> str:
    """Configured NER strategy: regex | spacy | hybrid (default: hybrid).

    hybrid = spaCy multilingual (xx_ent_wiki_sm) ∪ regex patterns. Measured on
    the dogfood corpus (session 3): hybrid adds ~4x Vietnamese entities and
    improves mrr 0.821 → 0.881 on the hash backend with zero recall regressions;
    on BGE-M3 it is neutral (100.0/0.812 vs 100.0/0.815). regex remains an
    escape hatch for fully deterministic identifier-only extraction.
    """
    mode = os.environ.get("MMEM_NER", "hybrid").strip().lower()
    return mode if mode in {"regex", "spacy", "hybrid"} else "hybrid"


@lru_cache(maxsize=1)
def _spacy_nlp():
    import spacy

    model = os.environ.get("MMEM_NER_MODEL", "xx_ent_wiki_sm").strip()
    return spacy.load(model)


def _fallback_entities(text: str) -> list[str]:
    entities: list[str] = []
    for match in _QUOTED_RE.finditer(text):
        entities.append(match.group(1) or match.group(2) or "")
    entities.extend(_CAMEL_RE.findall(text))
    entities.extend(_UPPER_RE.findall(text))
    entities.extend(_FILE_RE.findall(text))
    return [entity.strip() for entity in entities if entity and entity.strip()]


def _spacy_entities(text: str) -> list[str]:
    try:
        doc = _spacy_nlp()(text)
        return [ent.text.strip() for ent in doc.ents if ent.text.strip()]
    except Exception:
        return []


def extract_entities(
    text: str,
    *,
    use_spacy: bool | None = None,
    mode: str | None = None,
) -> list[str]:
    """Extract entity mentions from text.

    mode:
      regex  — lexical patterns only (camelCase, UPPER, files, quoted)
               deterministic, identifier-friendly, language-agnostic (default)
      spacy  — spaCy multilingual NER (xx_ent_wiki_sm by default); falls back
               to regex when the model is unavailable
      hybrid — union of spacy NER and regex patterns (deduped)

    `use_spacy` is kept for backward compatibility and maps to mode "spacy"
    when True, "regex" when False; it loses to an explicit `mode`.
    """
    resolved = mode or ner_mode()
    if use_spacy is not None and mode is None:
        resolved = "spacy" if use_spacy else "regex"

    regex_entities = _fallback_entities(text)
    if resolved == "regex":
        return _dedupe_preserve_order(regex_entities)

    spacy_entities = _spacy_entities(text)
    if resolved == "spacy":
        return _dedupe_preserve_order(spacy_entities) or regex_entities
    if resolved == "hybrid":
        return _dedupe_preserve_order(spacy_entities + regex_entities)
    return _dedupe_preserve_order(regex_entities)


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
