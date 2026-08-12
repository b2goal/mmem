from __future__ import annotations

from mmem.retrieval.query_profile import QueryProfile, tokenize
from mmem.retrieval.scoring import personalized_pagerank
from mmem.substrate.graph_store import GraphSnapshot
from mmem.substrate.ner import extract_entities, normalize_entity


def _entity_matches(query_entity: str, normalized: str) -> bool:
    query_norm = normalize_entity(query_entity)
    if not query_norm or not normalized:
        return False
    return (
        query_norm == normalized
        or query_norm in normalized
        or normalized in query_norm
    )


def _lexical_overlap(keywords: list[str], text: str) -> float:
    if not keywords:
        return 0.0
    doc_tokens = set(tokenize(text))
    return sum(1 for token in keywords if token in doc_tokens) / len(keywords)


def score_graph_view(
    query: str,
    profile: QueryProfile,
    snapshot: GraphSnapshot,
    unit_text: dict[str, str],
    *,
    gamma: float = 0.6,
    dense_seed: dict[str, float] | None = None,
) -> dict[str, float]:
    query_entities = extract_entities(query, use_spacy=False)
    seeds = list(dict.fromkeys(query_entities + profile.keywords + profile.quoted))

    reset: dict[str, float] = {}
    for seed in seeds:
        for entity_id, normalized in snapshot.entities.items():
            if not _entity_matches(seed, normalized):
                continue
            for context_id, weight in snapshot.entity_context.items():
                entity_weight = snapshot.entity_context.get(context_id, {}).get(entity_id, 0.0)
                if entity_weight > 0:
                    reset[context_id] = reset.get(context_id, 0.0) + entity_weight

    if not reset and dense_seed:
        for context_id, score in dense_seed.items():
            if score > 0:
                reset[context_id] = reset.get(context_id, 0.0) + score

    if not reset:
        for context_id, entity_weights in snapshot.entity_context.items():
            lexical = _lexical_overlap(profile.keywords, unit_text.get(context_id, ""))
            if lexical > 0:
                reset[context_id] = lexical

    pagerank = personalized_pagerank(snapshot.adjacency, reset, gamma=gamma)
    if not pagerank:
        return {}

    refined: dict[str, float] = {}
    for context_id, score in pagerank.items():
        lexical = _lexical_overlap(profile.keywords + profile.quoted, unit_text.get(context_id, ""))
        refined[context_id] = score * (1.0 + 0.5 * lexical)
    return refined
