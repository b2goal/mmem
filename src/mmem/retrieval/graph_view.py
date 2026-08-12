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


def _propagate_entity_activations(
    alignment: dict[str, float],
    entity_context: dict[str, dict[str, float]],
    sentence_similarity: dict[str, float],
    *,
    steps: int = 2,
) -> dict[str, float]:
    """Eq. 9: propagate entity activation through co-occurring sentences.

    eta_{t+1}(e') = sum_{e in E_t} eta_t(e) * sum_{z in Z(e) ∩ Z(e')} sim(q, z)

    A sentence is a context node here; Z(e) is the set of contexts containing
    entity e, and sim(q, z) comes from the dense query-context scores. Each
    propagation step replaces the active set with the co-occurrence evidence,
    normalized so activations stay bounded; the caller combines the result with
    the Eq. 8 seeds.
    """
    activations = dict(alignment)
    for _ in range(max(steps, 0)):
        propagated: dict[str, float] = {}
        for entity, eta in activations.items():
            if eta <= 0:
                continue
            for context_id, entities in entity_context.items():
                if entity not in entities:
                    continue
                similarity = sentence_similarity.get(context_id, 0.0)
                if similarity <= 0:
                    continue
                for other in entities:
                    if other == entity:
                        continue
                    propagated[other] = propagated.get(other, 0.0) + eta * similarity
        if not propagated:
            break
        total = sum(propagated.values()) or 1.0
        activations = {other: value / total for other, value in propagated.items()}
    if steps <= 0:
        return {}
    return activations


def score_graph_view(
    query: str,
    profile: QueryProfile,
    snapshot: GraphSnapshot,
    unit_text: dict[str, str],
    *,
    gamma: float = 0.6,
    dense_seed: dict[str, float] | None = None,
    entity_alignment: dict[str, float] | None = None,
    propagation_steps: int = 2,
) -> dict[str, float]:
    """Dual-mode graph view.

    Dense mode (Eq. 8 + Eq. 9): entity_alignment carries the Eq. 8 matched
    entity activations, sentence_similarity is the dense query-context score.
    The PageRank reset combines propagated entity activations (mapped through
    entity-context weights) with dense context priors.

    Lexical mode (fallback, e.g. hash backend): current behavior — substring
    entity matching + dense-seed-only fallback when no entities matched.
    """
    dense_seed = dense_seed or {}

    reset: dict[str, float] = {}
    if entity_alignment:
        propagated = _propagate_entity_activations(
            entity_alignment,
            snapshot.entity_context,
            dense_seed,
            steps=propagation_steps,
        )
        # Combined activation: Eq. 8 seeds + Eq. 9 propagated evidence.
        combined: dict[str, float] = dict(entity_alignment)
        for entity_id, value in propagated.items():
            combined[entity_id] = combined.get(entity_id, 0.0) + value
        for context_id, entities in snapshot.entity_context.items():
            similarity = dense_seed.get(context_id, 0.0)
            for entity_id, weight in entities.items():
                activation = combined.get(entity_id, 0.0)
                if activation <= 0 or weight <= 0:
                    continue
                # entity-context weight × sentence similarity (plan 7.3); when
                # no dense similarity is available fall back to weight only.
                reset[context_id] = reset.get(context_id, 0.0) + activation * weight * (
                    similarity if similarity > 0 else 1.0
                )
    else:
        query_entities = extract_entities(query, use_spacy=False)
        seeds = list(dict.fromkeys(query_entities + profile.keywords + profile.quoted))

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
