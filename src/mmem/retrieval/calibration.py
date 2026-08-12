from __future__ import annotations

from mmem.hierarchy import Hierarchy
from mmem.models import TraceUnit
from mmem.retrieval.bm25 import RecallHit
from mmem.substrate.graph_store import GraphSnapshot


def apply_evidence_closure(
    scores: dict[str, float],
    *,
    hierarchy: Hierarchy,
    snapshot: GraphSnapshot,
    top_k: int = 5,
    neighbor_factor: float = 0.35,
    span_factor: float = 0.25,
) -> dict[str, float]:
    if not scores:
        return {}

    expanded = dict(scores)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    unit_to_turn = {
        unit_id: turn.id
        for turn in hierarchy.turns
        for unit_id in turn.unit_ids
    }

    for context_id, score in ranked:
        for neighbor in snapshot.adjacency.get(context_id, []):
            expanded[neighbor] = max(expanded.get(neighbor, 0.0), score * neighbor_factor)
        for source, neighbors in snapshot.adjacency.items():
            if context_id in neighbors:
                expanded[source] = max(expanded.get(source, 0.0), score * neighbor_factor)

        turn_id = unit_to_turn.get(context_id)
        if turn_id:
            for unit_id in hierarchy.local_spans.get(turn_id, []):
                expanded[unit_id] = max(expanded.get(unit_id, 0.0), score * span_factor)

    return expanded


def calibrate_scores(
    scores: dict[str, float],
    unit_map: dict[str, TraceUnit],
) -> dict[str, float]:
    calibrated: dict[str, float] = {}
    for unit_id, score in scores.items():
        if score <= 0:
            continue
        unit = unit_map.get(unit_id)
        if unit is None:
            continue
        weight = float(unit.metadata.get("weight", 1.0)) if unit.metadata else 1.0
        calibrated[unit_id] = score * weight
    return calibrated


def apply_bm25_floor(
    scores: dict[str, float],
    lexical_seed: dict[str, float],
    *,
    limit: int,
    strong: bool = False,
) -> dict[str, float]:
    """Keep top BM25 hits competitive after graph fusion."""
    if not lexical_seed or limit <= 0:
        return scores

    boosted = dict(scores)
    ranked_lex = sorted(lexical_seed.items(), key=lambda item: (-item[1], item[0]))[:limit]
    if not ranked_lex:
        return scores

    if strong:
        max_score = max(boosted.values(), default=1.0)
        max_lex = max(lexical_seed.values()) or 1.0
        for unit_id, lex_score in ranked_lex:
            target = max_score * (lex_score / max_lex) * 0.97
            boosted[unit_id] = max(boosted.get(unit_id, 0.0), target)
        return boosted

    top_lex_ids = [unit_id for unit_id, _ in ranked_lex]
    ranked = sorted(boosted.items(), key=lambda item: (-item[1], item[0]))
    floor = ranked[limit - 1][1] if len(ranked) >= limit else 0.0
    for index, unit_id in enumerate(top_lex_ids):
        boosted[unit_id] = max(boosted.get(unit_id, 0.0), floor + (len(top_lex_ids) - index) * 1e-6)
    return boosted


def apply_lexical_tiebreak(
    scores: dict[str, float],
    lexical_seed: dict[str, float],
    *,
    epsilon: float = 1e-5,
) -> dict[str, float]:
    """Break score ties deterministically in favor of stronger BM25 matches."""
    if not lexical_seed:
        return scores
    max_lex = max(lexical_seed.values()) or 1.0
    boosted = dict(scores)
    for unit_id, lex_score in lexical_seed.items():
        if lex_score <= 0:
            continue
        boosted[unit_id] = boosted.get(unit_id, 0.0) + (lex_score / max_lex) * epsilon
    return boosted


def rank_hits(
    scores: dict[str, float],
    unit_map: dict[str, TraceUnit],
    *,
    limit: int,
) -> list[RecallHit]:
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    hits: list[RecallHit] = []
    for unit_id, score in ranked:
        unit = unit_map.get(unit_id)
        if unit is None or score <= 0:
            continue
        hits.append(RecallHit(unit=unit, score=score))
        if len(hits) >= limit:
            break
    return hits
