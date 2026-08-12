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
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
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


def rank_hits(
    scores: dict[str, float],
    unit_map: dict[str, TraceUnit],
    *,
    limit: int,
) -> list[RecallHit]:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    hits: list[RecallHit] = []
    for unit_id, score in ranked:
        unit = unit_map.get(unit_id)
        if unit is None or score <= 0:
            continue
        hits.append(RecallHit(unit=unit, score=score))
        if len(hits) >= limit:
            break
    return hits
