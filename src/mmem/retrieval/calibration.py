from __future__ import annotations

import re
from datetime import datetime

from mmem.hierarchy import Hierarchy
from mmem.models import TraceUnit
from mmem.retrieval.bm25 import RecallHit
from mmem.retrieval.query_profile import QueryProfile
from mmem.substrate.graph_store import GraphSnapshot

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMBER_RE = re.compile(r"\d")
_PATH_RE = re.compile(r"[\\/][\w.\-]+(?:\.[\w]+)?")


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
    *,
    use_weight: bool = False,
) -> dict[str, float]:
    calibrated: dict[str, float] = {}
    for unit_id, score in scores.items():
        if score <= 0:
            continue
        unit = unit_map.get(unit_id)
        if unit is None:
            continue
        if use_weight:
            # Legacy agentmemory-compat boost: multiply by the unit's metadata
            # weight (memory_save sets 2.0). NOT in the paper — its calibration
            # (Eq. 15) ranks by query-profile compatibility only, and metadata
            # serves provenance. Off by default; restore with MMEM_EVIDENCE_WEIGHT=1.
            weight = float(unit.metadata.get("weight", 1.0)) if unit.metadata else 1.0
            score = score * weight
        calibrated[unit_id] = score
    return calibrated


def filter_and_rank(
    scores: dict[str, float],
    profile: QueryProfile,
    unit_map: dict[str, TraceUnit],
    unit_timestamp: dict[str, str],
    *,
    temporal_filter: bool = True,
    subject_bonus: float = 0.05,
    answer_bonus: float = 0.03,
    temporal_bonus: float = 0.05,
) -> dict[str, float]:
    """Eq. 15: deterministic Filter then Rank over the closed evidence set.

    Filter enforces hard constraints: zero-score candidates are dropped and,
    when the query carries an explicit full-date cue, units with a parseable
    timestamp outside that date are removed (boundary/temporal validity).

    Rank re-orders admissible evidence by query-profile compatibility without
    altering content: small deterministic bonuses for subject, answer-type and
    temporal-cue matches. Bonuses stay small so fused evidence scores dominate.
    """
    date_cues = [cue for cue in profile.temporal_cues if _DATE_ONLY_RE.match(cue)]

    filtered: dict[str, float] = {}
    for unit_id, score in scores.items():
        if score <= 0:
            continue
        unit = unit_map.get(unit_id)
        if unit is None:
            continue
        if temporal_filter and date_cues:
            timestamp = unit_timestamp.get(unit_id, "")
            if timestamp:
                try:
                    unit_date = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).date().isoformat()
                    if not any(unit_date == cue for cue in date_cues):
                        continue
                except ValueError:
                    pass  # unparseable timestamp → keep (can't prove violation)
        filtered[unit_id] = score

    if not filtered:
        return {}

    subject = profile.subject.lower() if profile.subject else ""
    answer_type = profile.answer_type
    temporal = " ".join(profile.temporal_cues).lower()

    ranked: dict[str, float] = {}
    for unit_id, score in filtered.items():
        content = unit_map[unit_id].content.lower()
        bonus = 0.0
        if subject and subject in content:
            bonus += subject_bonus
        if answer_type == "number" and _NUMBER_RE.search(content):
            bonus += answer_bonus
        elif answer_type == "path" and _PATH_RE.search(content):
            bonus += answer_bonus
        elif answer_type == "temporal" and temporal and temporal in unit_timestamp.get(unit_id, "").lower():
            bonus += temporal_bonus
        ranked[unit_id] = score + bonus
    return ranked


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
