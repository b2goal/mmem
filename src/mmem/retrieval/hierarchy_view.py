from __future__ import annotations

from datetime import datetime

from mmem.hierarchy import Hierarchy
from mmem.retrieval.query_profile import QueryProfile, tokenize


def _parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _text_blob(unit_ids: list[str], unit_text: dict[str, str]) -> str:
    return " ".join(unit_text.get(unit_id, "") for unit_id in unit_ids)


def _keyword_coverage(keywords: list[str], text: str) -> float:
    if not keywords:
        return 0.0
    lowered = text.lower()
    return sum(1 for keyword in keywords if keyword.lower() in lowered) / len(keywords)


def _temporal_bonus(profile: QueryProfile, timestamp: str) -> float:
    if not profile.temporal_cues:
        return 0.0
    if any(cue in timestamp for cue in profile.temporal_cues):
        return 0.35
    return 0.0


def score_hierarchy_view(
    profile: QueryProfile,
    hierarchy: Hierarchy,
    unit_text: dict[str, str],
    unit_timestamp: dict[str, str],
    lexical_seed: dict[str, float] | None = None,
) -> dict[str, float]:
    lexical_seed = lexical_seed or {}
    scores: dict[str, float] = {}

    # Parent maps: each turn belongs to exactly one window and one episode
    # (windows are contiguous turn chunks, episodes are gap-separated runs), so
    # the O(episodes x windows) / O(turns x windows) scans below collapse to
    # O(1) lookups with identical results.
    turn_to_episode: dict[str, str] = {}
    for episode in hierarchy.episodes:
        for turn_id in episode.turn_ids:
            turn_to_episode[turn_id] = episode.id
    turn_to_window: dict[str, str] = {}
    for window in hierarchy.windows:
        for turn_id in window.turn_ids:
            turn_to_window[turn_id] = window.id

    episode_scores: dict[str, float] = {}
    for episode in hierarchy.episodes:
        blob = _text_blob(episode.unit_ids, unit_text)
        coverage = _keyword_coverage(profile.keywords, blob)
        episode_scores[episode.id] = coverage + (0.2 if profile.subject and profile.subject.lower() in blob.lower() else 0.0)

    window_scores: dict[str, float] = {}
    for window in hierarchy.windows:
        blob = _text_blob(window.unit_ids, unit_text)
        parent = max(
            (
                episode_scores.get(turn_to_episode[turn_id], 0.0)
                for turn_id in window.turn_ids
                if turn_id in turn_to_episode
            ),
            default=0.0,
        )
        window_scores[window.id] = 0.6 * parent + 0.4 * _keyword_coverage(profile.keywords, blob)

    for turn in hierarchy.turns:
        blob = _text_blob(turn.unit_ids, unit_text)
        parent_window = window_scores.get(turn_to_window.get(turn.id, ""), 0.0)
        turn_score = 0.5 * parent_window + 0.5 * _keyword_coverage(profile.keywords, blob)
        if profile.answer_type == "temporal":
            turn_score += _temporal_bonus(profile, turn.timestamp)

        for unit_id in turn.unit_ids:
            unit_score = turn_score + lexical_seed.get(unit_id, 0.0) * 0.25
            unit_score += _temporal_bonus(profile, unit_timestamp.get(unit_id, ""))
            scores[unit_id] = max(scores.get(unit_id, 0.0), unit_score)

        for unit_id in hierarchy.local_spans.get(turn.id, []):
            scores[unit_id] = max(scores.get(unit_id, 0.0), turn_score * 0.85)

    return scores
