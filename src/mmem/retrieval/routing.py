from __future__ import annotations

from mmem.retrieval.query_profile import QueryProfile

RELATIONAL_HINTS = {
    "graph",
    "entity",
    "relation",
    "across",
    "connect",
    "between",
    "multi",
    "hop",
    "pagerank",
    "distributed",
}
LOCAL_HINTS = {
    "recent",
    "last",
    "session",
    "turn",
    "local",
    "nearby",
    "before",
    "after",
    "timestamp",
    "when",
    "temporal",
}


def route_query(profile: QueryProfile, *, override: str | None = None) -> tuple[str, float]:
    if override in {"relational", "local"}:
        return override, 0.6

    keywords = set(profile.keywords)
    relational = len(keywords & RELATIONAL_HINTS)
    local = len(keywords & LOCAL_HINTS) + (1 if profile.temporal_cues else 0)
    if profile.answer_type in {"temporal", "number"}:
        local += 1
    if {"brainstorm", "architecture", "decisions"} & keywords:
        local += 2
    if {"one", "by"}.issubset(keywords):
        local += 1

    if relational > local:
        return "relational", 0.6
    if local > relational:
        return "local", 0.6
    return "relational", 0.6
