from __future__ import annotations

from mmem.index.dense_store import DenseStore
from mmem.retrieval.scoring import normalize_scores


def merge_seed_scores(
    *seed_maps: dict[str, float],
    weights: list[float] | None = None,
) -> dict[str, float]:
    if not seed_maps:
        return {}
    if weights is None:
        weights = [1.0] * len(seed_maps)

    merged: dict[str, float] = {}
    for seed, weight in zip(seed_maps, weights, strict=False):
        if not seed:
            continue
        normalized = normalize_scores(seed)
        for unit_id, score in normalized.items():
            merged[unit_id] = merged.get(unit_id, 0.0) + weight * score
    return merged if merged else {}
