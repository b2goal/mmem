from __future__ import annotations

from mmem.retrieval.scoring import fuse_scores, normalize_scores


def fuse_dual_view(
    graph_scores: dict[str, float],
    hierarchy_scores: dict[str, float],
    *,
    route: str,
    rho: float,
) -> dict[str, float]:
    if route == "local":
        return fuse_scores(hierarchy_scores, graph_scores, rho=rho)
    return fuse_scores(graph_scores, hierarchy_scores, rho=rho)


def top_score_preview(scores: dict[str, float], unit_text: dict[str, str], *, limit: int = 5) -> list[dict]:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    preview: list[dict] = []
    for unit_id, score in ranked:
        text = unit_text.get(unit_id, "").replace("\n", " ")[:120]
        preview.append({"unit_id": unit_id, "score": round(score, 4), "preview": text})
    return preview


__all__ = ["fuse_dual_view", "normalize_scores", "top_score_preview"]
