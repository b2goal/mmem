from __future__ import annotations


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    minimum = min(values)
    maximum = max(values)
    if maximum <= minimum:
        return {key: 1.0 for key in scores}
    return {key: (value - minimum) / (maximum - minimum) for key, value in scores.items()}


def fuse_scores(
    primary: dict[str, float],
    secondary: dict[str, float],
    *,
    rho: float,
) -> dict[str, float]:
    primary_norm = normalize_scores(primary)
    secondary_norm = normalize_scores(secondary)
    keys = set(primary_norm) | set(secondary_norm)
    if primary is secondary:  # pragma: no cover - defensive
        keys = set(primary_norm)
    fused: dict[str, float] = {}
    for key in sorted(keys):
        fused[key] = rho * primary_norm.get(key, 0.0) + (1.0 - rho) * secondary_norm.get(key, 0.0)
    return fused


def personalized_pagerank(
    adjacency: dict[str, list[str]],
    reset: dict[str, float],
    *,
    gamma: float = 0.6,
    iterations: int = 25,
) -> dict[str, float]:
    node_set: set[str] = set(reset)
    for node, neighbors in adjacency.items():
        node_set.add(node)
        node_set.update(neighbors)

    if not node_set:
        return {}

    nodes = sorted(node_set)
    reset_total = sum(reset.values()) or 1.0
    reset = {node: reset.get(node, 0.0) / reset_total for node in nodes}

    out_degree = {node: max(len(adjacency.get(node, [])), 1) for node in nodes}
    pi = dict(reset)

    for _ in range(iterations):
        incoming: dict[str, float] = {node: 0.0 for node in nodes}
        for source in sorted(adjacency):
            neighbors = adjacency[source]
            if source not in pi:
                continue
            share = pi[source] / out_degree[source]
            for target in neighbors:
                incoming[target] = incoming.get(target, 0.0) + share
        pi = {
            node: (1.0 - gamma) * reset.get(node, 0.0) + gamma * incoming.get(node, 0.0)
            for node in nodes
        }
    return pi
