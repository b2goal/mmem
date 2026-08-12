from __future__ import annotations

from mmem.index import ProjectIndexer
from mmem.models import TraceUnit
from mmem.retrieval.bm25 import Bm25Retriever, RecallHit
from mmem.store import TraceStore
from mmem.substrate import GraphStore, extract_entities


class StructuredRetriever:
    """Phase 2 preview: BM25 seeds + graph entity match + adjacency + hierarchy local spans."""

    def __init__(
        self,
        store: TraceStore,
        graph_store: GraphStore | None = None,
        indexer: ProjectIndexer | None = None,
    ) -> None:
        self.store = store
        self.bm25 = Bm25Retriever(store)
        self.graph_store = graph_store or GraphStore(root=store.root)
        self.indexer = indexer or ProjectIndexer(store=store, graph_store=self.graph_store)

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 10,
    ) -> list[RecallHit]:
        if not project:
            return self.bm25.recall(query, project=project, limit=limit)

        hierarchy = self.indexer.load_hierarchy(project)
        if hierarchy is None:
            return self.bm25.recall(query, project=project, limit=limit)

        base_hits = self.bm25.recall(query, project=project, limit=max(limit * 2, 10))
        units = self.store.load_units(project=project)
        unit_map: dict[str, TraceUnit] = {unit.id: unit for unit in units}
        scores: dict[str, float] = {hit.unit.id: hit.score for hit in base_hits}

        for context_id, weight in self.graph_store.contexts_for_entities(
            project, extract_entities(query, use_spacy=False)
        ).items():
            scores[context_id] = scores.get(context_id, 0.0) + weight * 3.0

        for hit in base_hits[:5]:
            for neighbor_id in self.graph_store.neighbors(project, hit.unit.id):
                scores[neighbor_id] = scores.get(neighbor_id, 0.0) + hit.score * 0.35

        unit_to_turn: dict[str, str] = {}
        for turn in hierarchy.turns:
            for unit_id in turn.unit_ids:
                unit_to_turn[unit_id] = turn.id

        for hit in base_hits[:5]:
            turn_id = unit_to_turn.get(hit.unit.id)
            if not turn_id:
                continue
            for unit_id in hierarchy.local_spans.get(turn_id, []):
                scores[unit_id] = scores.get(unit_id, 0.0) + hit.score * 0.25

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        hits: list[RecallHit] = []
        for unit_id, score in ranked:
            if score <= 0:
                continue
            unit = unit_map.get(unit_id)
            if unit is None:
                continue
            hits.append(RecallHit(unit=unit, score=score))
            if len(hits) >= limit:
                break
        return hits
