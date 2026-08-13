from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from mmem.config import RetrievalConfig, dense_seed_in_retrieval
from mmem.index import ProjectIndexer
from mmem.models import TraceUnit
from mmem.retrieval.bm25 import Bm25Retriever, RecallHit
from mmem.retrieval.calibration import (
    apply_bm25_floor,
    apply_evidence_closure,
    apply_lexical_tiebreak,
    calibrate_scores,
    filter_and_rank,
    rank_hits,
)
from mmem.retrieval.dense import merge_seed_scores
from mmem.retrieval.fusion import fuse_dual_view, top_score_preview
from mmem.retrieval.graph_view import score_graph_view
from mmem.retrieval.hierarchy_view import score_hierarchy_view
from mmem.retrieval.query_profile import build_query_profile
from mmem.retrieval.routing import route_query
from mmem.retrieval.scoring import fuse_scores, normalize_scores
from mmem.store import TraceStore
from mmem.substrate import GraphStore
from mmem.substrate.ner import extract_entities


@dataclass
class DualViewExplanation:
    route: str
    rho: float
    profile: dict
    dense_top: list[dict]
    graph_top: list[dict]
    hierarchy_top: list[dict]
    fused_top: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


# Phase 5B: tool-call envelope of the memory tools themselves (the self-
# referential search loop). Observations whose content is "[memory_*] args=…"
# are meta-noise — the agent searching for state records its own searches and
# those records then out-rank the actual facts (observed 2026-08-13). Other
# tools (bash/edit/task) may be the ONLY evidence of what changed, so they are
# deliberately NOT filtered here.
_META_ENVELOPE_RE = re.compile(r"^\[([A-Za-z0-9_]+)\] args=")
_MEMORY_TOOL_NAMES = frozenset(
    {
        "memory_observe",
        "memory_recall",
        "memory_save",
        "memory_sessions",
        "memory_smart_search",
        "memory_invalidate",
        "memory_reactivate",
        "zeromem_explain",
    }
)
_SUPERSEDE_CHAIN_MAX = 10


class DualViewRetriever:
    """Phase 3+4: dual-view retrieval with optional dense embedding seeds."""

    def __init__(
        self,
        store: TraceStore,
        graph_store: GraphStore | None = None,
        indexer: ProjectIndexer | None = None,
        *,
        rho: float | None = None,
        gamma: float | None = None,
        dense_seed: bool | None = None,
        propagation_steps: int | None = None,
        temporal_filter: bool | None = None,
        subject_bonus: float | None = None,
        answer_bonus: float | None = None,
        temporal_bonus: float | None = None,
        evidence_weight: bool | None = None,
        settings: RetrievalConfig | None = None,
    ) -> None:
        self.store = store
        self.bm25 = Bm25Retriever(store)
        self.graph_store = graph_store or GraphStore(root=store.root)
        self.indexer = indexer or ProjectIndexer(store=store, graph_store=self.graph_store)
        self.settings = settings or RetrievalConfig.from_env()
        self.rho = self.settings.rho if rho is None else rho
        self.gamma = self.settings.gamma if gamma is None else gamma
        self.propagation_steps = (
            self.settings.propagation_steps if propagation_steps is None else propagation_steps
        )
        self.temporal_filter = (
            self.settings.temporal_filter if temporal_filter is None else temporal_filter
        )
        self.subject_bonus = self.settings.subject_bonus if subject_bonus is None else subject_bonus
        self.answer_bonus = self.settings.answer_bonus if answer_bonus is None else answer_bonus
        self.temporal_bonus = self.settings.temporal_bonus if temporal_bonus is None else temporal_bonus
        self.evidence_weight = (
            self.settings.evidence_weight if evidence_weight is None else evidence_weight
        )
        self._dense_seed_enabled = dense_seed if dense_seed is not None else dense_seed_in_retrieval()

    def _load_context(
        self,
        project: str,
    ) -> tuple[list[TraceUnit], dict[str, TraceUnit], dict[str, str], dict[str, str]]:
        units = self.store.load_units(project=project)
        unit_map = {unit.id: unit for unit in units}
        unit_text = {unit.id: unit.content for unit in units}
        unit_timestamp = {unit.id: unit.timestamp for unit in units}
        return units, unit_map, unit_text, unit_timestamp

    def _dense_seed(self, query: str, project: str) -> dict[str, float]:
        if not self._dense_seed_enabled:
            return {}
        if not self.indexer.dense_store.has_index(project):
            return {}
        return self.indexer.dense_store.score(query, project)

    def _entity_alignment(self, query: str, profile: QueryProfile, project: str) -> dict[str, float] | None:
        """Eq. 8: dense alignment of query entity mentions to graph entities.

        Returns None when the dense channel is off or no current entity-vector
        index exists (e.g. hash backend) — the graph view keeps its lexical
        entity matching then.
        """
        if not self._dense_seed_enabled:
            return None
        mentions = list(
            dict.fromkeys(
                mention.strip()
                for mention in extract_entities(query) + profile.keywords + profile.quoted
                if mention and mention.strip()
            )
        )
        if not mentions:
            return None
        alignment = self.indexer.entity_vectors.align_mentions(project, mentions)
        return alignment or None

    # ---------------- Phase 5B curation helpers ----------------

    def _is_meta_observation(self, unit: TraceUnit) -> bool:
        """True for the self-referential memory-tool envelope
        (``[memory_*] args=…`` / ``[zeromem_explain] args=…``)."""
        match = _META_ENVELOPE_RE.match(unit.content)
        if match is None:
            return False
        tool = match.group(1).lower().split("__")[-1]  # mcp__mmem__memory_recall -> memory_recall
        return tool in _MEMORY_TOOL_NAMES

    def _keep(self, unit: TraceUnit, *, include_invalid: bool, include_meta: bool) -> bool:
        if unit.status != "active" and not include_invalid:
            return False
        if not include_meta and self._is_meta_observation(unit):
            return False
        return True

    def _resolve_superseded(self, unit_id: str, unit_map: dict[str, TraceUnit]) -> TraceUnit | None:
        """Follow the ``superseded_by`` chain to the last live (active) unit.

        Depth cap + cycle detection guard against agent mistakes; an invalid
        unit anywhere in the chain hides the whole chain ("invalid wins").
        """
        seen: set[str] = set()
        current = unit_id
        for _ in range(_SUPERSEDE_CHAIN_MAX):
            if current in seen:
                return None  # cycle (A->B->A) — treat as no replacement
            seen.add(current)
            unit = unit_map.get(current)
            if unit is None:
                return None
            if unit.status == "active":
                return unit
            if unit.status == "invalid":
                return None  # invalid wins: never resurrect via a chain
            if not unit.superseded_by:
                return None  # superseded with no pointer — hidden
            current = unit.superseded_by
        return None

    def _mask_hits(self, hits: list[RecallHit], unit_map: dict[str, TraceUnit],
                   *, include_invalid: bool, include_meta: bool) -> list[RecallHit]:
        """Drop inactive / meta units, then slice to the original limit. When a
        superseded unit is the best lexical match — no active match, or one it
        clearly dominates — resolve its chain to the live replacement and
        return it with the supersedes marker."""
        kept = [h for h in hits if self._keep(h.unit, include_invalid=include_invalid,
                                              include_meta=include_meta)]
        superseded = [
            h for h in hits
            if h.unit.status == "superseded" and not include_invalid
        ]
        if superseded:
            best_sup = max(superseded, key=lambda h: h.score)
            best_act = max(kept, key=lambda h: h.score, default=None)
            if best_act is None or best_sup.score > best_act.score:
                resolved = self._resolve_superseded(best_sup.unit.id, unit_map)
                if resolved is not None:
                    return [RecallHit(unit=resolved, score=best_sup.score,
                                      supersedes=best_sup.unit.id,
                                      supersedes_reason=best_sup.unit.invalidated_reason)]
        return kept

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 10,
        include_invalid: bool = False,
        include_meta: bool = False,
    ) -> list[RecallHit]:
        if not project:
            unit_map = {u.id: u for u in self.store.load_units(project=None)}
            hits = self.bm25.recall(query, project=project, limit=max(limit * 2, 10))
            return self._mask_hits(hits, unit_map, include_invalid=include_invalid,
                                   include_meta=include_meta)[:limit]

        hierarchy = self.indexer.load_hierarchy(project)
        if hierarchy is None:
            unit_map = {u.id: u for u in self.store.load_units(project=project)}
            hits = self.bm25.recall(query, project=project, limit=max(limit * 2, 10))
            return self._mask_hits(hits, unit_map, include_invalid=include_invalid,
                                   include_meta=include_meta)[:limit]

        _, unit_map, unit_text, unit_timestamp = self._load_context(project)
        if not unit_map:
            return []

        profile = build_query_profile(query)
        route, _ = route_query(profile)
        rho = self.rho
        snapshot = self.graph_store.load_snapshot(project)

        bm25_hits = self.bm25.recall(query, project=project, limit=max(limit * 2, 10))
        lexical_seed = {hit.unit.id: hit.score for hit in bm25_hits}
        dense_seed = self._dense_seed(query, project)
        combined_seed = (
            merge_seed_scores(
                lexical_seed,
                dense_seed,
                weights=[
                    self.settings.combined_lexical_weight,
                    self.settings.combined_dense_weight,
                ],
            )
            if dense_seed
            else lexical_seed
        )

        entity_alignment = self._entity_alignment(query, profile, project)
        graph_scores = score_graph_view(
            query,
            profile,
            snapshot,
            unit_text,
            gamma=self.gamma,
            dense_seed=dense_seed,
            entity_alignment=entity_alignment,
            propagation_steps=self.propagation_steps,
        )
        hierarchy_scores = score_hierarchy_view(
            profile,
            hierarchy,
            unit_text,
            unit_timestamp,
            lexical_seed=combined_seed,
        )

        if not graph_scores and combined_seed:
            graph_scores = normalize_scores(combined_seed)
        if not hierarchy_scores and combined_seed:
            hierarchy_scores = normalize_scores(combined_seed)

        view_fused = fuse_dual_view(graph_scores, hierarchy_scores, route=route, rho=rho)
        lexical_rho = (
            self.settings.lexical_rho_local if route == "local" else self.settings.lexical_rho_relational
        )
        if combined_seed:
            fused = fuse_scores(normalize_scores(combined_seed), view_fused, rho=lexical_rho)
        else:
            fused = view_fused
        if profile.identifiers and combined_seed:
            fused = apply_bm25_floor(fused, combined_seed, limit=limit, strong=True)
        closed = apply_evidence_closure(
            fused,
            hierarchy=hierarchy,
            snapshot=snapshot,
            top_k=min(5, limit),
            neighbor_factor=self.settings.neighbor_factor,
            span_factor=self.settings.span_factor,
        )
        if profile.identifiers and combined_seed:
            closed = apply_bm25_floor(closed, combined_seed, limit=limit, strong=True)
        closed = apply_lexical_tiebreak(closed, combined_seed)
        calibrated = calibrate_scores(
            filter_and_rank(
                closed,
                profile,
                unit_map,
                unit_timestamp,
                temporal_filter=self.temporal_filter,
                subject_bonus=self.subject_bonus,
                answer_bonus=self.answer_bonus,
                temporal_bonus=self.temporal_bonus,
            ),
            unit_map,
            use_weight=self.evidence_weight,
        )
        # Phase 5B: mask inactive + meta-envelope units BEFORE ranking so the
        # limit stays correct. When the query's LEXICAL matches contain no
        # active unit (only superseded ones), resolve the best chain to its
        # live replacement (with marker) instead of returning propagated noise
        # or nothing — the graph/hierarchy view spreads scores to related
        # units that are not the query's literal match.
        if include_invalid:
            scored = calibrated
        else:
            scored = {uid: s for uid, s in calibrated.items()
                      if unit_map[uid].status == "active"}
        if not include_meta:
            scored = {uid: s for uid, s in scored.items()
                      if not self._is_meta_observation(unit_map[uid])}
        lex = {hit.unit.id: hit.score for hit in bm25_hits}
        kept_lex = [uid for uid in lex if self._keep(unit_map[uid],
                                                     include_invalid=include_invalid,
                                                     include_meta=include_meta)]
        superseded_lex = [uid for uid in lex if unit_map[uid].status == "superseded"]
        if superseded_lex:
            # Resolve when the best superseded lexical match strictly outscores
            # the best active one — the query is really about the old fact
            # (its replacement must surface with a marker instead of being
            # buried under weaker active echoes). Ties (old and new fact share
            # the same wording) keep normal ranking so a direct live match is
            # not mislabelled as a chain resolution.
            best_sup = max(superseded_lex, key=lex.get)
            best_act = max(kept_lex, key=lex.get, default=None)
            if best_act is None or lex[best_sup] > lex[best_act]:
                resolved = self._resolve_superseded(best_sup, unit_map)
                if resolved is not None:
                    return [RecallHit(unit=resolved, score=lex[best_sup],
                                      supersedes=best_sup,
                                      supersedes_reason=unit_map[best_sup].invalidated_reason)]
        if not kept_lex and lex:
            # Every lexical match is hidden and no resolvable superseded chain
            # (cycle / invalid successor) — the answer is intentionally hidden;
            # never return propagated noise instead.
            return []
        return rank_hits(scored, unit_map, limit=limit)

    def explain(
        self,
        query: str,
        *,
        project: str,
    ) -> DualViewExplanation:
        profile = build_query_profile(query)
        route, _ = route_query(profile)
        rho = self.rho
        hierarchy = self.indexer.load_hierarchy(project)
        _, unit_map, unit_text, unit_timestamp = self._load_context(project)
        snapshot = self.graph_store.load_snapshot(project)

        bm25_hits = self.bm25.recall(query, project=project, limit=10)
        lexical_seed = {hit.unit.id: hit.score for hit in bm25_hits}
        dense_seed = self._dense_seed(query, project)
        combined_seed = (
            merge_seed_scores(
                lexical_seed,
                dense_seed,
                weights=[
                    self.settings.combined_lexical_weight,
                    self.settings.combined_dense_weight,
                ],
            )
            if dense_seed
            else lexical_seed
        )

        entity_alignment = self._entity_alignment(query, profile, project)
        graph_scores = score_graph_view(
            query,
            profile,
            snapshot,
            unit_text,
            gamma=self.gamma,
            dense_seed=dense_seed,
            entity_alignment=entity_alignment,
            propagation_steps=self.propagation_steps,
        )
        hierarchy_scores = score_hierarchy_view(
            profile,
            hierarchy,
            unit_text,
            unit_timestamp,
            lexical_seed=combined_seed,
        ) if hierarchy else {}

        if not graph_scores and combined_seed:
            graph_scores = normalize_scores(combined_seed)
        if not hierarchy_scores and combined_seed:
            hierarchy_scores = normalize_scores(combined_seed)

        view_fused = fuse_dual_view(graph_scores, hierarchy_scores, route=route, rho=rho)
        lexical_rho = (
            self.settings.lexical_rho_local if route == "local" else self.settings.lexical_rho_relational
        )
        if combined_seed:
            fused = fuse_scores(normalize_scores(combined_seed), view_fused, rho=lexical_rho)
        else:
            fused = view_fused
        return DualViewExplanation(
            route=route,
            rho=rho,
            profile={
                "subject": profile.subject,
                "keywords": profile.keywords,
                "answer_type": profile.answer_type,
                "temporal_cues": profile.temporal_cues,
                "quoted": profile.quoted,
                "identifiers": profile.identifiers,
            },
            dense_top=top_score_preview(dense_seed, unit_text),
            graph_top=top_score_preview(graph_scores, unit_text),
            hierarchy_top=top_score_preview(hierarchy_scores, unit_text),
            fused_top=top_score_preview(fused, unit_text),
        )

    def expand_neighbors(
        self,
        project: str,
        unit_ids: list[str],
        *,
        limit: int = 10,
    ) -> list[str]:
        snapshot = self.graph_store.load_snapshot(project)
        expanded: list[str] = []
        seen = set(unit_ids)
        for unit_id in unit_ids:
            for neighbor in snapshot.adjacency.get(unit_id, []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    expanded.append(neighbor)
            for source, neighbors in snapshot.adjacency.items():
                if unit_id in neighbors and source not in seen:
                    seen.add(source)
                    expanded.append(source)
            if len(expanded) >= limit:
                break
        return expanded[:limit]
