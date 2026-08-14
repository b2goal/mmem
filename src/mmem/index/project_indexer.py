from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir, safe_component
from mmem.embed import get_embedder
from mmem.hierarchy import EpisodeNode, Hierarchy, TurnNode, WindowNode, build_hierarchy
from mmem.index.dense_store import DenseIndexMeta, DenseStore
from mmem.substrate.graph_store import is_graph_unit
from mmem.index.entity_vectors import EntityVectorMeta, EntityVectorStore
from mmem.models import TraceUnit, unit_order_key
from mmem.store import TraceStore
from mmem.substrate import GraphStore, GraphStats

logger = logging.getLogger("mmem.index")


@dataclass
class IndexStats:
    project: str
    units: int
    graph: GraphStats
    turns: int
    windows: int
    episodes: int
    local_spans: int
    dense: DenseIndexMeta | None = None
    entity_vectors: EntityVectorMeta | None = None

    def to_dict(self) -> dict:
        payload = {
            "project": self.project,
            "units": self.units,
            "graph": {
                "entities": self.graph.entities,
                "context_nodes": self.graph.context_nodes,
                "entity_context_edges": self.graph.entity_context_edges,
                "adjacency_edges": self.graph.adjacency_edges,
            },
            "hierarchy": {
                "turns": self.turns,
                "windows": self.windows,
                "episodes": self.episodes,
                "local_spans": self.local_spans,
            },
        }
        if self.dense is not None:
            payload["dense"] = self.dense.to_dict()
        if self.entity_vectors is not None:
            payload["entity_vectors"] = self.entity_vectors.to_dict()
        return payload


class ProjectIndexer:
    def __init__(
        self,
        store: TraceStore | None = None,
        graph_store: GraphStore | None = None,
        root: Path | None = None,
    ) -> None:
        if root is None:
            root = store.root if store is not None else data_dir()
        self.root = root
        self.store = store or TraceStore(root=root)
        self.graph_store = graph_store or GraphStore(root=root)
        self.dense_store = DenseStore(root=root)
        self.entity_vectors = EntityVectorStore(root=root)
        # hierarchy.json is re-read on every recall (dual-view + structured
        # paths); cache per (project, mtime) since it only changes on rebuild.
        self._hierarchy_cache: dict[tuple[str, int], Hierarchy] = {}

    @staticmethod
    def _stage(name: str, t0: float) -> float:
        """Log a named stage's duration (ms) and return the new clock."""
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("index.update: %-28s %8.1f ms", name, elapsed)
        return time.perf_counter()

    def _write_hierarchy(self, project: str, payload: dict) -> None:
        """Atomic hierarchy.json write (tmp + os.replace) so a mid-write crash
        never leaves a torn JSON that recall would fail to parse."""
        import os

        path = self._hierarchy_path(project)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _hierarchy_path(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project)
        path.mkdir(parents=True, exist_ok=True)
        return path / "hierarchy.json"

    def rebuild(
        self,
        project: str,
        *,
        keep_dense_backend: bool = False,
    ) -> IndexStats:
        units = self.store.load_units(project=project)
        graph_stats = self.graph_store.build_from_units(project, units)
        hierarchy = build_hierarchy(units)
        snapshot = self.graph_store.load_snapshot(project)

        # Split-brain guard: the auto-index path must not silently flip the
        # dense index between embedders. The MCP server runs with
        # MMEM_EMBED_BACKEND=hash while the CLI uses openvino — if whichever
        # process observes last rebuilt the dense index, the other path's
        # recall hits the stale-index guard and loses its dense seed entirely.
        # keep_dense_backend keeps the existing backend's vectors (new units
        # join at the next explicit `mmem index rebuild`); only explicit
        # rebuilds may switch backends.
        dense_meta: DenseIndexMeta | None = None
        entity_meta: EntityVectorMeta | None = None
        existing_dense = self.dense_store.load_meta(project)
        embedder_name = get_embedder().name
        if keep_dense_backend and existing_dense and existing_dense.backend != embedder_name:
            dense_meta = existing_dense
            entity_meta = self.entity_vectors.load_meta(project)
            logger.warning(
                "keeping dense index backend %s (observer backend %s); "
                "new units join at the next explicit `mmem index rebuild`",
                existing_dense.backend,
                embedder_name,
            )
        else:
            dense_meta = self.dense_store.build(project, units)
            entity_meta = self.entity_vectors.build(project, snapshot.entities)

        self._write_hierarchy(project, hierarchy.to_dict())
        return IndexStats(
            project=project,
            units=len(units),
            graph=graph_stats,
            turns=len(hierarchy.turns),
            windows=len(hierarchy.windows),
            episodes=len(hierarchy.episodes),
            local_spans=len(hierarchy.local_spans),
            dense=dense_meta,
            entity_vectors=entity_meta,
        )

    def update(
        self,
        project: str,
        *,
        keep_dense_backend: bool = True,
    ) -> IndexStats:
        """Incremental index maintenance for the observe path.

        Full rebuild() embeds the whole corpus + entity graph on every
        observe — tens of seconds of bge-m3 inference at 14K units and the
        cause of the long, RAM-heavy memory_save. update() rebuilds the
        CPU-only parts (graph + hierarchy, no model inference) and embeds
        ONLY the units/entities not yet in the dense indexes, appending to
        the existing vectors.

        Falls back to a full rebuild when no dense index exists yet or the
        existing backend differs (split-brain guard).
        """
        t0 = time.perf_counter()
        t_start = t0
        units = self.store.load_units(project=project)
        t0 = self._stage("load_units", t0)

        known_contexts = self.graph_store.context_ids(project)
        existing_units = {unit.id for unit in units}
        safe_incremental = bool(known_contexts)
        if safe_incremental:
            # Incremental NER is safe only when new units are appended at the
            # end of their session (observe path). Detect mid-session inserts:
            # any new unit that sorts before an already-indexed unit of the
            # same session would need adjacency rewiring -> full rebuild.
            new_unit_ids = existing_units - known_contexts
            for unit in units:
                if unit.id not in new_unit_ids:
                    continue
                # Tool-call envelopes / session events are never graph units
                # (is_graph_unit) — they contribute no NER or adjacency, so
                # their position can't require adjacency rewiring. Only graph
                # units can be mid-session inserts.
                if not is_graph_unit(unit):
                    continue
                session_units = [u for u in units if u.session_id == unit.session_id]
                max_known_key = max(
                    (unit_order_key(u) for u in session_units if u.id in known_contexts),
                    default=None,
                )
                if max_known_key is not None and unit_order_key(unit) < max_known_key:
                    logger.info(
                        "index.update: mid-session insert for %r -> full graph rebuild",
                        unit.id,
                    )
                    safe_incremental = False
                    break

        if safe_incremental:
            graph_stats = self.graph_store.append_units(project, units, known_contexts)
            t0 = self._stage("graph append (NER new only)", t0)
        else:
            graph_stats = self.graph_store.build_from_units(project, units)
            t0 = self._stage("graph (NER + adjacency)", t0)
        hierarchy = build_hierarchy(units)
        t0 = self._stage("build_hierarchy", t0)
        snapshot = self.graph_store.load_snapshot(project)
        t0 = self._stage("load_snapshot", t0)

        existing_dense = self.dense_store.load_meta(project)
        embedder_name = get_embedder().name
        dense_meta: DenseIndexMeta | None = None
        entity_meta: EntityVectorMeta | None = None
        if keep_dense_backend and existing_dense and existing_dense.backend != embedder_name:
            # Split-brain guard: never flip the dense backend from the observe
            # path — keep existing vectors; new units join on explicit rebuild.
            dense_meta = existing_dense
            entity_meta = self.entity_vectors.load_meta(project)
            logger.warning(
                "keeping dense index backend %s (observer backend %s); "
                "new units join at the next explicit `mmem index rebuild`",
                existing_dense.backend,
                embedder_name,
            )
        elif existing_dense is None or not self.dense_store.has_index(project):
            dense_meta = self.dense_store.build(project, units)
            t0 = self._stage("dense build (full)", t0)
            entity_meta = self.entity_vectors.build(project, snapshot.entities)
            t0 = self._stage("entity build (full)", t0)
        else:
            dense_meta = self.dense_store.update(project, units)
            t0 = self._stage("dense update (new only)", t0)
            entity_meta = self.entity_vectors.update(project, snapshot.entities)
            t0 = self._stage("entity update (new only)", t0)
            if dense_meta is None or entity_meta is None:
                # update() bailed (backend mismatch / no index) — full rebuild.
                logger.info("index.update: falling back to full rebuild")
                dense_meta = self.dense_store.build(project, units)
                t0 = self._stage("dense build (full fallback)", t0)
                entity_meta = self.entity_vectors.build(project, snapshot.entities)
                t0 = self._stage("entity build (full fallback)", t0)

        self._write_hierarchy(project, hierarchy.to_dict())
        self._stage("write hierarchy.json", t0)
        logger.info(
            "index.update: done in %.1f ms (units=%d dense=%s entity=%s)",
            (time.perf_counter() - t_start) * 1000,
            len(units),
            dense_meta.backend if dense_meta else "none",
            entity_meta.vectors if entity_meta else 0,
        )
        return IndexStats(
            project=project,
            units=len(units),
            graph=graph_stats,
            turns=len(hierarchy.turns),
            windows=len(hierarchy.windows),
            episodes=len(hierarchy.episodes),
            local_spans=len(hierarchy.local_spans),
            dense=dense_meta,
            entity_vectors=entity_meta,
        )

    def load_hierarchy(self, project: str) -> Hierarchy | None:
        path = self._hierarchy_path(project)
        if not path.exists():
            return None
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = 0
        cached = self._hierarchy_cache.get((project, mtime))
        if cached is not None:
            return cached
        data = json.loads(path.read_text(encoding="utf-8"))
        hierarchy = Hierarchy(
            turns=[TurnNode(**item) for item in data.get("turns", [])],
            windows=[WindowNode(**item) for item in data.get("windows", [])],
            episodes=[EpisodeNode(**item) for item in data.get("episodes", [])],
            local_spans=data.get("local_spans", {}),
        )
        self._hierarchy_cache[(project, mtime)] = hierarchy
        return hierarchy

    def explain(self, project: str, query: str = "") -> dict:
        hierarchy_path = self._hierarchy_path(project)
        hierarchy_data = None
        if hierarchy_path.exists():
            hierarchy_data = json.loads(hierarchy_path.read_text(encoding="utf-8"))
        graph_stats = self.graph_store.stats(project)
        units = self.store.load_units(project=project)
        dense_meta = self.dense_store.load_meta(project)
        entity_meta = self.entity_vectors.load_meta(project)
        indexed_units = (
            sum(len(turn.get("unit_ids", [])) for turn in hierarchy_data.get("turns", []))
            if hierarchy_data
            else 0
        )
        payload = {
            "project": project,
            "query": query,
            "indexed": hierarchy_path.exists(),
            "units": len(units),
            "indexed_units": indexed_units,
            "stale": hierarchy_path.exists() and indexed_units != len(units),
            "graph": {
                "entities": graph_stats.entities,
                "context_nodes": graph_stats.context_nodes,
                "entity_context_edges": graph_stats.entity_context_edges,
                "adjacency_edges": graph_stats.adjacency_edges,
            },
            "hierarchy": {
                "turns": len(hierarchy_data["turns"]) if hierarchy_data else 0,
                "windows": len(hierarchy_data["windows"]) if hierarchy_data else 0,
                "episodes": len(hierarchy_data["episodes"]) if hierarchy_data else 0,
                "local_spans": len(hierarchy_data.get("local_spans", {})) if hierarchy_data else 0,
            },
            "dense": dense_meta.to_dict() if dense_meta else None,
            "entity_vectors": entity_meta.to_dict() if entity_meta else None,
            "routing": "not_indexed" if not hierarchy_path.exists() else "dual_view_dense",
        }
        return payload
