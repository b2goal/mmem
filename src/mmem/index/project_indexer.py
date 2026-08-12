from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir
from mmem.hierarchy import EpisodeNode, Hierarchy, TurnNode, WindowNode, build_hierarchy
from mmem.models import TraceUnit
from mmem.store import TraceStore
from mmem.substrate import GraphStore, GraphStats


@dataclass
class IndexStats:
    project: str
    units: int
    graph: GraphStats
    turns: int
    windows: int
    episodes: int
    local_spans: int

    def to_dict(self) -> dict:
        return {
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


class ProjectIndexer:
    def __init__(
        self,
        store: TraceStore | None = None,
        graph_store: GraphStore | None = None,
        root: Path | None = None,
    ) -> None:
        self.root = root or data_dir()
        self.store = store or TraceStore(root=self.root)
        self.graph_store = graph_store or GraphStore(root=self.root)

    def _hierarchy_path(self, project: str) -> Path:
        path = self.root / "projects" / project
        path.mkdir(parents=True, exist_ok=True)
        return path / "hierarchy.json"

    def rebuild(self, project: str) -> IndexStats:
        units = self.store.load_units(project=project)
        graph_stats = self.graph_store.build_from_units(project, units)
        hierarchy = build_hierarchy(units)
        self._hierarchy_path(project).write_text(
            json.dumps(hierarchy.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return IndexStats(
            project=project,
            units=len(units),
            graph=graph_stats,
            turns=len(hierarchy.turns),
            windows=len(hierarchy.windows),
            episodes=len(hierarchy.episodes),
            local_spans=len(hierarchy.local_spans),
        )

    def load_hierarchy(self, project: str) -> Hierarchy | None:
        path = self._hierarchy_path(project)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return Hierarchy(
            turns=[TurnNode(**item) for item in data.get("turns", [])],
            windows=[WindowNode(**item) for item in data.get("windows", [])],
            episodes=[EpisodeNode(**item) for item in data.get("episodes", [])],
            local_spans=data.get("local_spans", {}),
        )

    def explain(self, project: str, query: str = "") -> dict:
        hierarchy_path = self._hierarchy_path(project)
        hierarchy_data = None
        if hierarchy_path.exists():
            hierarchy_data = json.loads(hierarchy_path.read_text(encoding="utf-8"))
        graph_stats = self.graph_store.stats(project)
        units = self.store.load_units(project=project)
        return {
            "project": project,
            "query": query,
            "indexed": hierarchy_path.exists(),
            "units": len(units),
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
            "routing": "not_indexed" if not hierarchy_path.exists() else "pending_phase_3",
        }
