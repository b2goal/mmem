from __future__ import annotations

import json
import logging
from typing import Literal

from mmem.config import Config, project_slug
from mmem.formatting import format_recall_hits, format_sessions, trim_to_token_budget
from mmem.index import ProjectIndexer
from mmem.ingest import observe
from mmem.retrieval import DualViewRetriever, RecallHit
from mmem.store import TraceStore

logger = logging.getLogger("mmem.services")

TOOL_NAMES = sorted(
    [
        "memory_observe",
        "memory_recall",
        "memory_save",
        "memory_sessions",
        "memory_smart_search",
        "zeromem_explain",
    ]
)


class MemoryService:
    def __init__(
        self,
        store: TraceStore | None = None,
        *,
        config: Config | None = None,
    ) -> None:
        self.config = config or Config.from_env()
        self.store = store or TraceStore(root=self.config.root)
        self.retriever = DualViewRetriever(
            self.store,
            dense_seed=self.config.dense_seed,
            settings=self.config.retrieval,
        )
        self.indexer = ProjectIndexer(
            store=self.store,
            graph_store=self.retriever.graph_store,
            root=self.store.root,
        )

    def observe_trace(
        self,
        *,
        content: str,
        session_id: str,
        project: str,
        hook_type: str = "observation",
        source_type: str = "observation",
        metadata: dict | None = None,
    ) -> str:
        unit = observe(
            self.store,
            content=content,
            session_id=session_id,
            project=project_slug(project),
            hook_type=hook_type,
            source_type=source_type,
            metadata=metadata or {},
        )
        if self.config.auto_index:
            try:
                # keep_dense_backend: an observe must never silently flip the
                # dense index between embedders (MCP=hash vs CLI=openvino would
                # otherwise invalidate each other's dense seed).
                # update() is incremental (embeds only new units/entities) —
                # full rebuild() is reserved for `mmem index rebuild`.
                import time as _time

                _t0 = _time.perf_counter()
                self.indexer.update(unit.project, keep_dense_backend=True)
                logger.info(
                    "observe_trace: index update for %r took %.1f ms",
                    unit.project,
                    (_time.perf_counter() - _t0) * 1000,
                )
            except Exception as exc:  # index maintenance must never lose a trace
                logger.warning("index rebuild after observe failed for %r: %s", unit.project, exc)
        return unit.id

    def save_memory(
        self,
        *,
        content: str,
        session_id: str = "manual",
        project: str = "",
        memory_type: str = "fact",
        concepts: str = "",
        files: str = "",
    ) -> str:
        metadata = {
            "memory_type": memory_type,
            "concepts": [part.strip() for part in concepts.split(",") if part.strip()],
            "files": [part.strip() for part in files.split(",") if part.strip()],
            "weight": 2.0,
        }
        return self.observe_trace(
            content=content,
            session_id=session_id,
            project=project_slug(project or None),
            hook_type="memory_save",
            source_type="curated",
            metadata=metadata,
        )

    def list_sessions(self, project: str = "") -> str:
        project_name = project_slug(project or None) if project else None
        return format_sessions(self.store.list_sessions(project=project_name))

    def recall(
        self,
        query: str,
        *,
        limit: int = 10,
        project: str = "",
        token_budget: int = 0,
        format: Literal["full", "compact", "narrative"] = "full",
    ) -> str:
        project_name = project_slug(project or None) if project else None
        hits = self.retriever.recall(query, project=project_name, limit=limit)
        text = format_recall_hits(hits, format=format)
        return trim_to_token_budget(text, token_budget or None)

    def smart_search(
        self,
        query: str,
        *,
        limit: int = 10,
        project: str = "",
        expand_ids: str = "",
        token_budget: int = 0,
        format: Literal["full", "compact", "narrative"] = "full",
    ) -> str:
        project_name = project_slug(project or None) if project else None
        hits = self.retriever.recall(query, project=project_name, limit=limit)
        if expand_ids.strip() and project_name:
            wanted = {part.strip() for part in expand_ids.split(",") if part.strip()}
            existing = {hit.unit.id for hit in hits}
            for unit in self.store.load_units(project=project_name):
                if unit.id in wanted and unit.id not in existing:
                    hits.append(RecallHit(unit=unit, score=0.0))
            for neighbor_id in self.retriever.expand_neighbors(
                project_name,
                list(wanted),
                limit=limit,
            ):
                if neighbor_id not in existing:
                    unit = next(
                        (item for item in self.store.load_units(project=project_name) if item.id == neighbor_id),
                        None,
                    )
                    if unit is not None:
                        hits.append(RecallHit(unit=unit, score=0.0))
                        existing.add(neighbor_id)
        text = format_recall_hits(hits, format=format)
        return trim_to_token_budget(text, token_budget or None)

    def rebuild_index(self, project: str = "") -> str:
        project_name = project_slug(project or None)
        stats = self.indexer.rebuild(project_name)
        return json.dumps(stats.to_dict(), ensure_ascii=False, indent=2)

    def explain(self, query: str = "", project: str = "") -> str:
        project_name = project_slug(project or None)
        payload = self.indexer.explain(project_name, query=query)
        if query and isinstance(self.retriever, DualViewRetriever):
            payload["dual_view"] = self.retriever.explain(query, project=project_name).to_dict()
        return json.dumps(payload, ensure_ascii=False, indent=2)
