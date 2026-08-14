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
        "memory_invalidate",
        "memory_reactivate",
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
        session_id: str = "",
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
        supersedes: str = "",
        supersedes_reason: str = "",
    ) -> str:
        metadata = {
            "memory_type": memory_type,
            "concepts": [part.strip() for part in concepts.split(",") if part.strip()],
            "files": [part.strip() for part in files.split(",") if part.strip()],
            "weight": 2.0,
        }
        project_name = project_slug(project or None)
        unit_id = self.observe_trace(
            content=content,
            session_id=session_id,
            project=project_name,
            hook_type="memory_save",
            source_type="curated",
            metadata=metadata,
        )
        # Phase 5B: this save replaces an older unit — mark it superseded so
        # recall resolves chains to the newest live fact. The agent (LLM) can
        # pass supersedes_reason (shown in the recall marker); fall back to an
        # automatic note so the audit trail is never empty.
        supersedes = (supersedes or "").strip()
        if supersedes:
            reason = (supersedes_reason or "").strip() or f"superseded by newer save {unit_id}"
            self.store.set_status(
                supersedes,
                project_name,
                "superseded",
                superseded_by=unit_id,
                reason=reason,
                invalidated_by=session_id,
            )
        return unit_id

    def _unit_project(self, observation_id: str) -> str | None:
        """Locate the project of an observation id (rare, agent-driven op)."""
        for unit in self.store.load_units():
            if unit.id == observation_id:
                return unit.project
        return None

    def invalidate(
        self,
        *,
        observation_id: str,
        reason: str,
        superseded_by: str = "",
        session_id: str = "manual",
    ) -> None:
        """Phase 5B: mark a unit invalid (garbage) or superseded (replaced).

        reason is required (audit); superseded_by points at the live
        replacement so recall can resolve the chain when a query only matches
        the old unit. Soft flag — reactivate() restores.
        """
        if not (reason or "").strip():
            raise ValueError("reason is required to invalidate a unit")
        project = self._unit_project(observation_id)
        if project is None:
            raise ValueError(f"unknown observation_id: {observation_id}")
        status = "superseded" if (superseded_by or "").strip() else "invalid"
        self.store.set_status(
            observation_id,
            project,
            status,
            superseded_by=(superseded_by or "").strip() or None,
            reason=reason,
            invalidated_by=session_id,
        )

    def reactivate(
        self,
        *,
        observation_id: str,
        session_id: str = "manual",
        reason: str = "reactivated by agent",
    ) -> None:
        """Phase 5B: restore an invalidated/superseded unit to active."""
        project = self._unit_project(observation_id)
        if project is None:
            raise ValueError(f"unknown observation_id: {observation_id}")
        self.store.reactivate(
            observation_id,
            reason=reason,
            invalidated_by=session_id,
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
        include_invalid: bool = False,
        include_meta: bool = False,
    ) -> str:
        project_name = project_slug(project or None) if project else None
        hits = self.retriever.recall(
            query, project=project_name, limit=limit,
            include_invalid=include_invalid, include_meta=include_meta,
        )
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
        include_invalid: bool = False,
        include_meta: bool = False,
    ) -> str:
        project_name = project_slug(project or None) if project else None
        hits = self.retriever.recall(
            query, project=project_name, limit=limit,
            include_invalid=include_invalid, include_meta=include_meta,
        )
        if expand_ids.strip() and project_name:
            wanted = {part.strip() for part in expand_ids.split(",") if part.strip()}
            existing = {hit.unit.id for hit in hits}
            units = self.store.load_units(project=project_name)
            unit_map = {unit.id: unit for unit in units}
            for unit in units:
                if unit.id not in wanted or unit.id in existing:
                    continue
                # Phase 5B: explicit ids still honour the status layer —
                # invalid → clear error; superseded → resolve chain live
                # (error when the chain dead-ends at a cycle/invalid).
                if unit.status == "invalid" and not include_invalid:
                    raise ValueError(
                        f"observation {unit.id} is invalid; pass include_invalid=1 to inspect it"
                    )
                if unit.status == "superseded" and not include_invalid:
                    resolved = self.retriever._resolve_superseded(unit.id, unit_map)
                    if resolved is not None:
                        hits.append(RecallHit(unit=resolved, score=0.0, supersedes=unit.id,
                                              supersedes_reason=unit.invalidated_reason))
                        existing.add(resolved.id)
                        continue
                    raise ValueError(
                        f"observation {unit.id} is superseded but has no live "
                        "replacement (cycle or invalid successor); "
                        "pass include_invalid=1 to inspect it"
                    )
                hits.append(RecallHit(unit=unit, score=0.0))
                existing.add(unit.id)
            for neighbor_id in self.retriever.expand_neighbors(
                project_name,
                list(wanted),
                limit=limit,
            ):
                if neighbor_id not in existing:
                    unit = unit_map.get(neighbor_id)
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
        # Phase 5B: expose curation status so agents can judge index hygiene.
        # active = total units minus sidecar-inactive (the sidecar itself only
        # counts units whose status left the default, so its own 'active' row
        # count is meaningless as a health metric).
        counts = self.store.status_counts(project_name)
        inactive = counts["superseded"] + counts["invalid"]
        units = len(self.store.load_units(project=project_name))
        payload["status"] = {
            "active": max(0, units - inactive),
            "superseded": counts["superseded"],
            "invalid": counts["invalid"],
        }
        payload["invalid_ratio"] = round(inactive / units, 4) if units else 0.0
        return json.dumps(payload, ensure_ascii=False, indent=2)
