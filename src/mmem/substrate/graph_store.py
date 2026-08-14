from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from mmem.config import data_dir
from mmem.models import TraceUnit, unit_order_key
from mmem.substrate.ner import extract_entities, normalize_entity


@dataclass
class GraphStats:
    entities: int
    context_nodes: int
    entity_context_edges: int
    adjacency_edges: int


@dataclass
class GraphSnapshot:
    adjacency: dict[str, list[str]] = field(default_factory=dict)
    entity_context: dict[str, dict[str, float]] = field(default_factory=dict)
    entities: dict[str, str] = field(default_factory=dict)


class GraphStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._db_path = self.root / "graph.db"
        self._init_db()
        # Snapshot is read from sqlite on every recall (dual-view + structured
        # paths); cache per (project, db mtime) since graph.db only changes on
        # rebuild/import.
        self._snapshot_cache: dict[tuple[str, int], GraphSnapshot] = {}

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    normalized TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entity_context_edges (
                    project TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    context_id TEXT NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (project, entity_id, context_id)
                );
                CREATE TABLE IF NOT EXISTS context_adjacency (
                    project TEXT NOT NULL,
                    from_context_id TEXT NOT NULL,
                    to_context_id TEXT NOT NULL,
                    PRIMARY KEY (project, from_context_id, to_context_id)
                );
                """
            )
            conn.commit()

    def clear_project(self, project: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM entities WHERE project = ?", (project,))
            conn.execute("DELETE FROM entity_context_edges WHERE project = ?", (project,))
            conn.execute("DELETE FROM context_adjacency WHERE project = ?", (project,))
            conn.commit()

    def build_from_units(self, project: str, units: list[TraceUnit]) -> GraphStats:
        self.clear_project(project)
        entity_ids: dict[str, str] = {}
        context_nodes = 0
        entity_edges = 0
        adjacency_edges = 0

        ordered = sorted(units, key=unit_order_key)
        with self._connect() as conn:
            for index, unit in enumerate(ordered):
                context_nodes += 1
                entities = extract_entities(unit.content)
                counts: dict[str, int] = {}
                for entity in entities:
                    normalized = normalize_entity(entity)
                    counts[normalized] = counts.get(normalized, 0) + 1

                total = sum(counts.values()) or 1
                for normalized, count in counts.items():
                    entity_id = entity_ids.get(normalized)
                    if not entity_id:
                        entity_id = f"ent:{project}:{normalized}"
                        entity_ids[normalized] = entity_id
                        conn.execute(
                            "INSERT INTO entities (id, project, name, normalized) VALUES (?, ?, ?, ?)",
                            (entity_id, project, normalized, normalized),
                        )
                    weight = count / total
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO entity_context_edges
                        (project, entity_id, context_id, weight)
                        VALUES (?, ?, ?, ?)
                        """,
                        (project, entity_id, unit.id, weight),
                    )
                    entity_edges += 1

                if index > 0:
                    prev = ordered[index - 1]
                    if prev.session_id == unit.session_id:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO context_adjacency
                            (project, from_context_id, to_context_id)
                            VALUES (?, ?, ?)
                            """,
                            (project, prev.id, unit.id),
                        )
                        adjacency_edges += 1
            conn.commit()

        return GraphStats(
            entities=len(entity_ids),
            context_nodes=context_nodes,
            entity_context_edges=entity_edges,
            adjacency_edges=adjacency_edges,
        )

    def context_ids(self, project: str) -> set[str]:
        """Context (unit) ids already present in the graph.

        A unit is indexed when it appears in either table: units without any
        extracted entity still get an adjacency edge (except the first unit of
        each session), so entity_context_edges alone would under-count them
        and make incremental NER fall back to a full rebuild every time.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT context_id FROM entity_context_edges WHERE project = ?
                UNION
                SELECT DISTINCT from_context_id FROM context_adjacency WHERE project = ?
                UNION
                SELECT DISTINCT to_context_id FROM context_adjacency WHERE project = ?
                """,
                (project, project, project),
            ).fetchall()
        return {row[0] for row in rows}

    def append_units(
        self,
        project: str,
        units: list[TraceUnit],
        known_context_ids: set[str],
    ) -> GraphStats:
        """Incrementally add only the new units' NER + edges to the graph.

        Same per-unit logic as build_from_units() but WITHOUT clearing the
        graph: NER per unit is corpus-independent (extract_entities is
        deterministic per text; weights are count/total within the unit;
        entity ids are project-scoped name-derived, so they never collide
        across projects), so the entities / entity_context_edges produced
        here are identical to a full rebuild.

        SAFE ONLY when new units are appended at the end of their session
        (the observe path). Mid-session insertion would need to rewire the
        old adjacency edge — update() falls back to a full build for that.
        """
        ordered = sorted(units, key=unit_order_key)
        new_ids = {unit.id for unit in ordered if unit.id not in known_context_ids}
        entity_edges = 0
        adjacency_edges = 0
        with self._connect() as conn:
            for index, unit in enumerate(ordered):
                if unit.id not in new_ids:
                    continue
                entities = extract_entities(unit.content)
                counts: dict[str, int] = {}
                for entity in entities:
                    normalized = normalize_entity(entity)
                    counts[normalized] = counts.get(normalized, 0) + 1
                total = sum(counts.values()) or 1
                for normalized, count in counts.items():
                    entity_id = f"ent:{project}:{normalized}"
                    conn.execute(
                        "INSERT OR IGNORE INTO entities (id, project, name, normalized) VALUES (?, ?, ?, ?)",
                        (entity_id, project, normalized, normalized),
                    )
                    weight = count / total
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO entity_context_edges
                        (project, entity_id, context_id, weight)
                        VALUES (?, ?, ?, ?)
                        """,
                        (project, entity_id, unit.id, weight),
                    )
                    entity_edges += 1
                if index > 0:
                    prev = ordered[index - 1]
                    if prev.session_id == unit.session_id:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO context_adjacency
                            (project, from_context_id, to_context_id)
                            VALUES (?, ?, ?)
                            """,
                            (project, prev.id, unit.id),
                        )
                        adjacency_edges += 1
            conn.commit()
        return self.stats(project)

    def stats(self, project: str) -> GraphStats:
        with self._connect() as conn:
            entities = conn.execute(
                "SELECT COUNT(*) FROM entities WHERE project = ?",
                (project,),
            ).fetchone()[0]
            context_nodes = conn.execute(
                "SELECT COUNT(DISTINCT context_id) FROM entity_context_edges WHERE project = ?",
                (project,),
            ).fetchone()[0]
            entity_edges = conn.execute(
                "SELECT COUNT(*) FROM entity_context_edges WHERE project = ?",
                (project,),
            ).fetchone()[0]
            adjacency = conn.execute(
                "SELECT COUNT(*) FROM context_adjacency WHERE project = ?",
                (project,),
            ).fetchone()[0]
        return GraphStats(
            entities=entities,
            context_nodes=context_nodes,
            entity_context_edges=entity_edges,
            adjacency_edges=adjacency,
        )

    def neighbors(self, project: str, context_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT to_context_id FROM context_adjacency
                WHERE project = ? AND from_context_id = ?
                UNION
                SELECT from_context_id FROM context_adjacency
                WHERE project = ? AND to_context_id = ?
                """,
                (project, context_id, project, context_id),
            ).fetchall()
        return [row[0] for row in rows]

    def contexts_for_entities(self, project: str, entities: list[str]) -> dict[str, float]:
        if not entities:
            return {}
        scores: dict[str, float] = {}
        with self._connect() as conn:
            for entity in entities:
                normalized = normalize_entity(entity)
                rows = conn.execute(
                    """
                    SELECT ece.context_id, ece.weight
                    FROM entity_context_edges ece
                    JOIN entities e ON e.id = ece.entity_id
                    WHERE ece.project = ? AND (
                        e.normalized = ? OR e.normalized LIKE ? OR ? LIKE '%' || e.normalized || '%'
                    )
                    """,
                    (project, normalized, f"%{normalized}%", normalized),
                ).fetchall()
                for context_id, weight in rows:
                    scores[context_id] = scores.get(context_id, 0.0) + float(weight)
        return scores

    def load_snapshot(self, project: str) -> GraphSnapshot:
        try:
            db_mtime = self._db_path.stat().st_mtime_ns
        except OSError:
            db_mtime = 0
        cached = self._snapshot_cache.get((project, db_mtime))
        if cached is not None:
            return cached

        snapshot = GraphSnapshot()
        with self._connect() as conn:
            for entity_id, normalized in conn.execute(
                "SELECT id, normalized FROM entities WHERE project = ? ORDER BY id",
                (project,),
            ):
                snapshot.entities[entity_id] = normalized
            for context_id, entity_id, weight in conn.execute(
                """
                SELECT context_id, entity_id, weight FROM entity_context_edges
                WHERE project = ? ORDER BY context_id, entity_id
                """,
                (project,),
            ):
                snapshot.entity_context.setdefault(context_id, {})[entity_id] = float(weight)
            for from_id, to_id in conn.execute(
                """
                SELECT from_context_id, to_context_id FROM context_adjacency
                WHERE project = ? ORDER BY from_context_id, to_context_id
                """,
                (project,),
            ):
                snapshot.adjacency.setdefault(from_id, []).append(to_id)
        self._snapshot_cache[(project, db_mtime)] = snapshot
        return snapshot
