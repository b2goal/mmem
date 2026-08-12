from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir, safe_component
from mmem.models import TraceUnit, utc_now_iso


@dataclass
class SessionInfo:
    session_id: str
    project: str
    started_at: str
    ended_at: str | None
    observation_count: int


class TraceStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._db_path = self.root / "mmem.db"
        self._init_db()
        # Cache of parsed units per project key: (project | None) -> (sig, units).
        # load_units() is on the recall hot path (BM25 + dual-view each parse the
        # whole JSONL per query); re-parsing megabytes per query was pure waste.
        # Invalidated when the trace-file signature changes (any append/import).
        self._units_cache: dict[str | None, tuple[tuple[tuple[str, int, int], ...], list[TraceUnit]]] = {}

    def units_signature(self, project: str | None) -> tuple[tuple[str, int, int], ...]:
        projects_root = self.root / "projects"
        if not projects_root.exists():
            return ()
        if project:
            dirs = [projects_root / safe_component(project)]
        else:
            dirs = sorted(d for d in projects_root.iterdir() if d.is_dir())
        sig: list[tuple[str, int, int]] = []
        for project_path in dirs:
            traces_dir = project_path / "traces"
            if not traces_dir.exists():
                continue
            for trace_file in sorted(traces_dir.glob("*.jsonl")):
                try:
                    st = trace_file.stat()
                except OSError:
                    continue
                sig.append((str(trace_file), st.st_mtime_ns, st.st_size))
        return tuple(sig)


    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    observation_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, project)
                )
                """
            )
            conn.commit()

    def _project_dir(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project) / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _trace_path(self, project: str, session_id: str) -> Path:
        return self._project_dir(project) / f"{safe_component(session_id)}.jsonl"

    def ensure_session(self, session_id: str, project: str) -> None:
        with sqlite3.connect(self._db_path) as conn:
            # INSERT OR IGNORE: two concurrent first-appends to the same session
            # would otherwise both try to INSERT and one crashes with a PK
            # conflict (UNIQUE constraint on session_id+project).
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, project, started_at, observation_count)
                VALUES (?, ?, ?, 0)
                """,
                (session_id, project, utc_now_iso()),
            )
            conn.commit()

    def append(self, unit: TraceUnit) -> TraceUnit:
        self.ensure_session(unit.session_id, unit.project)
        trace_path = self._trace_path(unit.project, unit.session_id)
        # One connection + BEGIN IMMEDIATE serializes concurrent appends across
        # processes: SELECT-seq, JSONL append and count UPDATE all happen under
        # the SQLite write lock, so no two observes can read the same count
        # (previously: 2 processes could both SELECT count N -> duplicate seq,
        # and the JSONL write raced the count UPDATE).
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT observation_count FROM sessions WHERE session_id = ? AND project = ?",
                (unit.session_id, unit.project),
            ).fetchone()
            unit.seq = int(row[0]) if row is not None else 0
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(unit.to_dict(), ensure_ascii=False) + "\n")
            conn.execute(
                """
                UPDATE sessions
                SET observation_count = observation_count + 1
                WHERE session_id = ? AND project = ?
                """,
                (unit.session_id, unit.project),
            )
            conn.commit()
        finally:
            conn.close()
        return unit

    def list_sessions(self, project: str | None = None) -> list[SessionInfo]:
        query = "SELECT session_id, project, started_at, ended_at, observation_count FROM sessions"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ?"
            params = (project,)
        query += " ORDER BY started_at DESC"
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            SessionInfo(
                session_id=row[0],
                project=row[1],
                started_at=row[2],
                ended_at=row[3],
                observation_count=row[4],
            )
            for row in rows
        ]

    def load_units(self, project: str | None = None) -> list[TraceUnit]:
        sig = self.units_signature(project)
        cached = self._units_cache.get(project)
        if cached is not None and cached[0] == sig:
            return cached[1]

        projects_root = self.root / "projects"
        if not projects_root.exists():
            return []
        units: list[TraceUnit] = []
        project_dirs = [projects_root / safe_component(project)] if project else projects_root.iterdir()
        # Backfill ordinals from trace-file line order for legacy records whose
        # JSON lacks a seq field (same-timestamp imports would otherwise sort
        # randomly by uuid hex).
        seq_counter: dict[tuple[str, str], int] = {}
        for project_path in project_dirs:
            if not project_path.is_dir():
                continue
            traces_dir = project_path / "traces"
            if not traces_dir.exists():
                continue
            for trace_file in sorted(traces_dir.glob("*.jsonl")):
                with trace_file.open(encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        unit = TraceUnit.from_dict(json.loads(line))
                        key = (unit.project, unit.session_id)
                        if unit.seq is None:
                            unit.seq = seq_counter.get(key, 0)
                        seq_counter[key] = seq_counter.get(key, 0) + 1
                        units.append(unit)
        self._units_cache[project] = (sig, units)
        return units
