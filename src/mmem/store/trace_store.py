from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir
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
        path = self.root / "projects" / project / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _trace_path(self, project: str, session_id: str) -> Path:
        return self._project_dir(project) / f"{session_id}.jsonl"

    def ensure_session(self, session_id: str, project: str) -> None:
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ? AND project = ?",
                (session_id, project),
            ).fetchone()
            if row:
                return
            conn.execute(
                """
                INSERT INTO sessions (session_id, project, started_at, observation_count)
                VALUES (?, ?, ?, 0)
                """,
                (session_id, project, utc_now_iso()),
            )
            conn.commit()

    def append(self, unit: TraceUnit) -> TraceUnit:
        self.ensure_session(unit.session_id, unit.project)
        trace_path = self._trace_path(unit.project, unit.session_id)
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(unit.to_dict(), ensure_ascii=False) + "\n")
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                UPDATE sessions
                SET observation_count = observation_count + 1
                WHERE session_id = ? AND project = ?
                """,
                (unit.session_id, unit.project),
            )
            conn.commit()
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
        projects_root = self.root / "projects"
        if not projects_root.exists():
            return []
        units: list[TraceUnit] = []
        project_dirs = [projects_root / project] if project else projects_root.iterdir()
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
                        units.append(TraceUnit.from_dict(json.loads(line)))
        return units
