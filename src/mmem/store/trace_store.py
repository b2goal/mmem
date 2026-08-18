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
        # Phase 5B: monotonic counter bumped on every sidecar status change so
        # downstream caches keyed on trace-file signature (which sidecar writes
        # don't touch) can also detect staleness.
        self._status_version = 0

    def status_version(self) -> int:
        return self._status_version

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unit_status (
                    observation_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT,
                    invalidated_at TEXT,
                    invalidated_reason TEXT,
                    invalidated_by TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS project_generation (
                    project TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS project_content_generation (
                    project TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def project_generation(self, project: str | None = None) -> tuple[tuple[str, int], ...]:
        """Return the durable mutation generation used by cross-process readers."""
        query = "SELECT project, generation FROM project_generation"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ?"
            params = (safe_component(project),)
        query += " ORDER BY project"
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        if project and not rows:
            return ((safe_component(project), 0),)
        return tuple((str(name), int(generation)) for name, generation in rows)

    def project_content_generation(self, project: str | None = None) -> tuple[tuple[str, int], ...]:
        """Return the durable append/content generation used by dense artifacts."""
        query = "SELECT project, generation FROM project_content_generation"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ?"
            params = (safe_component(project),)
        query += " ORDER BY project"
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        if project and not rows:
            return ((safe_component(project), 0),)
        return tuple((str(name), int(generation)) for name, generation in rows)

    def _project_dir(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project) / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _trace_path(self, project: str, session_id: str) -> Path:
        # Session-less units (callers that honestly omit session_id, e.g. the
        # hook bridge on cache miss) share one clearly-named file per project
        # instead of falling into safe_component's generic "default" name.
        component = safe_component(session_id) if session_id else "no-session"
        return self._project_dir(project) / f"{component}.jsonl"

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
            payload = json.dumps(unit.to_dict(), ensure_ascii=False) + "\n"
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(payload)
            conn.execute(
                """
                UPDATE sessions
                SET observation_count = observation_count + 1
                WHERE session_id = ? AND project = ?
                """,
                (unit.session_id, unit.project),
            )
            conn.execute(
                """
                INSERT INTO project_generation (project, generation) VALUES (?, 1)
                ON CONFLICT(project) DO UPDATE SET generation = generation + 1
                """,
                (unit.project,),
            )
            conn.execute(
                """
                INSERT INTO project_content_generation (project, generation) VALUES (?, 1)
                ON CONFLICT(project) DO UPDATE SET generation = generation + 1
                """,
                (unit.project,),
            )
            conn.commit()
        finally:
            conn.close()
        # Keep the in-memory units cache current so the observe path's
        # load_units() doesn't re-parse the whole corpus after every append.
        self._patch_units_cache(unit, trace_path, payload)
        return unit

    def _patch_units_cache(self, unit: TraceUnit, trace_path: Path, payload: str) -> None:
        """Incrementally update the units cache after an append (observe path).

        The cache stores per-file unit lists, so an append only needs to
        extend one list — no corpus re-parse. The patch is applied ONLY when
        the trace-file signature differs from the cached one by exactly this
        append: the appended file's tail must be our payload (newline-agnostic,
        so text-mode CRLF translation on Windows is tolerated) and every other
        file must be untouched. Any external change (another process appending
        to any trace file) drops the cache entry instead, falling back to the
        normal signature-miss full re-parse — the cache can never be poisoned.
        """
        try:
            size = trace_path.stat().st_size
            window = len(payload.encode("utf-8")) + 4
            with trace_path.open("rb") as fh:
                fh.seek(max(0, size - window))
                tail = fh.read().decode("utf-8", errors="replace")
            tail_ok = tail.replace("\r\n", "\n").endswith(payload)
        except OSError:
            tail_ok = False
        path_key = str(trace_path)  # units_signature stores paths as str
        for key in (unit.project, None):
            cached = self._units_cache.get(key)
            if cached is None:
                continue
            old_sig, files = cached
            old_entries = {path: (mtime, size) for path, mtime, size in old_sig}
            current_sig = self.units_signature(key)
            current_entries = {path: (mtime, size) for path, mtime, size in current_sig}
            safe = tail_ok
            if safe:
                for path, mtime, size in current_sig:
                    if path == path_key:
                        continue
                    if old_entries.get(path) != (mtime, size):
                        safe = False  # another file changed externally
                        break
            if safe and set(current_entries) - {path_key} != set(old_entries) - {path_key}:
                safe = False  # a file appeared/disappeared
            if safe:
                files.setdefault(trace_path, []).append(unit)
                self._units_cache[key] = (current_sig, files)
                continue
            self._units_cache.pop(key, None)

    def set_status(
        self,
        observation_id: str,
        project: str,
        status: str,
        *,
        superseded_by: str | None = None,
        reason: str | None = None,
        invalidated_by: str | None = None,
    ) -> None:
        """Phase 5B: upsert the curation status of a unit in the sidecar.

        status must be one of active|superseded|invalid; a transition away from
        ``active`` requires a non-empty reason (audit trail). The JSONL trace
        file is never rewritten — the sidecar is the single source of truth.
        """
        if status not in ("active", "superseded", "invalid"):
            raise ValueError(f"invalid status: {status!r} (want active|superseded|invalid)")
        if status != "active" and not (reason or "").strip():
            raise ValueError("reason is required when changing status away from active")
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO unit_status (
                    observation_id, project, status, superseded_by,
                    invalidated_at, invalidated_reason, invalidated_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(observation_id) DO UPDATE SET
                    project = excluded.project,
                    status = excluded.status,
                    superseded_by = excluded.superseded_by,
                    invalidated_at = excluded.invalidated_at,
                    invalidated_reason = excluded.invalidated_reason,
                    invalidated_by = excluded.invalidated_by
                """,
                (
                    observation_id,
                    project,
                    status,
                    superseded_by,
                    utc_now_iso(),
                    reason,
                    invalidated_by,
                ),
            )
            conn.execute(
                """
                INSERT INTO project_generation (project, generation) VALUES (?, 1)
                ON CONFLICT(project) DO UPDATE SET generation = generation + 1
                """,
                (project,),
            )
            conn.commit()
        # Sidecar changes don't alter the trace-file signature the unit cache is
        # keyed on — drop the cache so load_units picks up the new status.
        self._units_cache.clear()
        self._status_version += 1

    def reactivate(
        self,
        observation_id: str,
        *,
        reason: str = "reactivated by agent",
        invalidated_by: str = "manual",
    ) -> None:
        """Phase 5B: restore a unit to active. Audit history is preserved by
        appending a REACTIVATED note to invalidated_reason."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT invalidated_reason FROM unit_status WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            old = row[0] if row else None
            note = f"REACTIVATED {utc_now_iso()} by {invalidated_by}: {reason}"
            merged = f"{old} | {note}" if old else note
            conn.execute(
                """
                UPDATE unit_status
                SET status = 'active',
                    superseded_by = NULL,
                    invalidated_reason = ?
                WHERE observation_id = ?
                """,
                (merged, observation_id),
            )
            project_row = conn.execute(
                "SELECT project FROM unit_status WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            if project_row is not None:
                conn.execute(
                    """
                    INSERT INTO project_generation (project, generation) VALUES (?, 1)
                    ON CONFLICT(project) DO UPDATE SET generation = generation + 1
                    """,
                    (project_row[0],),
                )
            conn.commit()
        self._units_cache.clear()
        self._status_version += 1

    def get_status(self, observation_id: str) -> dict | None:
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT status, superseded_by, invalidated_at, invalidated_reason, invalidated_by "
                "FROM unit_status WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "status": row[0],
            "superseded_by": row[1],
            "invalidated_at": row[2],
            "invalidated_reason": row[3],
            "invalidated_by": row[4],
        }

    def status_counts(self, project: str | None = None) -> dict[str, int]:
        """Counts of sidecar status rows; only units whose status changed from
        the default appear here (a plain active unit has no row)."""
        counts = {"active": 0, "superseded": 0, "invalid": 0}
        query = "SELECT status, COUNT(*) FROM unit_status"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ?"
            params = (project,)
        query += " GROUP BY status"
        with sqlite3.connect(self._db_path) as conn:
            for status, n in conn.execute(query, params):
                counts[status] = n
        return counts

    def inactive_ids(self, project: str | None = None) -> set[str]:
        """observation_ids whose status is superseded or invalid."""
        query = "SELECT observation_id FROM unit_status WHERE status IN ('superseded', 'invalid')"
        params: tuple[str, ...] = ()
        if project:
            query += " AND project = ?"
            params = (project,)
        with sqlite3.connect(self._db_path) as conn:
            return {row[0] for row in conn.execute(query, params)}

    def list_sessions(self, project: str | None = None) -> list[SessionInfo]:
        # Session-less units keep an internal (session_id='') row only for seq
        # counting; it is not a real session and must never surface here.
        query = "SELECT session_id, project, started_at, ended_at, observation_count FROM sessions"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ? AND session_id != ''"
            params = (project,)
        else:
            query += " WHERE session_id != ''"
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
            # Cache holds per-file unit lists so append() can patch it
            # incrementally; the returned order matches a fresh parse
            # (files sorted by path, units in line order within each file).
            return [unit for path in sorted(cached[1]) for unit in cached[1][path]]

        projects_root = self.root / "projects"
        if not projects_root.exists():
            return []
        units: list[TraceUnit] = []
        files: dict[Path, list[TraceUnit]] = {}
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
                file_units: list[TraceUnit] = []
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
                        file_units.append(unit)
                if file_units:
                    files[trace_file] = file_units
        units = [unit for path in sorted(files) for unit in files[path]]
        # Phase 5B: merge sidecar status (active/superseded/invalid) onto units.
        # The JSONL never carries status — unit_status is the single source of
        # truth; a unit without a sidecar row is implicitly active.
        status_rows = self._status_rows(project)
        for unit in units:
            status = status_rows.get(unit.id)
            if status is None:
                continue
            unit.status = status["status"]
            unit.superseded_by = status["superseded_by"]
            unit.invalidated_at = status["invalidated_at"]
            unit.invalidated_reason = status["invalidated_reason"]
            unit.invalidated_by = status["invalidated_by"]
        self._units_cache[project] = (sig, files)
        return units

    def _status_rows(self, project: str | None) -> dict[str, dict]:
        query = "SELECT observation_id, status, superseded_by, invalidated_at, invalidated_reason, invalidated_by FROM unit_status"
        params: tuple[str, ...] = ()
        if project:
            query += " WHERE project = ?"
            params = (project,)
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return {
            row[0]: {
                "status": row[1],
                "superseded_by": row[2],
                "invalidated_at": row[3],
                "invalidated_reason": row[4],
                "invalidated_by": row[5],
            }
            for row in rows
        }
