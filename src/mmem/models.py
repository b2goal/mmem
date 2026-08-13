from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TraceUnit:
    id: str
    session_id: str
    project: str
    timestamp: str
    content: str
    hook_type: str = "observation"
    source_type: str = "observation"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Ordinal position of this unit within its (project, session). Assigned by
    # TraceStore.append; backfilled from trace-file line order on load for
    # legacy records. Used to keep chronology stable when timestamps collide
    # (e.g. transcript imports that stamp every unit with the same time).
    seq: int | None = None
    # Curation status (Phase 5B). These are NEVER persisted to the JSONL trace
    # (append-only format stays stable): the sidecar SQLite table `unit_status`
    # is the single source of truth, merged into loaded units by TraceStore.
    # status: "active" | "superseded" | "invalid"; superseded_by points at the
    # observation_id that replaces this one (chain resolution at recall).
    status: str = "active"
    superseded_by: str | None = None
    invalidated_at: str | None = None
    invalidated_reason: str | None = None
    invalidated_by: str | None = None

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        project: str,
        content: str,
        hook_type: str = "observation",
        source_type: str = "observation",
        metadata: dict[str, Any] | None = None,
    ) -> TraceUnit:
        return cls(
            id=uuid4().hex,
            session_id=session_id,
            project=project,
            timestamp=utc_now_iso(),
            content=content,
            hook_type=hook_type,
            source_type=source_type,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Status fields live in the sidecar only — never pollute the JSONL.
        for key in (
            "status",
            "superseded_by",
            "invalidated_at",
            "invalidated_reason",
            "invalidated_by",
        ):
            d.pop(key, None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceUnit:
        return cls(
            id=data["id"],
            session_id=data["session_id"],
            project=data["project"],
            timestamp=data["timestamp"],
            content=data["content"],
            hook_type=data.get("hook_type", "observation"),
            source_type=data.get("source_type", "observation"),
            metadata=data.get("metadata") or {},
            seq=data.get("seq"),
            status=data.get("status", "active"),
            superseded_by=data.get("superseded_by"),
            invalidated_at=data.get("invalidated_at"),
            invalidated_reason=data.get("invalidated_reason"),
            invalidated_by=data.get("invalidated_by"),
        )


def unit_order_key(unit: TraceUnit) -> tuple[str, int, str, str]:
    """Stable within-session chronology: ordinal, then timestamp, then id."""
    return (unit.session_id, unit.seq if unit.seq is not None else 0, unit.timestamp, unit.id)
