from __future__ import annotations

from typing import Any

from mmem.config import project_slug
from mmem.models import TraceUnit
from mmem.store import TraceStore


def observe(
    store: TraceStore,
    *,
    content: str,
    session_id: str,
    project: str | None = None,
    hook_type: str = "observation",
    source_type: str = "observation",
    metadata: dict[str, Any] | None = None,
) -> TraceUnit:
    unit = TraceUnit.create(
        session_id=session_id,
        project=project_slug(project),
        content=content,
        hook_type=hook_type,
        source_type=source_type,
        metadata=metadata or {},
    )
    return store.append(unit)
