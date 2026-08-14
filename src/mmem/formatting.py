from __future__ import annotations

import json
from typing import Any

from mmem.models import TraceUnit
from mmem.retrieval import RecallHit
from mmem.store import SessionInfo


def _session_prefix(unit: TraceUnit) -> str:
    """'From session <id> at ' when the unit belongs to a real session;
    '' for session-less units (honest absence, nothing to misattribute)."""
    return f"From session {unit.session_id} at " if unit.session_id else ""


def format_recall_hits(
    hits: list[RecallHit],
    *,
    format: str = "full",
) -> str:
    if not hits:
        return "No matching observations found."

    if format == "compact":
        lines = []
        for hit in hits:
            marker = ""
            if hit.supersedes:
                note = f" — {hit.supersedes_reason[:60]}" if hit.supersedes_reason else ""
                marker = f" (superseded: {hit.supersedes[:8]}{note})"
            lines.append(
                f"- [{hit.unit.id[:8]}] score={hit.score:.3f}{marker} {hit.unit.content[:160]}"
            )
        return "\n".join(lines)

    if format == "narrative":
        parts = []
        for hit in hits:
            if hit.supersedes:
                note = f" — {hit.supersedes_reason}" if hit.supersedes_reason else ""
                parts.append(
                    f"{_session_prefix(hit.unit)}{hit.unit.timestamp} "
                    f"(observation_id: {hit.unit.id}) "
                    f"(superseded: {hit.supersedes}{note}): {hit.unit.content}"
                )
            else:
                parts.append(
                    f"{_session_prefix(hit.unit)}{hit.unit.timestamp} "
                    f"(observation_id: {hit.unit.id}): {hit.unit.content}"
                )
        return "\n\n".join(parts)

    payload = [
        {
            "observation_id": hit.unit.id,
            "score": hit.score,
            "session_id": hit.unit.session_id,
            "project": hit.unit.project,
            "timestamp": hit.unit.timestamp,
            "hook_type": hit.unit.hook_type,
            "source_type": hit.unit.source_type,
            "content": hit.unit.content,
            "metadata": hit.unit.metadata,
            "supersedes": hit.supersedes,
            "supersedes_reason": hit.supersedes_reason,
        }
        for hit in hits
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_sessions(sessions: list[SessionInfo]) -> str:
    if not sessions:
        return "[]"
    payload = [
        {
            "session_id": session.session_id,
            "project": session.project,
            "started_at": session.started_at,
            "ended_at": session.ended_at,
            "observation_count": session.observation_count,
        }
        for session in sessions
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def trim_to_token_budget(text: str, token_budget: int | None) -> str:
    if token_budget is None or token_budget <= 0:
        return text
    # Rough proxy: 4 chars per token for English-heavy text.
    max_chars = token_budget * 4
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
