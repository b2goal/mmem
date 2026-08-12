from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from mmem.ingest import observe
from mmem.store import TraceStore

_USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)
_TIMESTAMP_RE = re.compile(r"<timestamp>(.*?)</timestamp>")


def _extract_user_query(text: str) -> str:
    match = _USER_QUERY_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _extract_timestamp(text: str) -> str | None:
    match = _TIMESTAMP_RE.search(text)
    if match:
        return match.group(1).strip()
    return None


def _iter_transcript_events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc


def import_transcript_file(
    store: TraceStore,
    path: Path,
    *,
    project: str,
    session_id: str | None = None,
    source: str = "cursor_transcript",
) -> dict[str, int]:
    session = session_id or path.parent.name
    counts = {
        "user_prompts": 0,
        "assistant_messages": 0,
        "tool_uses": 0,
        "turns": 0,
    }

    for event in _iter_transcript_events(path):
        if event.get("type") == "turn_ended":
            counts["turns"] += 1
            continue

        role = event.get("role")
        message = event.get("message") or {}
        content_blocks = message.get("content") or []

        if role == "user":
            for block in content_blocks:
                if block.get("type") != "text":
                    continue
                text = block.get("text", "")
                query = _extract_user_query(text)
                if not query:
                    continue
                observe(
                    store,
                    content=query,
                    session_id=session,
                    project=project,
                    hook_type="user_prompt",
                    metadata={
                        "source": source,
                        "transcript_path": str(path),
                        "timestamp": _extract_timestamp(text),
                    },
                )
                counts["user_prompts"] += 1
            continue

        if role != "assistant":
            continue

        text_parts: list[str] = []
        for block in content_blocks:
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text", "").strip()
                if text and text != "[REDACTED]":
                    text_parts.append(text)
            elif block_type == "tool_use":
                tool_name = block.get("name", "unknown")
                tool_input = block.get("input") or {}
                observe(
                    store,
                    content=json.dumps(
                        {"tool_name": tool_name, "tool_input": tool_input},
                        ensure_ascii=False,
                    ),
                    session_id=session,
                    project=project,
                    hook_type="tool_use",
                    metadata={
                        "source": source,
                        "transcript_path": str(path),
                        "tool_name": tool_name,
                    },
                )
                counts["tool_uses"] += 1

        if text_parts:
            observe(
                store,
                content="\n\n".join(text_parts),
                session_id=session,
                project=project,
                hook_type="assistant_response",
                metadata={"source": source, "transcript_path": str(path)},
            )
            counts["assistant_messages"] += 1

    return counts


def import_transcript_dir(
    store: TraceStore,
    transcripts_dir: Path,
    *,
    project: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in sorted(transcripts_dir.glob("**/*.jsonl")):
        session_id = path.parent.name
        if path.parent.name == "subagents":
            session_id = path.stem
        counts = import_transcript_file(
            store,
            path,
            project=project,
            session_id=session_id,
            source="cursor_transcript",
        )
        results.append(
            {
                "path": str(path),
                "session_id": session_id,
                **counts,
            }
        )
    return results
