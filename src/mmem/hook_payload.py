"""Normalize Codex/Reasonix hook payloads into mmem trace records.

The hook entrypoints deliberately keep this module free of daemon, MCP, and
filesystem concerns.  That makes the event mapping testable and lets Codex
hooks remain a thin, fail-open adapter around the singleton mmem daemon.
"""
from __future__ import annotations

import json
from typing import Any


def truncate(value: Any, limit: int) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + f"...<truncated {len(text) - limit} chars>"


def _first(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = payload.get(key)
        if value is not None:
            return value
    return default


def _json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _json_text(value: Any, limit: int) -> str:
    value = _json_value(value)
    try:
        return truncate(json.dumps(value, ensure_ascii=False, default=str), limit)
    except (TypeError, ValueError):
        return truncate(value, limit)


def _normalize_event(event: Any) -> str:
    """Normalize Cursor lower-camel hook names to the Codex event names.

    The stored hook_type vocabulary stays stable; only the wire-level event
    spelling differs between the two hosts.
    """
    if not event:
        return ""
    aliases = {
        "beforeSubmitPrompt": "UserPromptSubmit",
        "postToolUse": "PostToolUse",
        "postToolUseFailure": "PostToolUseFailure",
        "sessionStart": "SessionStart",
        "sessionEnd": "SessionEnd",
        "stop": "Stop",
        "preCompact": "PreCompact",
        "postCompact": "PostCompact",
    }
    return aliases.get(str(event), str(event))


def _metadata(payload: dict[str, Any], event: str, source: str) -> dict[str, Any]:
    metadata = {
        "source": source,
        "event": event,
        "hook_event_name": payload.get("hook_event_name"),
        "cwd": payload.get("cwd"),
        "turn": _first(payload, "turn_id", "turn"),
        "model": payload.get("model"),
        "permission_mode": payload.get("permission_mode"),
    }
    return {key: value for key, value in metadata.items() if value is not None}


def build_observation(
    payload: dict[str, Any],
    *,
    project: str,
    source: str = "codex-hook",
    session_id: str | None = None,
) -> dict[str, Any] | None:
    """Map one Codex or Reasonix payload to a daemon ``observe`` record.

    ``PreToolUse`` is intentionally inspect-only: it is useful for diagnosing
    the wire format but duplicating every pre/post tool pair adds noise to
    memory.  All other supported lifecycle events produce one trace record.
    """
    event = _normalize_event(_first(payload, "hook_event_name", "event"))
    if not event or event == "PreToolUse":
        return None

    metadata = _metadata(payload, event, source)
    sid = session_id or _first(payload, "session_id", "sessionId", default="") or ""
    record: dict[str, Any] = {
        "project": project or "default",
        "hook_type": "observation",
        "metadata": metadata,
        "content": "",
    }
    if sid:
        record["session_id"] = str(sid)

    tool_name = _first(payload, "tool_name", "toolName", default="?")
    tool_input = _first(payload, "tool_input", "toolArgs", default={})
    tool_input_text = _json_text(tool_input, 800)
    tool_response = _first(payload, "tool_output", "tool_response", "toolResult", default="")
    tool_response_text = _json_text(tool_response, 1500)
    tool_meta = {
        "tool_name": tool_name,
        "tool_input": tool_input_text,
        "tool_response": tool_response_text,
    }
    tool_use_id = _first(payload, "tool_use_id", "toolUseId")
    if tool_use_id is not None:
        tool_meta["tool_use_id"] = tool_use_id

    if event == "UserPromptSubmit":
        record.update(
            hook_type="user_prompt",
            content=truncate(payload.get("prompt", ""), 4000),
        )
    elif event == "PostToolUse":
        record.update(
            hook_type="post_tool_use",
            content=f"[{tool_name}] args={tool_input_text}",
        )
        metadata.update(tool_meta)
    elif event == "PostToolUseFailure":
        record.update(
            hook_type="post_tool_use_failure",
            content=f"[{tool_name}] FAILED args={tool_input_text}",
        )
        metadata.update({**tool_meta, "failed": True})
        if payload.get("failure_type") is not None:
            metadata["failure_type"] = payload["failure_type"]
        if payload.get("error_message") is not None:
            metadata["error_message"] = truncate(payload["error_message"], 1500)
    elif event == "PermissionRequest":
        description = _first(
            payload,
            "message",
            default=(tool_input.get("description") if isinstance(tool_input, dict) else ""),
        )
        record.update(
            hook_type="permission_request",
            content=truncate(f"[{tool_name}] {description}".strip(), 1200),
        )
        metadata.update(tool_meta)
    elif event in ("Stop", "StopFailure"):
        record.update(
            hook_type="assistant_response",
            content=truncate(_first(payload, "last_assistant_message", "lastAssistantText", default=""), 4000),
        )
        if event == "StopFailure":
            metadata["failed"] = True
    elif event == "SubagentStop":
        record.update(
            hook_type="assistant_response",
            content=truncate(_first(payload, "last_assistant_message", "lastAssistantText", default=""), 4000),
        )
        metadata["subagent"] = True
        for key in ("agent_id", "agent_type", "agent_transcript_path"):
            if payload.get(key) is not None:
                metadata[key] = payload[key]
    elif event == "SessionStart":
        source_name = payload.get("source", "")
        record.update(hook_type="session_start", content=f"[codex session start {source_name}]".rstrip())
    elif event == "SessionEnd":
        record.update(hook_type="session_end", content="[codex session end]")
        if payload.get("reason") is not None:
            metadata["reason"] = payload["reason"]
    elif event == "SubagentStart":
        record.update(hook_type="subagent_start", content="[codex subagent start]")
        metadata["subagent"] = True
        for key in ("agent_id", "agent_type"):
            if payload.get(key) is not None:
                metadata[key] = payload[key]
    elif event == "PreCompact":
        trigger = payload.get("trigger", "")
        record.update(hook_type="precompact", content=f"[precompact {trigger}]".rstrip())
    elif event == "PostCompact":
        trigger = payload.get("trigger", "")
        record.update(hook_type="postcompact", content=f"[postcompact {trigger}]".rstrip())
    elif event == "Notification":
        record.update(hook_type="notification", content=truncate(payload.get("message", ""), 1000))
    else:
        return None

    return record
