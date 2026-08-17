# Codex hooks → mmem

Codex hooks are installed in the user-level file:

```text
C:\Users\admin\.codex\hooks.json
```

That file routes Codex lifecycle events to the single adapter module:

```text
<Codex event JSON on stdin>
  → python -m mmem.codex_hook
  → mmem daemon (local singleton)
  → .mmem-data
  → memory_recall / memory_smart_search via MCP
```

The adapter does not start `mmem.mcp`.  It receives the Codex `session_id`
directly, maps `hook_event_name`, `tool_input`, `tool_response`, and
`last_assistant_message`, and remains fail-open.  If the daemon is unavailable,
the record goes to the existing hook DLQ and the Codex turn continues.

Configured events are `SessionStart`, `SessionEnd`, `UserPromptSubmit`,
`PreToolUse` (inspect-only), `PostToolUse`, `PermissionRequest`, `PreCompact`,
`PostCompact`, `SubagentStart`, `SubagentStop`, and `Stop`.

After changing the global hook file, restart/reload Codex and open `/hooks` in
Codex CLI to review and trust the hook definition.  Raw payloads can be
captured with `MMEM_HOOK_INSPECT=1`; timings are written to
`.temp/codex-hook-timing.jsonl`.
