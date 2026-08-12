# Cursor Hooks Contract Reference (mmem Phase 2)

**Canonical:** https://cursor.com/docs/hooks  
**Config path:** `.cursor/hooks.json` (project root)  
**Scripts path:** `.cursor/hooks/` or `.cursor/scripts/` (project root)

## hooks.json schema

```json
{
  "version": 1,
  "hooks": {
    "postToolUse": [
      {
        "command": "node .cursor/scripts/mmem-observe.mjs",
        "timeout": 10
      }
    ]
  }
}
```

| Field | Type | Notes |
|-------|------|-------|
| `version` | `1` | Required |
| `command` | string | Path relative to **project root** |
| `type` | `"command"` \| `"prompt"` | Default `"command"`; mmem uses command only |
| `timeout` | number | Seconds |
| `matcher` | string | JS regex, not POSIX |
| `failClosed` | boolean | Default false (fail-open) |

## Path rules

| Hook location | Command path example |
|---------------|---------------------|
| Project (mmem) | `.cursor/scripts/mmem-observe.mjs` |
| User global | `./hooks/script.sh` relative to `~/.cursor/` |

**Windows:** use `node .cursor/scripts/...` — forward slashes ok in JSON.

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | Success; parse stdout JSON if present |
| `2` | Block action (deny) |
| other | Fail-open unless `failClosed: true` |

## mmem hook plan (Phase 2)

### sessionStart

**Input:**
```json
{
  "session_id": "<uuid>",
  "is_background_agent": false,
  "composer_mode": "agent"
}
```

**Action:** call `mmem session start --id <session_id> --project <slug>`  
**Output (optional):** `{ "env": { "MMEM_SESSION_ID": "<session_id>" } }`

> Not available in cloud agents (deferred). Local IDE only.

### beforeSubmitPrompt

**Matcher:** `UserPromptSubmit`

**Input:** prompt text + session metadata (see Cursor docs for full shape).

**Action:** `mmem observe --type user_prompt --content "..." --session <id>`

### postToolUse

**Input (stable fields — use these names):**

```json
{
  "tool_name": "Shell",
  "tool_input": { },
  "tool_output": "<json-stringified>",
  "tool_use_id": "abc123",
  "cwd": "/project",
  "duration": 5432
}
```

**Output (optional):**
```json
{ "additional_context": "..." }
```

**Action:** map to `memory_observe` trace unit:
```json
{
  "hook_type": "post_tool_use",
  "tool_name": "...",
  "tool_input": {},
  "tool_output": "<truncated 8k>",
  "session_id": "...",
  "project": "...",
  "cwd": "...",
  "timestamp": "ISO8601"
}
```

**Matcher tip for MCP tools:** `MCP:memory_recall|MCP:memory_observe`

### postToolUseFailure

**Input fields:** `tool_name`, `tool_input`, `error_message`, `failure_type`, `duration`  
**Output:** none supported  
**Action:** observe with `failure_type` preserved

### beforeMCPExecution / afterMCPExecution

**Input:**
```json
{
  "tool_name": "memory_recall",
  "tool_input": "{...}",
  "command": "<mcp server command>"
}
```

**Output:** `{ "permission": "allow" | "deny" | "ask" }`

Use `failClosed: true` only for security gates. mmem audit hook: allow + log.

> Not available in cloud agents (deferred).

### sessionEnd / stop

**Action:** `mmem session end --id <session_id>`

## Hook → mmem without HTTP

Phase 1 decision: no HTTP API. Hooks invoke CLI:

```bash
mmem observe --stdin   # read JSON trace from stdin
mmem session start --id "$SESSION_ID" --project "$PROJECT"
```

CLI writes to `MMEM_DATA_DIR` (same store MCP reads). Timeout hooks ≤ 10s; observe must be fast (append JSONL, no embedding).

Heavy indexing runs async or on next `memory_recall`.

## Cloud agent compatibility

| Hook | Cloud |
|------|-------|
| `postToolUse` | Yes |
| `beforeSubmitPrompt` | Yes |
| `preCompact` | Yes |
| `sessionStart` | No |
| `beforeMCPExecution` | No |
| `sessionEnd` | No |

Design ingest so `postToolUse` + `beforeSubmitPrompt` work without `sessionStart` — derive `session_id` from hook payload `session_id` if present, else fallback to cwd hash.

## Matcher syntax warnings

- JavaScript regex only — **not** `[[:space:]]`, use `\s`
- MCP tools: `MCP:memory_recall` format
- Test without matcher first, then add

## Script template (Node ESM)

```javascript
#!/usr/bin/env node
import { readFileSync } from "node:fs";

const input = JSON.parse(readFileSync(0, "utf8"));
// ... map input → mmem observe ...
process.stdout.write(JSON.stringify({}));
process.exit(0);
```

Or spawn: `execFileSync("mmem", ["observe", "--stdin"], { input: JSON.stringify(payload), timeout: 8000 })`

## Anti-patterns (do not)

- Assume `tool_output` is raw text — it is JSON-stringified
- Block on embedding/NER in hooks (too slow; use async index)
- Use POSIX regex in matchers
- Rely on `sessionStart` for cloud agents
- Call HTTP localhost (no HTTP in Phase 1/2)
