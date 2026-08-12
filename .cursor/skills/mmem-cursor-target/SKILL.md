---
name: mmem-cursor-target
description: >-
  First integration target and contract guardrails for mmem as a Cursor MCP server
  with optional hooks. Use when implementing MCP tools, hooks.json, .cursor/mcp.json,
  or any Cursor-facing API in mmem. Read before changing tool schemas or hook I/O.
---

# mmem — Cursor Integration Target

## First target (Phase 1 — ship this first)

**Goal:** Cursor Agent can discover and call mmem MCP tools via stdio. No HTTP API.

| Deliverable | Done when |
|-------------|-----------|
| MCP stdio server | `tools/list` returns stable tool set |
| Cursor config | `.cursor/mcp.json` points to `python -m mmem.mcp` |
| Core tools | `memory_observe`, `memory_recall`, `memory_save`, `memory_sessions` |
| Contract tests | Tool `inputSchema` validates; `tools/call` returns MCP-shaped `content` |

**Out of scope for Phase 1:** HTTP API, hook auto-ingest, OpenVINO optimization.

## Phase 2 (after Phase 1 works)

**Goal:** Automatic trace ingest without HTTP — hooks call `mmem observe` CLI subprocess.

| Hook | Purpose |
|------|---------|
| `sessionStart` | Register session, set `MMEM_SESSION_ID` env |
| `beforeSubmitPrompt` | Observe user prompt as turn start |
| `postToolUse` | Observe tool call + output |
| `postToolUseFailure` | Observe failures |
| `sessionEnd` / `stop` | Close session |

Hooks write to the same trace store the MCP server reads. See [hooks-contract.md](hooks-contract.md).

## Architecture decisions (locked)

- Replace agentmemory; same tool names where possible (`memory_recall`, `memory_save`, …)
- Python monolith; MCP stdio transport
- Paper-faithful retrieval; OpenVINO embedding on Intel laptop (configurable)
- Zero LLM in memory ops — MCP returns evidence only

## Before changing any contract

1. Read [mcp-contract.md](mcp-contract.md) for MCP tool schema and response shape
2. Read [hooks-contract.md](hooks-contract.md) for hook events, I/O fields, matchers
3. Do **not** invent fields — only use documented input/output keys
4. After contract changes, update both reference files and run contract check

## Official docs (canonical)

| Topic | URL |
|-------|-----|
| MCP spec `2026-07-28` | https://modelcontextprotocol.io/specification/2026-07-28/ |
| MCP Tools | https://modelcontextprotocol.io/specification/2026-07-28/server/tools |
| MCP schema source | https://github.com/modelcontextprotocol/specification/tree/main/schema/2026-07-28 |
| Cursor Hooks | https://cursor.com/docs/hooks |
| Python MCP SDK | https://github.com/modelcontextprotocol/python-sdk |

## mmem tool registry (stable names)

Do not rename without updating this table and `.cursor/mcp.json`.

| Tool | Required args | Returns |
|------|---------------|---------|
| `memory_observe` | `content`, `session_id`, `project` | `{ "observation_id": string }` |
| `memory_recall` | `query` | evidence text + provenance metadata |
| `memory_save` | `content` | `{ "observation_id": string }` |
| `memory_sessions` | _(none)_ | session list |
| `memory_smart_search` | `query` | ranked evidence + optional `expandIds` |
| `zeromem_explain` | `query` | debug routing/scores (Phase 1.1) |

Optional on all query tools: `limit`, `project`, `token_budget`, `format`.

## Cursor MCP config template

```json
{
  "mcpServers": {
    "mmem": {
      "command": "python",
      "args": ["-m", "mmem.mcp"],
      "env": {
        "MMEM_DATA_DIR": "${workspaceFolder}/.mmem-data"
      }
    }
  }
}
```

Use project-local `MMEM_DATA_DIR`. Never commit secrets in `mcp.json`.

## Implementation checklist

- [ ] Tool `name` matches `^[a-zA-Z0-9_-]{1,64}$`
- [ ] `inputSchema` root is `type: "object"` with `properties` + `required`
- [ ] `tools/call` returns `content: [{ "type": "text", "text": "..." }]`
- [ ] Errors use `isError: true`, not thrown uncaught exceptions
- [ ] Tool list order is deterministic across `tools/list` calls
- [ ] Hook scripts: read stdin JSON, exit 0, paths relative to project root
- [ ] Commit after each logical unit — see `commit-on-change` skill

## Related skills

- `commit-on-change` — git checkpoint after each change
- Cursor built-in `create-hook` — when authoring `.cursor/hooks.json`
