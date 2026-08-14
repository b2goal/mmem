# MCP Contract Reference (mmem)

**Spec version:** `2026-07-28` (current as of Jul 2026)  
**Canonical:** https://modelcontextprotocol.io/specification/2026-07-28/

## Transport for mmem

| Setting | Value |
|---------|-------|
| Transport | **stdio** (Cursor spawns process) |
| Protocol | JSON-RPC 2.0 |
| Server role | Expose **Tools** only in Phase 1 |

HTTP Streamable transport is **not** used in Phase 1.

## Tool definition rules

```json
{
  "name": "memory_recall",
  "description": "Search interaction traces for evidence relevant to a query.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": { "type": "string", "description": "Search query" },
      "limit": { "type": "integer", "description": "Max results (default 10)" },
      "project": { "type": "string", "description": "Project scope slug" },
      "token_budget": { "type": "integer", "description": "Trim output to token budget" },
      "format": {
        "type": "string",
        "enum": ["full", "compact", "narrative"],
        "description": "Result format"
      }
    },
    "required": ["query"]
  }
}
```

### Schema rules (2026-07-28)

- `inputSchema` **MUST** have root `type: "object"`
- Use JSON Schema 2020-12 vocabulary (`oneOf`, `anyOf`, `$defs` allowed)
- `outputSchema` optional in v1; if added later, `structuredContent` may be any JSON value
- Do **not** follow external `$ref` URIs
- Tool `name`: unique, max 64 chars, `[a-zA-Z0-9_-]`

## tools/call response (required shape)

Success:

```json
{
  "content": [
    { "type": "text", "text": "<serialized result>" }
  ],
  "isError": false
}
```

Error (prefer over crashing):

```json
{
  "content": [
    { "type": "text", "text": "Error: <message>" }
  ],
  "isError": true
}
```

### Curation JIT prompt in recall responses

`memory_recall` / `memory_smart_search` append an XML section to the text when
the result has hits (not on the `No matching observations found.` empty case):

```text
<action_instructions>
If any hit above is garbage, meta-envelope noise, or an outdated fact, you must curate it now: ...
</action_instructions>
```

The evidence (hits) always comes **before** the `<action_instructions>` section;
the XML tag separates data from instruction. It is an instruction to the calling
agent, not recall data — parsers of the `full` JSON format should read only the
part before the section if they need strict JSON. The final line asks
**read-only agents (e.g. research subagents) not to skip silently**: they must
list curation-worthy `observation_id`s and the needed action in their final
answer so the parent agent can curate.

### Content types

| type | Use in mmem |
|------|-------------|
| `text` | Default for all tool results |
| `image` | Not used in v1 |
| `resource` | Not used in v1 |

## tools/list behavior

- Return tools in **deterministic order** (alphabetical by name)
- Declare capability: `{ "tools": { "listChanged": false } }` until dynamic tools added
- Phase 1: fixed tool set, no `notifications/tools/list_changed`

## Cursor-specific notes

- Cursor discovers tools via `tools/list` and passes `arguments` from model to `tools/call`
- Tool descriptions are shown to the model — write clear, action-oriented descriptions
- Human approval may gate `tools/call` in Cursor UI — design idempotent reads (`memory_recall`) vs writes (`memory_observe`, `memory_save`)
- MCP hook events in Cursor: `beforeMCPExecution` / `afterMCPExecution` — matcher format `MCP:<tool_name>`

## Python SDK guidance

```python
# Use @mcp.tool() with typed params → auto-generates inputSchema
# Return str or list[TextContent] — SDK wraps into content array
```

Pin SDK version in `pyproject.toml`. On upgrade, re-verify:
1. `tools/list` output schema
2. `tools/call` result envelope
3. stdio lifecycle (no stdout pollution — log to stderr only)

## Breaking changes in 2026-07-28 (awareness)

- Stateless core; session ID no longer in protocol (app-level via `session_id` arg)
- Full JSON Schema 2020-12 for tool schemas
- `tools/list` responses may include `ttlMs`, `cacheScope`
- Tasks extension for long-running ops (not used in mmem v1)

## Anti-patterns (do not)

- Print debug logs to stdout (breaks JSON-RPC)
- Return raw Python dict without SDK content wrapper
- Change tool `name` without migration note
- Use `description` field on schema properties inconsistently (hurts model tool selection)
- Block on embedding model load during `tools/list` — lazy-load on first call
