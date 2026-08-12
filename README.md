# mmem

Zero-Mem MCP server for Cursor. Stores interaction traces locally and retrieves evidence with zero LLM calls in the memory pipeline.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Run MCP server (stdio)

```bash
python -m mmem.mcp
```

Cursor config: `.cursor/mcp.json`

## CLI

```bash
mmem observe --content "decided to use JWT" --session-id demo --project mmem
echo '{"content":"tool output","session_id":"demo","project":"mmem"}' | mmem observe --stdin
```

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `MMEM_DATA_DIR` | `.mmem-data` | Local data directory |

## Tests

```bash
pytest
```

## MCP tools

- `memory_observe` — append trace
- `memory_save` — curated fact
- `memory_recall` — BM25 retrieval
- `memory_smart_search` — recall + optional `expand_ids`
- `memory_sessions` — list sessions
