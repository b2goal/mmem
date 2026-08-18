# mmem

Zero-Mem MCP server for Cursor. Stores interaction traces locally and retrieves evidence with zero LLM calls in the memory pipeline.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,full,openvino]"
```

## Run MCP server (stdio)

```bash
python -m mmem.mcp
```

Cursor config: `.cursor/mcp.json`

Optional Cursor lifecycle hooks are declared in `.cursor/hooks.json`. Review and
trust them in the host UI before enabling. They record `beforeSubmitPrompt`,
`postToolUse`, and `postToolUseFailure` through `memory_observe`; hooks are
fail-open and never call model inference directly. Use the MCP
`memory_save` tool for an explicitly curated fact or decision.

For Codex, this repository now includes an opt-in project-scoped native canary
in `.codex/config.toml`. Build the release binary, restart Codex, and verify
`mmem_native_canary` in `/mcp`. The canary uses `.temp/codex-native-home` and
`.temp/codex-native-canary`, so it does not mix writes with the Python oracle
store. See [`docs/CODEX-MCP.md`](docs/CODEX-MCP.md) for activation and rollback.

Keep `.mcp.json` and `.cursor/mcp.json` on Python until native retrieval parity
and mixed-writer crash tests are accepted.

## CLI

```bash
mmem observe --content "decided to use JWT" --session-id demo --project mmem
echo '{"content":"tool output","session_id":"demo","project":"mmem"}' | mmem observe --stdin
```

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `MMEM_DATA_DIR` | `.mmem-data` | Local data directory |
| `MMEM_EMBED_MODEL` | `xuanthanh318/bge-m3-int4-asym-g64-openvino` | Dense embedding model |
| `MMEM_EMBED_MODEL_REVISION` | pinned revision | Reproducible model snapshot |
| `MMEM_EMBED_BACKEND` | `openvino` | `openvino`, `sentence-transformers`, `auto`, or `hash` |
| `MMEM_OV_DEVICE` | `GPU` | OpenVINO device; falls back to CPU |

## Tests

```bash
pytest
```

## Experimental Rust runtime

The Rust host/Python-worker migration now includes native MCP, fail-open hooks,
the shared JSONL/SQLite store, BM25 retrieval, and optional OpenVINO dense
indexing under `native/mmem-runtime`. Python remains the rollback/oracle path;
build the release binary before switching Cursor to `.cursor/mcp-rust.json`:

```bash
cargo build --manifest-path native/Cargo.toml --release
cargo test --manifest-path native/Cargo.toml
```

Use `.cursor/mcp-rust.json` for native MCP and the matching `mmem hook` command
for native lifecycle hooks after the release binary is built. Install worker
dependencies with `pip install -e ".[worker,openvino]"`.

## MCP tools

- `memory_observe` — append trace
- `memory_save` — curated fact
- `memory_recall` — BM25 retrieval
- `memory_smart_search` — recall + optional `expand_ids`
- `memory_sessions` — list sessions
